"""BQ1: klasifikasi lowongan IT vs Non-IT (`is_it`) dari teks lowongan.

Kebocoran dicegah lewat urutan langkah:
split dilakukan PERTAMA (notebook 04), lalu TF-IDF, seleksi fitur, SVD, dan resampling semuanya
berada di dalam `imblearn.pipeline.Pipeline` sehingga di-fit ulang per fold.

Fitur hanya teks (`text_clean` atau variannya). Kolom `name`, `function`, dan `job_sds_skills`
tidak pernah menjadi fitur (kebocoran label).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC, LinearSVC
from sklearn.utils import resample

from src import config
from src.features import SafeSelectKBest, build_tfidf
from src.preprocessing import TextPreprocessor, strip_html

FEATURE_TEXT_COLUMNS = ("text_clean",)
MODELS = ("dummy", "nb", "lr", "linsvc", "svd_svc")
IMBALANCE = ("none", "balanced", "ros", "smote")
NAMA_MODEL = {"dummy": "Dummy (most frequent)", "nb": "Multinomial NB", "lr": "Logistic Regression",
              "linsvc": "Linear SVM", "svd_svc": "TF-IDF + SVD + SVC rbf"}

SCORING = {
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "accuracy": "accuracy",
}


def default_cv(n_splits: int = config.CV_FOLDS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)


def _sampler(imbalance: str, random_state: int):
    if imbalance == "ros":
        return RandomOverSampler(random_state=random_state)
    if imbalance == "smote":
        return SMOTE(random_state=random_state)
    return None


def build_pipeline(model: str, k: int | str = 5000, imbalance: str = "none",
                   random_state: int = config.RANDOM_STATE) -> Pipeline:
    if model not in MODELS or imbalance not in IMBALANCE:
        raise ValueError(f"model/imbalance tidak dikenal: {model}/{imbalance}")
    if imbalance == "balanced" and model in ("nb", "dummy"):
        raise ValueError(f"class_weight='balanced' tidak tersedia untuk {model}")
    cw = "balanced" if imbalance == "balanced" else None
    steps = [("tfidf", build_tfidf())]
    if model == "svd_svc":
        steps.append(("svd", TruncatedSVD(n_components=100, random_state=random_state)))
    else:
        steps.append(("select", SafeSelectKBest(k=k)))
    sampler = _sampler(imbalance, random_state)
    if sampler is not None:
        steps.append(("sampler", sampler))
    clf = {
        "dummy": lambda: DummyClassifier(strategy="most_frequent"),
        "nb": lambda: MultinomialNB(),
        "lr": lambda: LogisticRegression(max_iter=3000, class_weight=cw, random_state=random_state),
        "linsvc": lambda: LinearSVC(class_weight=cw, random_state=random_state),
        "svd_svc": lambda: SVC(kernel="rbf", class_weight=cw, random_state=random_state),
    }[model]()
    steps.append(("clf", clf))
    return Pipeline(steps)


def cv_scores(pipelines: dict, X, y, cv=None) -> pd.DataFrame:
    cv = cv or default_cv()
    rows = []
    for nama, pipe in pipelines.items():
        r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=-1)
        rows.append({
            "nama": nama, "f1_it": r["test_f1"].mean(), "f1_it_std": r["test_f1"].std(),
            "pr_auc": r["test_pr_auc"].mean(), "f1_macro": r["test_f1_macro"].mean(),
            "precision_it": r["test_precision"].mean(), "recall_it": r["test_recall"].mean(),
            "accuracy": r["test_accuracy"].mean(), "train_f1_it": r["train_f1"].mean(),
        })
    out = pd.DataFrame(rows)
    out["gap"] = out.train_f1_it - out.f1_it
    return out


def leaky_protocol(X_text, y, random_state: int = config.RANDOM_STATE, n_components: int = 100) -> dict:
    """Protokol bocor vs protokol benar, keduanya di dalam data latih saja (data uji tidak disentuh).

    Bocor : upsample kelas IT di SELURUH data -> TF-IDF + SVD di-fit di seluruh data -> split -> SVC.
            Duplikat hasil upsampling masuk ke train dan test sekaligus.
    Benar : split dulu -> Pipeline(TF-IDF, SVD, RandomOverSampler, SVC) di-fit hanya pada bagian latih.
    """
    X_text, y = pd.Series(list(X_text)), pd.Series(list(y))
    mayor, minor = X_text[y == 0], X_text[y == 1]
    minor_up = resample(minor, replace=True, n_samples=len(mayor), random_state=random_state)
    X_up = pd.concat([mayor, minor_up], ignore_index=True)
    y_up = pd.Series([0] * len(mayor) + [1] * len(minor_up))
    Z = TruncatedSVD(n_components=n_components, random_state=random_state).fit_transform(
        build_tfidf().fit_transform(X_up))
    Ztr, Zte, ytr, yte = train_test_split(Z, y_up, test_size=config.TEST_SIZE, random_state=random_state)
    pred_bocor = SVC(kernel="rbf", random_state=random_state).fit(Ztr, ytr).predict(Zte)

    Xtr, Xte, ytr2, yte2 = train_test_split(X_text, y, test_size=config.TEST_SIZE, stratify=y,
                                            random_state=random_state)
    pipe = build_pipeline("svd_svc", imbalance="ros", random_state=random_state)
    pipe.set_params(svd__n_components=n_components)
    pred_benar = pipe.fit(Xtr, ytr2).predict(Xte)
    return {"f1_bocor": f1_score(yte, pred_bocor, zero_division=0), "f1_benar": f1_score(yte2, pred_benar, zero_division=0),
            "akurasi_bocor": accuracy_score(yte, pred_bocor), "akurasi_benar": accuracy_score(yte2, pred_benar)}


def param_grid(model: str) -> dict:
    grid = {"select__k": [1000, 3000, 5000, "all"], "tfidf__ngram_range": [(1, 1), (1, 2)]}
    if model in ("lr", "linsvc"):
        grid["clf__C"] = [0.1, 1, 10]
    elif model == "nb":
        grid["clf__alpha"] = [0.1, 0.5, 1.0]
    return grid


def tune(model: str, imbalance: str, X, y, cv=None) -> GridSearchCV:
    gs = GridSearchCV(build_pipeline(model, imbalance=imbalance), param_grid(model), scoring=SCORING, refit="f1",
                      cv=cv or default_cv(), n_jobs=-1, return_train_score=True)
    return gs.fit(X, y)


def score_it(model, X) -> np.ndarray:
    """Skor kelas IT: probabilitas bila ada, selain itu decision_function."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return model.decision_function(X)


def best_threshold_oof(pipeline, X, y, cv=None) -> float:
    """Ambang yang memaksimalkan F1 pada prediksi out-of-fold data latih (data uji tidak dipakai)."""
    metode = "predict_proba" if hasattr(pipeline, "predict_proba") else "decision_function"
    skor = cross_val_predict(pipeline, X, y, cv=cv or default_cv(), method=metode, n_jobs=-1)
    skor = skor[:, 1] if skor.ndim == 2 else skor
    p, r, t = precision_recall_curve(y, skor)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[int(np.argmax(f1))])


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
    skor = score_it(model, X)
    pred = (skor >= threshold).astype(int) if hasattr(model, "predict_proba") else model.predict(X)
    y = np.asarray(y)
    return {
        "f1_it": f1_score(y, pred, zero_division=0), "precision_it": precision_score(y, pred, zero_division=0),
        "recall_it": recall_score(y, pred, zero_division=0), "pr_auc": average_precision_score(y, skor),
        "f1_macro": f1_score(y, pred, average="macro", zero_division=0), "accuracy": accuracy_score(y, pred),
        "confusion": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def calibrated(pipeline: Pipeline) -> Pipeline:
    """Bungkus LinearSVC dengan CalibratedClassifierCV agar punya predict_proba (untuk dashboard dan ambang)."""
    if isinstance(pipeline.named_steps["clf"], LinearSVC):
        steps = list(pipeline.steps)
        steps[-1] = ("clf", CalibratedClassifierCV(steps[-1][1], cv=5, method="sigmoid"))
        return Pipeline(steps)
    return pipeline


def _linear_parts(pipe: Pipeline):
    tfidf = pipe.named_steps["tfidf"]
    nama = tfidf.get_feature_names_out()
    if "select" in pipe.named_steps:
        nama = nama[pipe.named_steps["select"].get_support()]
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_).ravel()
    elif hasattr(clf, "feature_log_prob_"):
        coef = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        raise TypeError("explainer harus model linear (coef_) atau MultinomialNB")
    return nama, coef


def top_coefficients(lr_pipeline: Pipeline, n: int = 20) -> pd.DataFrame:
    nama, coef = _linear_parts(lr_pipeline)
    urut = np.argsort(coef)
    it = pd.DataFrame({"term": nama[urut[::-1][:n]], "koefisien": coef[urut[::-1][:n]], "arah": "IT"})
    non = pd.DataFrame({"term": nama[urut[:n]], "koefisien": coef[urut[:n]], "arah": "Non-IT"})
    return pd.concat([it, non], ignore_index=True)


def build_bundle(model: Pipeline, explainer: Pipeline, threshold: float, stem: bool, meta: dict) -> dict:
    return {"versi": "1", "prep": TextPreprocessor(stem=stem), "model": model, "explainer": explainer,
            "threshold": float(threshold), "stem": bool(stem), "meta": dict(meta)}


def predict_it(bundle: dict, texts: list[str]) -> pd.DataFrame:
    rows = []
    for teks in texts:
        bersih = bundle["prep"].transform([teks])[0]
        n_kata = len(strip_html(teks).split()) if teks else 0
        if not bersih:
            rows.append({"proba_it": np.nan, "label": None, "peringatan": "teks kosong, tidak diprediksi"})
            continue
        p = float(score_it(bundle["model"], [bersih])[0])
        rows.append({"proba_it": p, "label": "IT" if p >= bundle["threshold"] else "Non-IT",
                     "peringatan": "teks terlalu pendek (< 20 kata), hasil kurang andal" if n_kata < config.MIN_WORDS else ""})
    return pd.DataFrame(rows)


def explain_summary(bundle: dict, text: str) -> dict:
    """Skor model penjelas = skor dasar (intercept) + jumlah kontribusi kata. Positif = condong IT.

    Dipakai dashboard agar penjelasan tidak tampak bertentangan dengan prediksi: kata bisa mendorong ke IT
    tetapi belum cukup mengalahkan skor dasar yang condong Non-IT.
    """
    pipe = bundle["explainer"]
    bersih = bundle["prep"].transform([text])[0]
    x = pipe.named_steps["tfidf"].transform([bersih])
    if "select" in pipe.named_steps:
        x = pipe.named_steps["select"].transform(x)
    _, coef = _linear_parts(pipe)
    clf = pipe.named_steps["clf"]
    dasar = float(np.ravel(getattr(clf, "intercept_", [0.0]))[0]) if hasattr(clf, "intercept_") else 0.0
    x = x.tocoo()
    kata = float((x.data * coef[x.col]).sum())
    total = dasar + kata
    return {"skor_dasar": dasar, "kontribusi_kata": kata, "skor_total": total,
            "proba_penjelas": float(1 / (1 + np.exp(-total))), "n_kata_dikenal": int(x.nnz)}


def explain_text(bundle: dict, text: str, n: int = 10) -> pd.DataFrame:
    """Kontribusi kata pada teks ini = nilai TF-IDF x koefisien explainer (positif = menuju IT)."""
    pipe = bundle["explainer"]
    bersih = bundle["prep"].transform([text])[0]
    x = pipe.named_steps["tfidf"].transform([bersih])
    if "select" in pipe.named_steps:
        x = pipe.named_steps["select"].transform(x)
    nama, coef = _linear_parts(pipe)
    x = x.tocoo()
    kontribusi = pd.DataFrame({"term": nama[x.col], "kontribusi": x.data * coef[x.col]})
    return kontribusi.reindex(kontribusi.kontribusi.abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)
