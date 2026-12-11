import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.modeling.classify import (FEATURE_TEXT_COLUMNS, best_threshold_oof, build_bundle, build_pipeline, cv_scores,
                                   evaluate, explain_text, leaky_protocol, predict_it, top_coefficients)
from src.preprocessing import preprocess

RNG = np.random.default_rng(0)
FILLER = ["kantor", "jakarta", "tim", "baik", "tanggung", "jawab", "lulusan", "pengalaman", "tahun", "minimal"]


def _doc(core):
    return " ".join(list(core) + list(RNG.choice(FILLER, 8)))


IT_CORE = ["python", "sql", "developer", "api", "database", "backend", "server", "deploy"]
NON_CORE = ["penjualan", "target", "pelanggan", "toko", "promosi", "kasir", "produk", "omzet"]
X_RAW = pd.Series([_doc(RNG.choice(IT_CORE, 5, replace=False)) for _ in range(30)] +
                  [_doc(RNG.choice(NON_CORE, 5, replace=False)) for _ in range(30)])
X = X_RAW.map(preprocess)
y = pd.Series([1] * 30 + [0] * 30)
CV3 = StratifiedKFold(3, shuffle=True, random_state=42)


def make_bundle(x_raw, yy):
    xc = x_raw.map(preprocess)
    model = build_pipeline("lr", k="all").fit(xc, yy)
    return build_bundle(model, model, threshold=0.5, stem=False, meta={"model": "lr"})


def test_dummy_f1_it_zero_and_models_beat_it():
    s = cv_scores({m: build_pipeline(m, k="all") for m in ("dummy", "lr")}, X, y, cv=CV3).set_index("nama")
    assert s.loc["dummy", "f1_it"] == 0 and s.loc["lr", "f1_it"] > 0.9
    assert {"f1_it_std", "pr_auc", "f1_macro", "precision_it", "recall_it", "accuracy", "train_f1_it", "gap"} <= set(s.columns)


def test_pipeline_fits_tfidf_inside_folds():
    p = build_pipeline("lr")
    assert [n for n, _ in p.steps][:2] == ["tfidf", "select"]
    assert [n for n, _ in build_pipeline("svd_svc").steps][:2] == ["tfidf", "svd"]


def test_balanced_not_for_nb():
    with pytest.raises(ValueError):
        build_pipeline("nb", imbalance="balanced")


@pytest.mark.parametrize("model", ["nb", "lr", "linsvc", "svd_svc"])
@pytest.mark.parametrize("imb", ["ros", "smote"])
def test_resampling_pipelines_run(model, imb):
    p = build_pipeline(model, k="all", imbalance=imb)
    p.set_params(**({"svd__n_components": 5} if model == "svd_svc" else {}))
    p.fit(X, y)
    assert "sampler" in p.named_steps


def test_leaky_protocol_returns_both():
    r = leaky_protocol(X, y, n_components=5)
    assert set(r) == {"f1_bocor", "f1_benar", "akurasi_bocor", "akurasi_benar"} and 0 <= r["f1_benar"] <= 1


def test_evaluate_confusion_layout():
    m = build_pipeline("lr", k="all").fit(X, y)
    r = evaluate(m, X, y)
    (tn, fp), (fn, tp) = r["confusion"]
    assert tn + fp == 30 and fn + tp == 30 and r["f1_it"] > 0.9


def test_best_threshold_oof_in_unit_interval():
    t = best_threshold_oof(build_pipeline("lr", k="all"), X, y, cv=CV3)
    assert 0 < t < 1


def test_bundle_accepts_raw_html():
    b = make_bundle(X_RAW, y)
    a = predict_it(b, ["<p>Kami mencari <b>Python</b> developer, SQL &amp; API database backend server deploy</p>"]).proba_it[0]
    c = predict_it(b, ["Kami mencari Python developer, SQL & API database backend server deploy"]).proba_it[0]
    assert a == pytest.approx(c) and a > 0.5


def test_predict_empty_and_short():
    out = predict_it(make_bundle(X_RAW, y), ["", "python sql"])
    assert np.isnan(out.proba_it[0]) and "kosong" in out.peringatan[0] and "pendek" in out.peringatan[1]
    assert out.label[1] in ("IT", "Non-IT")


def test_top_coefficients_directions():
    t = top_coefficients(build_pipeline("lr", k="all").fit(X, y), n=3)
    assert set(t.arah) == {"IT", "Non-IT"} and len(t) == 6
    assert set(t[t.arah == "IT"].term) <= set(IT_CORE)


def test_explain_text_signs():
    e = explain_text(make_bundle(X_RAW, y), "python developer penjualan", n=5)
    k = dict(zip(e.term, e.kontribusi))
    assert k["python"] > 0 and k["penjualan"] < 0


def test_no_leaky_columns_are_features():
    assert not {"name", "function", "sds_skills", "job_sds_skills"} & set(FEATURE_TEXT_COLUMNS)


def test_explain_summary_baseline_plus_words_equals_score():
    from src.modeling.classify import explain_summary
    b = make_bundle(X_RAW, y)
    s = explain_summary(b, "python developer")
    assert set(s) == {"skor_dasar", "kontribusi_kata", "skor_total", "proba_penjelas", "n_kata_dikenal"}
    assert s["skor_total"] == pytest.approx(s["skor_dasar"] + s["kontribusi_kata"])
    assert 0 <= s["proba_penjelas"] <= 1 and s["n_kata_dikenal"] >= 1


def test_explain_summary_unknown_words():
    from src.modeling.classify import explain_summary
    s = explain_summary(make_bundle(X_RAW, y), "zzzz qqqq")
    assert s["n_kata_dikenal"] == 0 and s["kontribusi_kata"] == 0
