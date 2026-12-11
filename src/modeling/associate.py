"""BQ3: aturan asosiasi kombinasi skill dan syarat lowongan.

Satu lowongan = satu transaksi. Item = skill baku hasil src/skills.py, ditambah item atribut terpilih:
    {"python", "sql", "power bi", "edu=S1", "level=Entry/Junior", "fresh_grad=ya"}

- Algoritma : FP-Growth (mlxtend); Apriori sebagai pembanding waktu proses.
- Filter    : lift >= 1,5; konsekuen harus tepat SATU skill. Item atribut (misal `edu=S1`) hanya boleh menjadi
              syarat di anteseden. Tanpa aturan ini satu pola muncul berulang dengan konsekuen yang ditempeli
              atribut ({css}->{html}, {css}->{html, edu=S1}, ...).
- Redundansi: {A,B}->C dibuang bila ada {A}->C yang confidence-nya sama atau lebih tinggi
              (untuk konsekuen yang sama, lift sebanding dengan confidence).
"""

from __future__ import annotations

import time
from html import escape

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

from src.plots import angka
from src.skills import ATTRIBUTE_PREFIXES

LABEL_ATRIBUT = {"edu=": "pendidikan ", "level=": "jenjang ", "tenure=": "status kerja ", "skema=": "skema kerja "}


def encode(transactions) -> pd.DataFrame:
    te = TransactionEncoder()
    return pd.DataFrame(te.fit(transactions).transform(transactions), columns=te.columns_)


def _atribut_saja(items) -> bool:
    return all(i.startswith(ATTRIBUTE_PREFIXES) for i in items)


def prune_redundant(rules: pd.DataFrame) -> pd.DataFrame:
    """Buang X->C bila ada X'->C (X' subset sejati X) dengan confidence >= confidence X->C.

    Dicari lewat kamus {(anteseden, konsekuen): confidence}, sehingga setiap rule hanya memeriksa subset
    antesedennya sendiri (paling banyak 2^|X| - 2), bukan seluruh daftar rule. Subset yang tidak ada di
    kamus berarti confidence-nya di bawah ambang, jadi pasti lebih lemah dari X->C.
    """
    from itertools import combinations

    if rules.empty:
        return rules
    kamus = {(frozenset(a), tuple(c)): conf for a, c, conf in zip(rules.antecedents, rules.consequents, rules.confidence)}
    simpan = []
    for a, c, conf in zip(rules.antecedents, rules.consequents, rules.confidence):
        c = tuple(c)
        lebih_lemah = True
        for n in range(1, len(a)):
            for sub in combinations(a, n):
                if kamus.get((frozenset(sub), c), -1.0) >= conf:
                    lebih_lemah = False
                    break
            if not lebih_lemah:
                break
        simpan.append(lebih_lemah)
    return rules[simpan]


def _rules(itemsets: pd.DataFrame, n: int, min_confidence: float) -> pd.DataFrame:
    if itemsets.empty:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    r = association_rules(itemsets, num_itemsets=n, metric="confidence", min_threshold=min_confidence)
    r["antecedents"] = r.antecedents.map(lambda s: tuple(sorted(s)))
    r["consequents"] = r.consequents.map(lambda s: tuple(sorted(s)))
    return r


def _filter(r: pd.DataFrame, min_lift: float) -> pd.DataFrame:
    if r.empty:
        return r
    satu_skill = r.consequents.map(lambda c: len(c) == 1 and not _atribut_saja(c))
    r = r[(r.lift >= min_lift) & satu_skill]
    return prune_redundant(r.reset_index(drop=True))


def mine_rules(onehot: pd.DataFrame, min_support: float, min_confidence: float, min_lift: float = 1.5,
               algo: str = "fpgrowth") -> pd.DataFrame:
    cari = fpgrowth if algo == "fpgrowth" else apriori
    itemsets = cari(onehot, min_support=min_support, use_colnames=True)
    r = _filter(_rules(itemsets, len(onehot), min_confidence), min_lift)
    kolom = ["antecedents", "consequents", "support", "confidence", "lift"]
    # Urutan pasti: lift, confidence, support (menurun), lalu teks anteseden/konsekuen sebagai pemecah seri.
    r = r[kolom].assign(_a=r.antecedents.map(str), _c=r.consequents.map(str),
                        _l=r.lift.round(10), _f=r.confidence.round(10), _s=r.support.round(10))
    r = r.sort_values(["_l", "_f", "_s", "_a", "_c"], ascending=[False, False, False, True, True], kind="mergesort")
    r = r[kolom].reset_index(drop=True)
    r["kalimat"] = r.apply(rule_to_sentence, axis=1) if len(r) else []
    return r


def threshold_table(onehot: pd.DataFrame, supports=(0.02, 0.03, 0.05), confidences=(0.4, 0.5, 0.6),
                    min_lift: float = 1.5) -> pd.DataFrame:
    rows = []
    for s in supports:
        itemsets = fpgrowth(onehot, min_support=s, use_colnames=True)
        for c in confidences:
            semua = _rules(itemsets, len(onehot), c)
            rows.append({"min_support": s, "min_confidence": c, "n_itemsets": len(itemsets),
                         "n_rules": len(semua), "n_rules_lolos": len(_filter(semua, min_lift))})
    return pd.DataFrame(rows)


def timing(onehot: pd.DataFrame, min_support: float, repeat: int = 3) -> dict:
    hasil = {}
    for nama, f in (("detik_fpgrowth", fpgrowth), ("detik_apriori", apriori)):
        waktu = []
        for _ in range(repeat):
            mulai = time.perf_counter()
            f(onehot, min_support=min_support, use_colnames=True)
            waktu.append(time.perf_counter() - mulai)
        hasil[nama] = sum(waktu) / len(waktu)
    return hasil


def item_label(item: str) -> str:
    if item == "fresh_grad=ya":
        return "terbuka untuk fresh graduate"
    for awalan, teks in LABEL_ATRIBUT.items():
        if item.startswith(awalan):
            return teks + item[len(awalan):]
    return item


def _label(item: str, html: bool) -> str:
    teks = item_label(item)
    if not html:
        return teks
    return f"<b>{escape(teks)}</b>" if not item.startswith(ATTRIBUTE_PREFIXES) else escape(teks)


def _gabung(items, html: bool = False) -> str:
    items = [_label(i, html) for i in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " dan " + items[-1]


def _subjek(antecedents, html: bool = False) -> str:
    """Item atribut dibaca sebagai syarat lowongan, item skill sebagai yang diminta."""
    atribut = [i for i in antecedents if i.startswith(ATTRIBUTE_PREFIXES)]
    skill = [i for i in antecedents if not i.startswith(ATTRIBUTE_PREFIXES)]
    fresh = "fresh_grad=ya" in atribut
    syarat = [i for i in atribut if i != "fresh_grad=ya"]
    bagian = "Lowongan"
    if syarat:
        bagian += f" dengan {_gabung(syarat, html)}"
    if fresh:
        bagian += " yang terbuka untuk fresh graduate" + (" dan" if skill else "")
    if skill:
        bagian += f"{'' if fresh else ' yang'} meminta {_gabung(skill, html)}"
    return bagian


def rule_to_sentence(row, html: bool = False, ringkas: bool = False) -> str:
    """Rule -> kalimat bisnis. `html=True`: nama skill ditebalkan, semua teks item di-escape.
    `ringkas=True`: kalimat untuk orang awam, tanpa angka support dan lift."""
    if ringkas:
        return (f"{_subjek(row['antecedents'], html)} juga meminta {_gabung(row['consequents'], html)} "
                f"di {row['confidence'] * 100:.0f}% lowongan.")
    return (f"{_subjek(row['antecedents'], html)} juga meminta {_gabung(row['consequents'], html)} "
            f"pada {row['confidence'] * 100:.0f}% kasus, {angka(row['lift'], 1)} kali lebih sering dibanding "
            f"rata-rata lowongan (support {angka(row['support'] * 100, 1)}%).")
