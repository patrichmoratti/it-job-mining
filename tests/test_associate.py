import pandas as pd

from src.modeling.associate import encode, item_label, mine_rules, prune_redundant, rule_to_sentence, threshold_table, timing
from src.skills import ATTRIBUTE_PREFIXES

TX = [["python", "sql", "edu=S1"]] * 6 + [["python", "edu=S1"]] * 2 + [["excel", "komunikasi"]] * 6 + [["sql"]] * 2


def test_encode_bool_matrix():
    oh = encode(TX)
    assert oh.shape == (16, 5) and oh.dtypes.eq(bool).all() and int(oh["python"].sum()) == 8


def test_rules_exclude_attribute_only_consequent():
    r = mine_rules(encode(TX), 0.1, 0.5)
    assert len(r) > 0
    assert all(len(c) == 1 and not c[0].startswith(ATTRIBUTE_PREFIXES) for c in r.consequents)
    assert (r.lift >= 1.5).all() and (r.confidence >= 0.5).all()
    assert isinstance(r.antecedents.iloc[0], tuple) and "kalimat" in r.columns


def test_prune_redundant_keeps_simpler():
    r = pd.DataFrame({"antecedents": [("a",), ("a", "b")], "consequents": [("c",), ("c",)],
                      "confidence": [.8, .8], "lift": [2, 2], "support": [.1, .1]})
    assert prune_redundant(r).antecedents.tolist() == [("a",)]


def test_prune_redundant_keeps_stronger_complex_rule():
    r = pd.DataFrame({"antecedents": [("a",), ("a", "b")], "consequents": [("c",), ("c",)],
                      "confidence": [.6, .9], "lift": [1.6, 2.4], "support": [.1, .05]})
    assert len(prune_redundant(r)) == 2


def test_sentence_format():
    s = rule_to_sentence(pd.Series({"antecedents": ("python", "sql"), "consequents": ("power bi",), "confidence": .62,
                                    "lift": 2.345, "support": .031}))
    assert s.startswith("Lowongan yang meminta python dan sql juga meminta power bi pada 62% kasus, 2,3 kali")
    assert s.endswith("(support 3,1%).")


def test_item_label_attributes():
    assert item_label("edu=S1") == "pendidikan S1" and item_label("fresh_grad=ya") == "terbuka untuk fresh graduate"
    assert item_label("sql") == "sql"


def test_threshold_table_shape():
    t = threshold_table(encode(TX))
    assert len(t) == 9 and {"min_support", "min_confidence", "n_itemsets", "n_rules", "n_rules_lolos"} <= set(t.columns)
    assert (t.n_rules_lolos <= t.n_rules).all()


def test_timing_keys():
    assert set(timing(encode(TX), 0.1, repeat=1)) == {"detik_fpgrowth", "detik_apriori"}


def test_prune_redundant_scales_to_many_rules():
    import itertools
    import time
    items = [f"s{i}" for i in range(30)]
    rows = [{"antecedents": a, "consequents": ("c",), "confidence": 0.5 + 0.01 * len(a), "lift": 2.0, "support": 0.05}
            for n in (1, 2, 3) for a in itertools.combinations(items, n)]
    r = pd.DataFrame(rows)
    mulai = time.perf_counter()
    out = prune_redundant(r)
    assert time.perf_counter() - mulai < 3.0
    assert len(out) == len(r)          # confidence naik dengan panjang anteseden: semua rule lebih kuat dari subset-nya


def test_sentence_attributes_as_conditions():
    s = rule_to_sentence(pd.Series({"antecedents": ("edu=S1", "microsoft office", "tenure=full time"), "consequents": ("excel",),
                                    "confidence": .59, "lift": 3.4, "support": .058}))
    assert s.startswith("Lowongan dengan pendidikan S1 dan status kerja full time yang meminta microsoft office juga meminta excel")
    s2 = rule_to_sentence(pd.Series({"antecedents": ("fresh_grad=ya",), "consequents": ("sql",), "confidence": .5, "lift": 2.0,
                                     "support": .05}))
    assert s2.startswith("Lowongan yang terbuka untuk fresh graduate juga meminta sql")


def test_mine_rules_order_is_deterministic_with_ties():
    tx = [["a", "b"]] * 5 + [["c", "d"]] * 5 + [["e"]] * 10
    r = mine_rules(encode(tx), 0.1, 0.5)
    kunci = list(zip(-r.lift.round(10), -r.confidence.round(10), -r.support.round(10),
                     r.antecedents.map(str), r.consequents.map(str)))
    assert kunci == sorted(kunci) and len(r) == 4


def test_sentence_html_bolds_items_and_escapes():
    row = pd.Series({"antecedents": ("edu=S1", "c++"), "consequents": ("<script>",), "confidence": .6, "lift": 2.0, "support": .05})
    s = rule_to_sentence(row, html=True)
    assert "<b>c++</b>" in s and "<b>&lt;script&gt;</b>" in s and "<script>" not in s
    assert "pendidikan S1" in s and rule_to_sentence(row).startswith("Lowongan dengan pendidikan S1")


def test_sentence_ringkas_is_plain_language():
    row = pd.Series({"antecedents": ("css",), "consequents": ("html",), "confidence": 1.0, "lift": 18.1, "support": .055})
    s = rule_to_sentence(row, html=True, ringkas=True)
    assert s == "Lowongan yang meminta <b>css</b> juga meminta <b>html</b> di 100% lowongan."
    assert "support" not in s and "lift" not in s
