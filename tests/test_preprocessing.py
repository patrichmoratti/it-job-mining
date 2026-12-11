import pandas as pd

from src.preprocessing import (TextPreprocessor, build_stopwords, clean_text, normalize_words, preprocess,
                               preprocess_steps, remove_contacts, stem_text, strip_html)


def test_strip_html_and_none():
    assert strip_html("<ul><li>Python&amp;SQL</li></ul>").strip() == "Python&SQL" and strip_html(None) == ""


def test_remove_contacts():
    t = remove_contacts("kirim ke hr@pt.co.id / 0812-3456-7890 / +62 21 555 1234 / (021) 555-1234 / https://x.id/a www.kalibrr.com")
    assert "@" not in t and "0812" not in t and "+62" not in t and "http" not in t and "www" not in t and "021" not in t


def test_remove_contacts_keeps_years_and_counts():
    assert remove_contacts("pengalaman 2 tahun sejak 2020, gaji 5000000") == "pengalaman 2 tahun sejak 2020, gaji 5000000"


def test_clean_text_keeps_tech_tokens():
    assert clean_text("Menguasai C++, C#, .NET & Node.js (min. 2 thn)") == "menguasai cplusplus csharp dotnet nodejs min thn"


def test_normalize_words_phrase_first():
    m = {"pengalaman min": "pengalaman minimal", "min": "minimal", "thn": "tahun"}
    assert normalize_words("pengalaman min 2 thn", m) == "pengalaman minimal 2 tahun"
    assert normalize_words("minimal admin", m) == "minimal admin"


def test_stopwords_keep_tech_terms():
    sw = build_stopwords(keep=frozenset({"it", "python"}))
    assert {"yang", "dan", "the", "lowongan"} <= sw and "it" not in sw and "it" in build_stopwords(keep=frozenset())


def test_stem_protects_tech_terms():
    assert stem_text("kemampuan developer testing", frozenset({"developer", "testing"})) == "mampu developer testing"


def test_preprocess_is_idempotent_on_clean_text():
    once = preprocess("<p>Kami membutuhkan Data Analyst yang menguasai Python</p>")
    assert once == "data analyst menguasai python"
    assert preprocess(once) == once


def test_preprocess_steps_table():
    t = preprocess_steps("<p>Hubungi hr@a.com, yg menguasai SQL</p>")
    assert isinstance(t, pd.DataFrame) and list(t.columns) == ["langkah", "hasil"] and len(t) == 7
    assert "hr@a.com" not in t.hasil.iloc[2] and "yang" in t.hasil.iloc[4] and "yang" not in t.hasil.iloc[5]


def test_transformer_stateless_and_list_output():
    assert TextPreprocessor().fit_transform(["<b>Python</b>", None]) == ["python", ""]
    assert TextPreprocessor(stem=True).get_params() == {"stem": True}


def test_stemming_is_fast_enough_for_corpus():
    import time
    from src.preprocessing import _stem_token
    kata = [f"pengujian{chr(97 + i % 26)}{i}" for i in range(150)] + ["kemampuan", "dibutuhkan", "pengalaman"]
    _stem_token.cache_clear()
    mulai = time.time()
    stem_text(" ".join(kata), frozenset())
    assert time.time() - mulai < 3.0
