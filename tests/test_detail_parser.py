from pathlib import Path

import pandas as pd

from src.detail_parser import codes_table, detail_url, parse_detail, sample_for_codes

FIXTURE = Path(__file__).parent / "fixtures" / "detail_min.html"


def test_parse_detail_fixture():
    d = parse_detail(FIXTURE.read_text(encoding="utf-8"))
    assert d["title"] == "Data Engineer"
    assert d["education_code"] == 550 and d["education_label"] == "Bachelor's degree graduate"
    assert d["experience_code"] == 200 and d["experience_label"] == "Entry level or junior, apprentice"
    assert "<li>" not in d["description_text"] and "kualitas data & dokumentasi" in d["description_text"]
    assert d["qualifications_text"] == "Menguasai Python dan SQL."


def test_parse_detail_missing_parts_returns_none():
    d = parse_detail("<html></html>")
    assert d["education_code"] is None and d["title"] is None and d["description_text"] == ""


def test_codes_table_dedupes():
    t = codes_table([parse_detail(FIXTURE.read_text(encoding="utf-8"))] * 2)
    assert list(t.columns) == ["jenis", "kode", "label_en"] and len(t) == 2
    assert t.iloc[0].tolist() == ["education", 550, "Bachelor's degree graduate"]


def test_detail_url():
    assert detail_url({"company": {"code": "pt-a"}, "id": 7, "slug": "data-eng"}) == \
        "https://www.kalibrr.com/c/pt-a/jobs/7/data-eng"


def test_sample_for_codes_covers_every_code():
    df = pd.DataFrame({"id": range(30), "education_level": [550] * 25 + [200] * 4 + [650],
                       "work_experience": [200] * 28 + [100, 500]})
    s = sample_for_codes(df, per_code=2, extra=3)
    assert {200, 550, 650} <= set(s.education_level) and {100, 200, 500} <= set(s.work_experience)
    assert s.id.is_unique
