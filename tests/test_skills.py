import pandas as pd
import pytest

from src.config import SKILLS_DICT_PATH
from src.preprocessing import alias_tokens
from src.skills import (ATTRIBUTE_PREFIXES, attribute_items, coverage, extract_skills, load_dictionary, sds_overlap,
                        skill_text, to_onehot, to_transactions)

P = load_dictionary()


@pytest.mark.parametrize("text, has, hasnt", [
    ("Menguasai JavaScript dan React", {"javascript", "react"}, {"java"}),
    ("Java developer (Spring Boot).", {"java", "spring"}, {"javascript"}),
    ("excellent communication", {"komunikasi"}, {"excel"}),
    ("Paham C++, C#, .NET dan Node.js", {"c++", "c#", ".net", "node.js"}, set()),
    ("We go to market fast", set(), {"go"}),
    ("Pengalaman MySQL / PostgreSQL", {"sql"}, set()),
    ("Power-BI dan power  bi", {"power bi"}, set()),
    ("Python.", {"python"}, set()),
    ("Sales Trainee Academy English Academy", {"sales"}, {"bahasa inggris"}),
    ("Fluent in English, IT Support", {"bahasa inggris", "it support"}, set()),
    ("Experience with data warehouse", {"etl"}, {"inventory"}),
])
def test_extract_skills_boundaries(text, has, hasnt):
    got = extract_skills(text, P)
    assert has <= got and not (hasnt & got), got


def test_dictionary_size_and_unique():
    df = pd.read_csv(SKILLS_DICT_PATH)
    assert len(df) >= 120 and df.skill.is_unique


def test_alias_tokens_skip_function_words_in_phrases():
    tok = alias_tokens()
    assert {"python", "it", "sql"} <= tok and not ({"in", "di", "to", "the", "and"} & tok)


def test_transactions_drop_empty_and_attributes():
    df = pd.DataFrame({"skills": [["python", "sql"], []], "education_label": ["S1", "S1"], "experience_label": ["Entry/Junior"] * 2,
                       "tenure": ["Full time"] * 2, "is_open_to_fresh_grads": [True, False], "skema_kerja": ["Onsite", "WFH"]})
    tx, dropped = to_transactions(df)
    assert dropped == 1
    assert sorted(tx[0]) == sorted(["python", "sql", "edu=S1", "level=Entry/Junior", "tenure=full time", "fresh_grad=ya"])
    assert all(i.startswith(ATTRIBUTE_PREFIXES) for i in tx[0] if "=" in i)


def test_attribute_items_skip_lainnya_and_onsite():
    row = pd.Series({"education_label": "Lainnya", "experience_label": "Entry/Junior", "tenure": "Part time",
                     "is_open_to_fresh_grads": False, "skema_kerja": "Hybrid"})
    assert attribute_items(row) == ["level=Entry/Junior", "tenure=part time", "skema=hybrid"]


def test_onehot_and_coverage():
    df = pd.DataFrame({"skills": [["python"], [], ["python", "sql"]]})
    oh = to_onehot(df)
    assert oh.columns.tolist() == ["python", "sql"] and int(oh.values.sum()) == 3 and str(oh.dtypes.iloc[0]) == "int8"
    assert coverage(df) == pytest.approx(2 / 3)


def test_skill_text_joins_plain_text():
    row = pd.Series({"description_html": "<p>Bangun API</p>", "qualifications_html": "<ul><li>Python</li></ul>"})
    assert skill_text(row) == "Bangun API Python"


def test_sds_overlap():
    df = pd.DataFrame({"skills": [["python", "sql"], ["excel"], ["komunikasi"]],
                       "sds_skills": [["Python", "MySQL"], [], ["Communication Skills", "Microsoft Excel"]]})
    r = sds_overlap(df, P)
    assert r["n_lowongan"] == 2 and r["recall"] == pytest.approx(3 / 4)
