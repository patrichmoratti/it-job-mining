"""Tes pada artefak nyata data/processed/jobs_clean.parquet (dilewati bila notebook 04 belum dijalankan)."""

import pandas as pd
import pytest

from src.config import CLEAN_PATH

pytestmark = pytest.mark.skipif(not CLEAN_PATH.exists(), reason="jalankan notebook 04")


@pytest.fixture(scope="module")
def df():
    return pd.read_parquet(CLEAN_PATH)


def test_no_text_overlap_between_splits(df):
    tr = set(df.text_clean[df.split_bq1 == "train"])
    te = set(df.text_clean[df.split_bq1 == "test"])
    assert not (tr & te) and df.id.is_unique and (df.n_words >= 20).all()
    assert df.is_it[df.split_bq1 == "test"].mean() == pytest.approx(df.is_it.mean(), abs=0.01)


def test_required_columns(df):
    wajib = {"id", "name", "function", "is_it", "text_raw", "text_clean", "text_stem", "n_words", "skills", "n_skills",
             "split_bq1", "education_label", "experience_label", "skema_kerja", "is_open_to_fresh_grads", "company_code"}
    assert wajib <= set(df.columns)
