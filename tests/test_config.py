from src import config


def test_paths_and_constants():
    assert config.RANDOM_STATE == 42 and config.TEST_SIZE == 0.2 and config.CV_FOLDS == 5
    assert config.MIN_WORDS == 20 and config.REQUEST_DELAY_SEC == 1.5
    assert config.METRICS_DIR.name == "metrics" and config.CRITERIA_PATH.name == "kriteria_sukses.json"
    assert {"id", "description", "qualifications", "function", "job_sds_skills", "salary_interval"} <= set(config.RAW_KEEP_KEYS)
    assert config.KALIBRR_DETAIL_URL.format(company_code="a", job_id=1, slug="b") == "https://www.kalibrr.com/c/a/jobs/1/b"
