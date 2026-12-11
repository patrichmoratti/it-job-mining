"""Konfigurasi terpusat: path, konstanta crawling, dan seed.

Semua notebook dan script mengambil nilai dari sini, jadi tidak ada path
atau angka "ajaib" yang tersebar di banyak file.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------- Path
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = Path(os.getenv("JMM_PROCESSED_DIR", DATA_DIR / "processed"))
EXTERNAL_DIR = DATA_DIR / "external"

MODELS_DIR = Path(os.getenv("JMM_MODELS_DIR", ROOT_DIR / "models"))
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_DIR = REPORTS_DIR / "metrics"
REFERENCES_DIR = ROOT_DIR / "references"

SKILLS_DICT_PATH = EXTERNAL_DIR / "skills_dictionary.csv"
CODES_PATH = EXTERNAL_DIR / "kalibrr_codes.csv"
STOPWORDS_DOMAIN_PATH = EXTERNAL_DIR / "stopwords_domain.txt"
NORMALIZATION_PATH = EXTERNAL_DIR / "normalisasi.csv"
CRITERIA_PATH = REFERENCES_DIR / "kriteria_sukses.json"
CRAWL_LOG_PATH = RAW_DIR / "crawl_log.csv"
MERGED_PATH = INTERIM_DIR / "jobs_merged.parquet"
CLEAN_PATH = PROCESSED_DIR / "jobs_clean.parquet"

# ---------------------------------------------------------------- Crawling
KALIBRR_SEARCH_URL = "https://www.kalibrr.com/kjs/job_board/search"
KALIBRR_DETAIL_URL = "https://www.kalibrr.com/c/{company_code}/jobs/{job_id}/{slug}"
KALIBRR_ROBOTS_URL = "https://www.kalibrr.com/robots.txt"
COUNTRY = "Indonesia"
# Tanggal data freeze. Selama terisi, notebook 02 tidak crawling ulang dan
# scripts/run_notebooks.py melewati notebook 02 kecuali diminta --with-crawl. Kosongkan (None) untuk akumulasi putaran baru.
DATA_FREEZE: str | None = "2026-11-30"
PAGE_SIZE = 100            # jumlah lowongan per request (lebih sedikit request = lebih sopan)
REQUEST_DELAY_SEC = 1.5    # jeda antar request, jangan dibuat 0
REQUEST_TIMEOUT_SEC = 30
MAX_RETRIES = 3
USER_AGENT = (
    "Mozilla/5.0 (compatible; PetaKerjaIT/1.0; "
    "non-commercial job market research)"
)

# Hanya field ini yang disimpan dari respons pencarian (whitelist = tidak ada data pribadi).
RAW_KEEP_KEYS = (
    "id", "name", "slug", "description", "qualifications", "function", "tenure",
    "education_level", "work_experience", "company_name", "company", "company_info",
    "google_location", "base_salary", "maximum_salary", "salary_shown", "salary_interval",
    "salary_currency", "is_hybrid", "is_work_from_home", "is_open_to_fresh_grads",
    "job_sds_skills", "activation_date", "application_end_date", "created_at",
)

# ---------------------------------------------------------------- Modeling
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
MIN_WORDS = 20
IT_FUNCTION_VALUE = "IT and Software"
TARGET_COLUMN = "is_it"                             # 1 jika function == IT_FUNCTION_VALUE
# Fitur teks hanya dari description + qualifications; `name`, `function`, `job_sds_skills` sengaja tidak dipakai (kebocoran label).
