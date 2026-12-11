"""Teknik crawling kedua: halaman detail lowongan (HTML) diparsing dengan BeautifulSoup.

Teknik ini punya fungsi nyata, bukan sekadar contoh parsing HTML:
endpoint JSON hanya memberi KODE `education_level` dan `work_experience` (misal 550, 200).
Labelnya hanya ada di halaman detail sebagai tautan `/home/e/<kode>-<slug>` dan
`/home/w/<kode>-<slug>`, sehingga peta kode -> label dibangun dari sini.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable

import pandas as pd
from bs4 import BeautifulSoup

from src import config

_LINK_RE = {"education": re.compile(r"^/home/e/(\d+)-(.+)$"), "experience": re.compile(r"^/home/w/(\d+)-(.+)$")}


def detail_url(job: dict) -> str:
    code = (job.get("company") or {}).get("code")
    return config.KALIBRR_DETAIL_URL.format(company_code=code, job_id=job["id"], slug=job.get("slug"))


def fetch_detail_html(session, job: dict, sleep=time.sleep) -> str:
    """Ambil HTML halaman detail (jeda sopan sebelum request)."""
    sleep(config.REQUEST_DELAY_SEC)
    r = session.get(detail_url(job), timeout=config.REQUEST_TIMEOUT_SEC)
    r.raise_for_status()
    return r.text


def _slug_label(slug: str) -> str:
    teks = slug.replace("-", " ").strip()
    teks = re.sub(r"\s+,", ",", teks)
    teks = re.sub(r"\s+", " ", teks)
    return teks[:1].upper() + teks[1:]


def _text(node) -> str:
    if node is None:
        return ""
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def _tidy_punct(teks: str) -> str:
    return re.sub(r"\s+([.,;:!?])", r"\1", teks)


def parse_detail(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.find(attrs={"itemprop": "title"})
    hasil = {
        "title": (_text(title).replace("\xa0", " ").strip() or None) if title is not None else None,
        "description_text": _tidy_punct(_text(soup.find(attrs={"itemprop": "description"}))),
        "qualifications_text": _tidy_punct(_text(soup.find(attrs={"itemprop": "qualifications"}))),
    }
    for jenis in ("education", "experience"):
        hasil[f"{jenis}_code"], hasil[f"{jenis}_label"] = None, None
        for a in soup.find_all("a", href=True):
            m = _LINK_RE[jenis].match(a["href"])
            if m:
                hasil[f"{jenis}_code"] = int(m.group(1))
                hasil[f"{jenis}_label"] = _slug_label(m.group(2))
                break
    return hasil


def codes_table(parsed: Iterable[dict]) -> pd.DataFrame:
    rows = []
    for d in parsed:
        for jenis in ("education", "experience"):
            if d.get(f"{jenis}_code") is not None:
                rows.append({"jenis": jenis, "kode": d[f"{jenis}_code"], "label_en": d[f"{jenis}_label"]})
    t = pd.DataFrame(rows, columns=["jenis", "kode", "label_en"]).drop_duplicates(["jenis", "kode"])
    return t.sort_values(["jenis", "kode"]).reset_index(drop=True)


def sample_for_codes(df_raw: pd.DataFrame, per_code: int = 2, extra: int = 20,
                     random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Sampel lowongan yang memastikan setiap kode pendidikan dan jenjang terwakili, ditambah sampel acak."""
    bagian = []
    for kolom in ("education_level", "work_experience"):
        for _, g in df_raw.groupby(kolom):
            bagian.append(g.sample(min(per_code, len(g)), random_state=random_state))
    terpilih = pd.concat(bagian).drop_duplicates("id")
    sisa = df_raw[~df_raw.id.isin(terpilih.id)]
    if extra and len(sisa):
        terpilih = pd.concat([terpilih, sisa.sample(min(extra, len(sisa)), random_state=random_state)])
    return terpilih.reset_index(drop=True)
