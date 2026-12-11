"""Tahap 1 CRISP-DM (Data Collection): crawling lowongan Kalibrr, teknik utama (endpoint JSON).

Alur:
    1. Ambil halaman hasil pencarian (JSON) per `offset` (`fetch_page`).
    2. Ulangi sampai halaman kosong atau `offset >= count` (`crawl_all`).
    3. Simpan respons apa adanya (hanya field whitelist) ke data/raw/, tidak pernah ditimpa (`save_raw`).
    4. Catat log per putaran: request, lowongan, baru vs duplikat (`append_crawl_log`).
    5. Gabungkan semua putaran berdasarkan `id` (`load_all_raw`).

Teknik kedua (halaman detail HTML + BeautifulSoup) ada di src/detail_parser.py.

Jalankan: python -m src.crawler [--max-pages N] [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src import config

LOG_COLUMNS = ["tanggal", "berkas", "n_request", "count_dilaporkan", "n_lowongan", "n_pelengkap", "n_baru", "n_duplikat",
               "total_unik"]


class CrawlError(RuntimeError):
    """Request gagal setelah semua percobaan ulang."""


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": config.USER_AGENT, "Accept": "application/json"})
    return s


def fetch_page(session, offset: int, limit: int = config.PAGE_SIZE, sleep=time.sleep) -> dict:
    """Ambil satu halaman hasil pencarian. Coba ulang pada 429/5xx/timeout dengan jeda bertambah."""
    params = {"country": config.COUNTRY, "limit": limit, "offset": offset}
    alasan = ""
    for attempt in range(config.MAX_RETRIES):
        try:
            r = session.get(config.KALIBRR_SEARCH_URL, params=params, timeout=config.REQUEST_TIMEOUT_SEC)
        except (requests.Timeout, requests.ConnectionError) as e:
            alasan = f"{type(e).__name__}: {e}"
        else:
            if r.status_code == 429 or r.status_code >= 500:
                alasan = f"HTTP {r.status_code}"
            else:
                r.raise_for_status()
                return r.json()
        if attempt < config.MAX_RETRIES - 1:
            sleep(config.REQUEST_DELAY_SEC * 2 ** (attempt + 1))
    raise CrawlError(f"offset {offset} gagal setelah {config.MAX_RETRIES} percobaan ({alasan})")


def slim_job(job: dict) -> dict:
    """Simpan hanya field whitelist. `company` dan `company_info` dipangkas agar tidak ada data kontak."""
    out = {k: job.get(k) for k in config.RAW_KEEP_KEYS if k in job}
    if isinstance(job.get("company"), dict):
        out["company"] = {"code": job["company"].get("code")}
    if isinstance(job.get("company_info"), dict):
        out["company_info"] = {"description": job["company_info"].get("description")}
    return out


def crawl_all(session=None, limit: int = config.PAGE_SIZE, max_pages: int | None = None,
              sleep=time.sleep) -> tuple[list[dict], dict]:
    """Loop semua halaman sampai habis, dengan jeda antar request dan tanpa id ganda.

    Urutan hasil endpoint Kalibrr tidak stabil antar request (halaman yang sama bisa berbeda isi),
    sehingga paging dengan offset bisa mengulang sebagian lowongan dan melewatkan yang lain. Karena itu,
    bila jumlah lowongan unik masih di bawah `count`, dilakukan satu request pelengkap dengan
    `limit = count` (offset 0) yang mengembalikan seluruh daftar. Request pelengkap tidak dijalankan
    bila `max_pages` dibatasi (mode demo).
    """
    session = session or make_session()
    jobs: list[dict] = []
    seen: set = set()
    offset, n_request, count = 0, 0, 0

    def tambah(halaman: list[dict]) -> int:
        baru = 0
        for j in halaman:
            if j.get("id") not in seen:
                seen.add(j.get("id"))
                jobs.append(slim_job(j))
                baru += 1
        return baru

    while max_pages is None or n_request < max_pages:
        if n_request:
            sleep(config.REQUEST_DELAY_SEC)
        data = fetch_page(session, offset, limit, sleep=sleep)
        n_request += 1
        count = int(data.get("count") or 0)
        halaman = data.get("jobs") or []
        if not halaman:
            break
        tambah(halaman)
        offset += limit
        if offset >= count:
            break

    n_pelengkap = 0
    if max_pages is None and len(jobs) < count:
        sleep(config.REQUEST_DELAY_SEC)
        data = fetch_page(session, 0, count, sleep=sleep)
        n_request += 1
        n_pelengkap = tambah(data.get("jobs") or [])
    return jobs, {"n_request": n_request, "count_dilaporkan": count, "n_lowongan": len(jobs),
                  "n_pelengkap": n_pelengkap}


def save_raw(jobs: list[dict], run_date: date | None = None, raw_dir: Path = config.RAW_DIR) -> Path:
    """Simpan ke data/raw/kalibrr_YYYYMMDD.json. Berkas mentah tidak pernah ditimpa."""
    run_date = run_date or date.today()
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"kalibrr_{run_date:%Y%m%d}.json"
    if path.exists():
        raise FileExistsError(f"{path.name} sudah ada; data mentah tidak boleh ditimpa")
    path.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")
    return path


def _ids(path: Path) -> set:
    return {j["id"] for j in json.loads(Path(path).read_text(encoding="utf-8"))}


def _raw_files(raw_dir: Path) -> list[Path]:
    return sorted(Path(raw_dir).glob("kalibrr_*.json"))


def append_crawl_log(raw_path: Path, stats: dict, raw_dir: Path = config.RAW_DIR) -> dict:
    """Tambah satu baris log: berapa lowongan baru dan berapa yang sudah pernah terambil."""
    raw_path = Path(raw_path)
    sebelumnya: set = set()
    for f in _raw_files(raw_dir):
        if f.name < raw_path.name:
            sebelumnya |= _ids(f)
    sekarang = _ids(raw_path)
    row = {
        "tanggal": raw_path.stem.split("_")[-1],
        "berkas": raw_path.name,
        "n_request": stats["n_request"],
        "count_dilaporkan": stats["count_dilaporkan"],
        "n_lowongan": len(sekarang),
        "n_pelengkap": stats.get("n_pelengkap", 0),
        "n_baru": len(sekarang - sebelumnya),
        "n_duplikat": len(sekarang & sebelumnya),
        "total_unik": len(sekarang | sebelumnya),
    }
    log_path = Path(raw_dir) / "crawl_log.csv"
    baru = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if baru:
            w.writeheader()
        w.writerow(row)
    return row


def load_all_raw(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame:
    """Gabungkan semua putaran: satu baris per id (snapshot terbaru) + first_seen, last_seen, n_snapshot."""
    frames = []
    for f in _raw_files(raw_dir):
        df = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))
        df["snapshot_date"] = pd.to_datetime(f.stem.split("_")[-1], format="%Y%m%d")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"tidak ada kalibrr_*.json di {raw_dir}")
    semua = pd.concat(frames, ignore_index=True)
    ringkas = semua.groupby("id").snapshot_date.agg(first_seen="min", last_seen="max", n_snapshot="size")
    terbaru = semua.sort_values("snapshot_date").drop_duplicates("id", keep="last")
    return terbaru.drop(columns="snapshot_date").merge(ringkas, on="id").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Crawling lowongan Kalibrr (Indonesia)")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="tidak menyimpan, hanya mencetak ringkasan")
    args = ap.parse_args(argv)
    mulai = time.time()
    jobs, stats = crawl_all(max_pages=args.max_pages)
    print(f"n_request={stats['n_request']} count={stats['count_dilaporkan']} "
          f"n_lowongan={stats['n_lowongan']} waktu={time.time() - mulai:.1f}s")
    for j in jobs[:3]:
        print("  -", str(j.get("name")).encode("ascii", "replace").decode())
    if args.dry_run:
        return 0
    path = save_raw(jobs)
    row = append_crawl_log(path, stats)
    print(f"disimpan: {path.name} | baru={row['n_baru']} duplikat={row['n_duplikat']} total_unik={row['total_unik']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
