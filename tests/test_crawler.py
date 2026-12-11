import json
from datetime import date

import pytest
import requests

from src.crawler import CrawlError, append_crawl_log, crawl_all, fetch_page, load_all_raw, save_raw, slim_job


def noop(*_):
    return None


def job(i, **kw):
    base = {"id": i, "name": f"job {i}", "slug": f"job-{i}", "description": "<p>d</p>", "qualifications": "<p>q</p>",
            "function": "IT and Software", "company": {"code": "c"}, "job_sds_skills": []}
    base.update(kw)
    return base


def page(ids, count):
    return {"count": count, "jobs": [job(i) for i in ids]}


class Resp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def resp(status, payload=None):
    return Resp(status, payload)


class FakeSession:
    def __init__(self, items):
        self.items = list(items)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(params)
        item = self.items.pop(0)
        return item if isinstance(item, Resp) else Resp(200, item)


def stats(n):
    return {"n_request": 1, "count_dilaporkan": n, "n_lowongan": n, "n_pelengkap": 0}


def test_crawl_stops_at_count_and_dedupes_overlap():
    # count=3; halaman 1 = id 1,2 ; halaman 2 = id 2,3 (count bergeser) ; tidak ada request ke-3
    jobs, st = crawl_all(FakeSession([page([1, 2], 3), page([2, 3], 3)]), limit=2, sleep=noop)
    assert [j["id"] for j in jobs] == [1, 2, 3]
    assert st == {"n_request": 2, "count_dilaporkan": 3, "n_lowongan": 3, "n_pelengkap": 0}


def test_crawl_stops_on_empty_page_then_completes():
    s = FakeSession([page([1], 2), page([], 2), page([1, 2], 2)])
    jobs, st = crawl_all(s, limit=1, sleep=noop)
    assert [j["id"] for j in jobs] == [1, 2] and st["n_request"] == 3 and st["n_pelengkap"] == 1
    assert s.calls[-1] == {"country": "Indonesia", "limit": 2, "offset": 0}


def test_crawl_completion_pass_when_order_unstable():
    # urutan server berubah antar request: halaman 2 mengulang id 1, id 3 tidak pernah muncul di loop halaman
    s = FakeSession([page([1, 2], 3), page([1], 3), page([3, 2, 1], 3)])
    jobs, st = crawl_all(s, limit=2, sleep=noop)
    assert sorted(j["id"] for j in jobs) == [1, 2, 3] and st["n_pelengkap"] == 1 and st["n_request"] == 3


def test_crawl_max_pages():
    jobs, st = crawl_all(FakeSession([page([1], 10)]), limit=1, max_pages=1, sleep=noop)
    assert st["n_request"] == 1 and len(jobs) == 1


def test_fetch_page_sends_country_limit_offset():
    s = FakeSession([page([1], 1)])
    fetch_page(s, 40, limit=20, sleep=noop)
    assert s.calls[0] == {"country": "Indonesia", "limit": 20, "offset": 40}


def test_fetch_page_retries_429_then_raises():
    with pytest.raises(CrawlError):
        fetch_page(FakeSession([resp(429)] * 3), 0, sleep=noop)
    assert fetch_page(FakeSession([resp(503), resp(200, page([1], 1))]), 0, sleep=noop)["count"] == 1


def test_fetch_page_retries_timeout():
    class TimeoutOnce(FakeSession):
        def get(self, url, params=None, timeout=None):
            if not self.calls:
                self.calls.append(params)
                raise requests.Timeout("lambat")
            return super().get(url, params, timeout)
    assert fetch_page(TimeoutOnce([page([1], 1)]), 0, sleep=noop)["count"] == 1


def test_slim_job_drops_unlisted_keys():
    j = slim_job({**job(1), "bookmarked": True, "company": {"code": "x", "description": "d", "user": {"email": "a@b.c"}},
                  "company_info": {"code": "x", "description": "profil", "contact": "08123"}})
    assert "bookmarked" not in j and j["company"] == {"code": "x"} and j["company_info"] == {"description": "profil"}


def test_save_raw_never_overwrites(tmp_path):
    p = save_raw([job(1)], date(2026, 12, 1), tmp_path)
    assert p.name == "kalibrr_20261201.json" and json.loads(p.read_text(encoding="utf-8"))[0]["id"] == 1
    with pytest.raises(FileExistsError):
        save_raw([job(2)], date(2026, 12, 1), tmp_path)


def test_crawl_log_counts_new_vs_duplicate(tmp_path):
    a = save_raw([job(1), job(2)], date(2026, 12, 1), tmp_path)
    append_crawl_log(a, stats(2), tmp_path)
    b = save_raw([job(2), job(3)], date(2026, 12, 3), tmp_path)
    row = append_crawl_log(b, stats(2), tmp_path)
    assert (row["n_baru"], row["n_duplikat"], row["total_unik"]) == (1, 1, 3)
    assert row["n_pelengkap"] == 0
    assert (tmp_path / "crawl_log.csv").read_text(encoding="utf-8").count("\n") == 3


def test_load_all_raw_keeps_latest_snapshot(tmp_path):
    save_raw([job(1, name="lama")], date(2026, 12, 1), tmp_path)
    save_raw([job(1, name="baru")], date(2026, 12, 3), tmp_path)
    df = load_all_raw(tmp_path)
    assert df.loc[0, "name"] == "baru" and df.loc[0, "n_snapshot"] == 2 and str(df.loc[0, "first_seen"].date()) == "2026-12-01"
    assert str(df.loc[0, "last_seen"].date()) == "2026-12-03"
