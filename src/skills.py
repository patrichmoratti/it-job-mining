"""Ekstraksi skill berbasis kamus dari teks lowongan.

Dipakai oleh: klastering (vektor skill, BQ2) dan aturan asosiasi (transaksi skill, BQ3).

Kenapa berbasis kamus: field `job_sds_skills` dari Kalibrr kosong pada sekitar 93% lowongan
(notebook 03, DU-02), jadi skill diekstrak sendiri dengan kamus di
data/external/skills_dictionary.csv (kolom: skill, alias, kategori; alias dipisah `|`).

Pencocokan memakai batas kata khusus, bukan `\\b`, karena `\\b` gagal pada alias seperti
`c++`, `c#`, dan `.net`. Alias juga tidak boleh cocok di dalam kata lain
(`java` tidak cocok di `javascript`, `excel` tidak cocok di `excellent`).
"""

from __future__ import annotations

import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from src import config
from src.preprocessing import strip_html

ATTRIBUTE_PREFIXES = ("edu=", "level=", "fresh_grad=", "tenure=", "skema=")


class SkillPattern(NamedTuple):
    skill: str
    kategori: str
    regex: re.Pattern


def _alias_body(alias: str) -> str:
    bagian = [re.escape(b) for b in alias.strip().lower().split()]
    return r"[\s\-]+".join(bagian)


def load_dictionary(path=config.SKILLS_DICT_PATH) -> list[SkillPattern]:
    df = pd.read_csv(path)
    pola = []
    for skill, alias, kategori in zip(df.skill, df.alias, df.kategori):
        alias_list = sorted({a for a in str(alias).split("|") if a.strip()}, key=len, reverse=True)
        body = "|".join(_alias_body(a) for a in alias_list)
        pola.append(SkillPattern(skill, kategori, re.compile(rf"(?<![a-z0-9+#.])(?:{body})(?![a-z0-9+#])")))
    return pola


def extract_skills(text: str, patterns) -> set[str]:
    teks = (text or "").lower()
    return {p.skill for p in patterns if p.regex.search(teks)}


def skill_text(row) -> str:
    return f"{strip_html(row['description_html'])} {strip_html(row['qualifications_html'])}".strip()


def attribute_items(row) -> list[str]:
    item = []
    if row.get("education_label") not in (None, "Lainnya") and pd.notna(row.get("education_label")):
        item.append(f"edu={row['education_label']}")
    if row.get("experience_label") not in (None, "Lainnya") and pd.notna(row.get("experience_label")):
        item.append(f"level={row['experience_label']}")
    if isinstance(row.get("tenure"), str) and row["tenure"]:
        item.append(f"tenure={row['tenure'].lower()}")
    if bool(row.get("is_open_to_fresh_grads")):
        item.append("fresh_grad=ya")
    if row.get("skema_kerja") in ("WFH", "Hybrid"):
        item.append(f"skema={row['skema_kerja'].lower()}")
    return item


def to_transactions(df: pd.DataFrame, skill_col: str = "skills",
                    include_attributes: bool = True) -> tuple[list[list[str]], int]:
    """Satu lowongan = satu transaksi. Lowongan tanpa skill dibuang (hanya berisi atribut, tidak informatif)."""
    tx, dibuang = [], 0
    for _, row in df.iterrows():
        skills = list(row[skill_col]) if row[skill_col] is not None else []
        if not skills:
            dibuang += 1
            continue
        tx.append(sorted(skills) + (attribute_items(row) if include_attributes else []))
    return tx, dibuang


def to_onehot(df: pd.DataFrame, skill_col: str = "skills") -> pd.DataFrame:
    semua = sorted({s for daftar in df[skill_col] for s in daftar})
    posisi = {s: i for i, s in enumerate(semua)}
    m = np.zeros((len(df), len(semua)), dtype="int8")
    for r, daftar in enumerate(df[skill_col]):
        for s in daftar:
            m[r, posisi[s]] = 1
    return pd.DataFrame(m, index=df.index, columns=semua)


def coverage(df: pd.DataFrame, skill_col: str = "skills") -> float:
    return float(df[skill_col].map(len).gt(0).mean()) if len(df) else 0.0


def sds_overlap(df: pd.DataFrame, patterns) -> dict:
    """Kamus diterapkan pada nama skill bawaan Kalibrr -> himpunan pembanding; berapa yang ditemukan dari teks."""
    benar, total, n = 0, 0, 0
    for skills, sds in zip(df["skills"], df["sds_skills"]):
        bawaan = extract_skills(" ; ".join(sds), patterns) if len(sds) else set()
        if not bawaan:
            continue
        n += 1
        total += len(bawaan)
        benar += len(bawaan & set(skills))
    return {"n_lowongan": n, "recall": benar / total if total else float("nan")}
