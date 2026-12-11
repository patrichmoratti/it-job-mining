"""Tahap 3 CRISP-DM (Data Preparation), bagian teks: pra-proses teks lowongan (campuran Indonesia + Inggris).

Urutan langkah:
    1. strip_html        : deskripsi Kalibrr berbentuk HTML -> teks polos.
    2. remove_contacts   : hapus URL, email, dan nomor telepon.
    3. clean_text        : case folding, token teknis dijaga (c++ -> cplusplus), hapus angka dan tanda baca.
    4. normalize_words   : kata tidak baku -> baku (data/external/normalisasi.csv).
    5. remove_stopwords  : stopword Indonesia (Sastrawi) + Inggris (scikit-learn) + domain lowongan.
    6. stem_text         : stemming Sastrawi; token kamus skill dilindungi agar istilah teknis tidak rusak.

`TextPreprocessor` membungkus rangkaian ini sebagai transformer scikit-learn yang stateless, sehingga
model yang disimpan bisa menerima teks mentah (termasuk HTML) langsung dari dashboard.
"""

from __future__ import annotations

import html as html_lib
import re
from functools import lru_cache

import pandas as pd
from bs4 import BeautifulSoup
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src import config

TECH_TOKENS = {
    "asp.net": "aspnet",
    "vb.net": "vbnet",
    "node.js": "nodejs",
    "vue.js": "vuejs",
    "next.js": "nextjs",
    "react.js": "reactjs",
    "c++": "cplusplus",
    "c#": "csharp",
    ".net": "dotnet",
}

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")
_PHONE_RE = re.compile(
    r"(\(0\d{2,3}\)[\s.-]?\d{3,4}[\s.-]?\d{3,5}"          # (021) 555-1234
    r"|(?<!\w)(\+62|62|0)[\s.-]?\d{2,4}[\s.-]?\d{3,4}[\s.-]?\d{3,5}(?!\w))"  # 0812-3456-7890, +62 21 555 1234
)
_TECH_RE = re.compile("|".join(re.escape(k) for k in sorted(TECH_TOKENS, key=len, reverse=True)))


def strip_html(html: str | None) -> str:
    if not isinstance(html, str) or not html:
        return ""
    teks = BeautifulSoup(html, "html.parser").get_text(" ")
    return re.sub(r"\s+", " ", html_lib.unescape(teks)).strip()


def remove_contacts(text: str) -> str:
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def clean_text(text: str) -> str:
    text = (text or "").lower()
    text = _TECH_RE.sub(lambda m: f" {TECH_TOKENS[m.group(0)]} ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=1)
def load_normalization() -> dict[str, str]:
    df = pd.read_csv(config.NORMALIZATION_PATH)
    return dict(zip(df.tidak_baku.str.strip(), df.baku.str.strip()))


def normalize_words(text: str, mapping: dict[str, str] | None = None) -> str:
    mapping = load_normalization() if mapping is None else mapping
    for kunci in sorted(mapping, key=lambda k: (len(k.split()), len(k)), reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(kunci)}(?!\w)", mapping[kunci], text)
    return text


def _domain_stopwords() -> set[str]:
    baris = config.STOPWORDS_DOMAIN_PATH.read_text(encoding="utf-8").splitlines()
    return {b.strip().lower() for b in baris if b.strip() and not b.startswith("#")}


@lru_cache(maxsize=1)
def _raw_stopwords() -> frozenset[str]:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

    return frozenset(set(StopWordRemoverFactory().get_stop_words()) | set(ENGLISH_STOP_WORDS) | _domain_stopwords())


# "IT" (information technology) bertabrakan dengan kata ganti Inggris "it", jadi selalu dilindungi.
SELALU_DILINDUNGI = frozenset({"it"})


@lru_cache(maxsize=1)
def alias_tokens() -> frozenset[str]:
    """Token alias kamus skill (setelah clean_text) yang dilindungi dari stopword dan stemming.

    Alias satu kata dilindungi seluruhnya. Pada alias frasa (misal "fluent in english"), kata fungsi
    seperti "in", "di", "to" tidak ikut dilindungi agar tidak tersisa di teks bersih.
    """
    df = pd.read_csv(config.SKILLS_DICT_PATH)
    sw = _raw_stopwords()
    tokens: set[str] = set(SELALU_DILINDUNGI)
    for skill, alias in zip(df.skill, df.alias):
        for a in [skill, *str(alias).split("|")]:
            bagian = clean_text(a).split()
            tokens.update(bagian if len(bagian) == 1 else [b for b in bagian if b not in sw])
    return frozenset(tokens)


def build_stopwords(keep: frozenset[str] | None = None) -> frozenset[str]:
    keep = alias_tokens() if keep is None else keep
    return frozenset(_raw_stopwords() - set(keep))


@lru_cache(maxsize=1)
def _default_stopwords() -> frozenset[str]:
    return build_stopwords()


def remove_stopwords(text: str, stopwords: frozenset[str] | None = None) -> str:
    sw = _default_stopwords() if stopwords is None else stopwords
    return " ".join(t for t in text.split() if t not in sw and (len(t) > 1 or t in {"c", "r"}))


@lru_cache(maxsize=1)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

    stemmer = StemmerFactory().create_stemmer()
    # Sastrawi menyimpan kamus kata dasar (~30 ribu kata) sebagai list, sehingga setiap pengecekan
    # `word in list` lambat (sekitar 50 ms per token). Mengganti ke set tidak mengubah hasil stemming.
    kamus = stemmer.delegatedStemmer.dictionary
    kamus.words = set(kamus.words)
    return stemmer


@lru_cache(maxsize=200_000)
def _stem_token(token: str) -> str:
    return _stemmer().stem(token)


def stem_text(text: str, protected: frozenset[str] | None = None) -> str:
    protected = alias_tokens() if protected is None else protected
    return " ".join(t if t in protected else _stem_token(t) for t in text.split())


def preprocess(text: str | None, stem: bool = False) -> str:
    """Rangkaian lengkap; input boleh HTML mentah. Hasilnya idempoten untuk stem=False."""
    t = clean_text(remove_contacts(strip_html(text)))
    t = remove_stopwords(normalize_words(t))
    return stem_text(t) if stem else t


def preprocess_steps(text: str) -> pd.DataFrame:
    langkah = [("1. Teks asli (HTML)", text or "")]
    langkah.append(("2. Hapus tag HTML", strip_html(text)))
    langkah.append(("3. Hapus URL, email, telepon", remove_contacts(langkah[-1][1])))
    langkah.append(("4. Case folding, hapus angka dan tanda baca", clean_text(langkah[-1][1])))
    langkah.append(("5. Normalisasi kata tidak baku", normalize_words(langkah[-1][1])))
    langkah.append(("6. Hapus stopword", remove_stopwords(langkah[-1][1])))
    langkah.append(("7. Stemming (Sastrawi, token skill dilindungi)", stem_text(langkah[-1][1])))
    return pd.DataFrame(langkah, columns=["langkah", "hasil"])


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Transformer stateless: teks mentah -> teks bersih (`preprocess`)."""

    def __init__(self, stem: bool = False):
        self.stem = stem

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [preprocess(x if isinstance(x, str) else "", stem=self.stem) for x in X]
