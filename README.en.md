# Peta Kerja IT (IT Job Map)

[Bahasa Indonesia](README.md) · **English**

*IT job classification, skill profiling, and skill association mining on Indonesian job postings (case study: Kalibrr)*

> This page is a summary. The full documentation, the notebooks, and the dashboard are in Indonesian.

IT job seekers in Indonesia struggle to answer three simple questions: **how many IT jobs actually exist, which roles they contain, and which skills are asked for together.** Recruiters fill in job categories by hand, the same ad is reposted many times, and job titles are inconsistent. This project crawls 2,182 job ads from Kalibrr, filters them down to 861 unique postings, and answers those three questions with data mining. The results can be explored in the **Peta Kerja IT** Streamlit dashboard.

![Overview page of the Peta Kerja IT dashboard: headline IT job-market figures and a map of postings per province](reports/figures/portofolio/sampul.png)

## Key Findings

### How many IT jobs are there really?

About **1 in 4 unique postings is an IT job** (23.34%, the second-largest field). Counting raw ads, IT looks like only 9.26%, because one company placed 58.0% of all ads, almost all of them reposts. After removing duplicate, identical, and near-identical ads, 2,182 ads shrink to 861 unique postings, while the number of IT postings barely changes (202 to 201).

IT jobs are also concentrated and less open to new graduates: **89.6% are in DKI Jakarta**, and only **12.9% accept fresh graduates**, compared with 22.4% across all postings. On the plus side, 13.4% of IT postings offer hybrid or remote work, above the 9.4% average.

![Data cleaning stages: 2,182 ads shrink to 861 unique postings while IT postings stay at about 200](reports/figures/04/01_funnel.png)

### Which IT roles exist?

Based on the skills they ask for, the 199 IT postings that list technical skills split automatically into three roles (K-Means clustering):

| Role | Postings | Typical skills | Open to fresh graduates |
|---|---|---|---|
| Software Developer | 72 | SQL, databases, Git, CI/CD, APIs, React, Java | 9.7% |
| Business Analysis, QA & Project Management | 70 | business analysis, testing, project management, Agile, Jira | 17.1% |
| Infrastructure, Networking & Security | 57 | computer networking, Linux, cyber security, hardware, IT support | 10.5% |

For new graduates, business analysis and QA roles are the most open, and software developer roles the least.

![Role map page: the most requested skills for Software Developers, with SQL asked for in 53% of postings, and a map of IT postings by role](reports/figures/portofolio/peta_peran.png)

### Which skills are asked for together?

IT skills are requested as technology bundles (FP-Growth association rules):

- Postings that ask for CSS **always** ask for HTML too (100%, 18 times more often than the average posting).
- Spring always comes with Java (100%).
- GCP almost always comes with AWS (91%), and Kubernetes with Docker (85%).

In other words, skills are best learned as bundles, not one at a time.

![Skill bundles page: 227 skill pairs in IT postings, the strongest being CSS and HTML](reports/figures/portofolio/paket_skill.png)

## What Was Built

The pipeline runs from a Kalibrr crawler, through data cleaning and deduplication, to four models and a five-page dashboard. It follows CRISP-DM across 9 notebooks and is covered by 221 tests.

**IT job checker.** A text classifier (linear SVM) decides whether a posting is an IT job from its description and qualifications alone, then shows the most influential words. On 173 held-out postings never seen during training, it catches 34 of 40 IT postings and only once flags a non-IT posting as IT (F1 0.907, precision 0.971).

![IT job checker page: a pasted job description is classified as IT or not, with the most influential words shown](reports/figures/portofolio/cek_lowongan.png)

**Data leakage, measured rather than just avoided.** A common mistake is to duplicate IT postings (upsampling) and fit the text features (TF-IDF and SVD) before splitting the data, so copies of the same posting land in both the training and test sets and the score looks too good. With the same model and data, the leaky order gives F1 0.974 and the correct order 0.906: lower, but honest.

![Score comparison: the leaky order of steps gives F1 0.974, the correct order 0.906](reports/figures/05a/02_bocor.png)

**Similar jobs.** For a posting or a pasted text, the system finds the five postings with the most similar content (TF-IDF and cosine similarity).

Success criteria were locked before modeling, and **3 of 5 were met**. The two that fell just short are reported as they are: role-split consistency (ARI 0.698 against a target of 0.70) and similar-job precision (Precision@5 0.696 against 0.70).

## Try It

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Requires Python 3.14. The full steps, including the virtual environment and tests, are in [Cara Menjalankan](README.md#6-cara-menjalankan).

The models, processed data, and raw crawl are committed, so the dashboard runs straight from a clone. To publish it on Streamlit Community Cloud, create an app from this repository with branch `main`, main file `app/streamlit_app.py`, and **Python 3.14** under Advanced settings; it installs the pinned dashboard dependencies from `app/requirements.txt`. Steps are in [Deploy ke Streamlit Community Cloud](README.md#deploy-ke-streamlit-community-cloud).

## What's Inside

| Part | Contents |
|---|---|
| Data collection | Polite crawler for Kalibrr's JSON search endpoint plus BeautifulSoup parsing of detail pages (`src/crawler.py`, `src/detail_parser.py`); follows `robots.txt`, 1.5 s between requests, 25 whitelisted fields, no recruiter personal data |
| Analysis | Nine notebooks following CRISP-DM, from business understanding to evaluation (`notebooks/01` to `06`) |
| Methods | Text classification (BQ1), K-Means role clustering on skill profiles (BQ2), FP-Growth association rules (BQ3), exploratory analysis (BQ4), TF-IDF cosine similar-job search (BQ5) |
| Dashboard | Five-page Streamlit app: overview with an interactive province map, IT job checker, role map, skill bundles, and similar jobs (`app/`) |
| Quality | 221 pytest tests, a notebook structure checker, and verified reproducibility: a clean copy regenerates the metrics, processed data, and models identically |

The data covers postings active on Kalibrr on 30 November 2026 (a single crawl), not the whole Indonesian job market. Photo and font credits are listed in [the Indonesian README](README.md#10-kredit-aset).
