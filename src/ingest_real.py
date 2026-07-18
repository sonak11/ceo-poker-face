"""Real-data ingestion: swap this in for data_gen.generate().

Target output: a DataFrame with the same schema as data_gen.generate():
  ticker, sector, quarter, period, prepared_remarks, qa_pairs,
  rev_growth, eps_surprise, margin_delta, fcf_growth, guidance_change,
  est_revision, fwd_return_63d, regime (label — see labeling notes below)

Sources
-------
Transcripts
  * SEC EDGAR 8-K exhibits sometimes include call scripts (free):
      https://efts.sec.gov/LATEST/search-index?q=%22earnings%20call%22&dateRange=custom
  * Motley Fool publishes free transcripts (scrape respectfully, check ToS)
  * Commercial: FactSet / S&P Capital IQ / AlphaSense (has speaker + Q&A tags,
    which map directly onto qa_pairs)

Fundamentals & estimates
  * EDGAR company facts API (free): https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json
      -> revenue, margins, FCF from XBRL tags
  * Earnings surprise & estimate revisions: IBES (WRDS), or free-tier
    proxies from financial data APIs
  * Forward returns: CRSP (WRDS) or any adjusted-price source; compute
    63-trading-day return starting the day AFTER the call (leakage!)

Labeling on real data (no ground-truth regimes exist)
  * Weak labels from rules: language tone percentile vs fundamentals
    composite percentile, thresholded into the 4 regimes
  * Or distant supervision: "bluff" := top-quartile tone AND bottom-quartile
    fundamentals AND negative forward guidance revision next quarter
  * Report label-noise sensitivity; this is where the project gets honest.

Q&A parsing
  * Split transcript on "Operator" / speaker-name lines; pair each analyst
    turn with the following management turn(s).
"""
from __future__ import annotations

import pandas as pd


def load_real_corpus(transcripts_dir: str, fundamentals_csv: str) -> pd.DataFrame:
    raise NotImplementedError(
        "Wire your transcript files + fundamentals here; return the schema "
        "documented above and the rest of the pipeline runs unchanged."
    )
