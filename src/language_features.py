"""Management-language model: interpretable linguistic features + text embeddings.

Feature families
  * tone            : positive/negative lexicon rates (Loughran-McDonald style)
  * uncertainty     : hedge-word rate
  * defensiveness   : pushback-phrase rate in Q&A
  * evasiveness     : non-answer rate — answers with low numeric density + deflection
  * specificity     : numbers per sentence (quantified claims)
  * fwd_optimism    : forward-looking terms co-occurring with positive words
  * qa_gap          : Q&A tone minus prepared-remarks tone (defensive pivot)
  * *_delta         : change vs the same company's previous quarter
  * emb_*           : TF-IDF -> TruncatedSVD dense embedding (swap: FinBERT/
                      sentence-transformers pooled embeddings — same interface)

The lexicons below are compact demo subsets. For real data, load the full
Loughran-McDonald Master Dictionary (https://sraf.nd.edu/loughranmcdonald-master-dictionary/).
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

POSITIVE = {"outstanding", "exceptional", "record", "thrilled", "pleased", "strength",
            "strong", "robust", "excited", "confident", "momentum", "great", "tremendous",
            "working", "opportunity", "stronger", "best", "solid", "growth", "grew"}
NEGATIVE = {"decline", "deceleration", "delayed", "headwind", "weak", "miss", "shortfall",
            "pressure", "difficult", "challenging", "conservatively", "cautious"}
UNCERTAIN = {"perhaps", "may", "might", "uncertainty", "approximately", "roughly",
             "watching", "early", "depends", "could", "timing"}
FWD_LOOKING = {"will", "expect", "outlook", "ahead", "future", "next", "trajectory",
               "long-term", "pipeline", "guidance"}
DEFLECT = {"step back", "bigger picture", "moving pieces", "not going to", "do not break out",
           "not something we break out", "level of detail", "way to think about it",
           "directionally"}
PUSHBACK = {"push back", "premise", "misreading", "not apples", "view has not changed",
            "do not see it that way"}

_WORD = re.compile(r"[a-z']+")
_NUM = re.compile(r"\d[\d,\.]*")


def _tok(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _rate(tokens, lex):
    return sum(t in lex for t in tokens) / max(len(tokens), 1)


def _phrase_rate(text, phrases):
    t = text.lower()
    return sum(p in t for p in phrases)


def _tone(text: str) -> float:
    toks = _tok(text)
    p, n = _rate(toks, POSITIVE), _rate(toks, NEGATIVE)
    return (p - n) / (p + n + 1e-6)


def _specificity(text: str) -> float:
    sents = max(text.count("."), 1)
    return len(_NUM.findall(text)) / sents


def answer_evasiveness(answer: str) -> float:
    """Per-answer score in [0, 1]: deflection phrases + missing numbers."""
    deflect = min(_phrase_rate(answer, DEFLECT), 3) / 3
    push = min(_phrase_rate(answer, PUSHBACK), 2) / 2
    no_numbers = 1.0 if not _NUM.search(answer) else 0.0
    return float(np.clip(0.5 * deflect + 0.3 * push + 0.35 * no_numbers, 0, 1))


def call_features(prepared: str, qa_pairs) -> dict:
    full = prepared + " " + " ".join(a for _, a in qa_pairs)
    toks_full = _tok(full)
    qa_text = " ".join(a for _, a in qa_pairs)
    ev_scores = [answer_evasiveness(a) for _, a in qa_pairs]
    f = {
        "tone": _tone(full),
        "tone_prepared": _tone(prepared),
        "tone_qa": _tone(qa_text) if qa_text else 0.0,
        "uncertainty": _rate(toks_full, UNCERTAIN),
        "defensiveness": _phrase_rate(qa_text, PUSHBACK) / max(len(qa_pairs), 1),
        "evasiveness": float(np.mean(ev_scores)) if ev_scores else 0.0,
        "max_evasiveness": float(np.max(ev_scores)) if ev_scores else 0.0,
        "specificity": _specificity(full),
        "fwd_optimism": _rate(toks_full, FWD_LOOKING) * (1 + _tone(full)),
    }
    f["qa_gap"] = f["tone_qa"] - f["tone_prepared"]
    return f


LANG_COLS = ["tone", "tone_prepared", "tone_qa", "uncertainty", "defensiveness",
             "evasiveness", "max_evasiveness", "specificity", "fwd_optimism", "qa_gap"]
DELTA_COLS = [c + "_delta" for c in ["tone", "evasiveness", "uncertainty", "specificity"]]


def build_language_frame(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(
        [call_features(r.prepared_remarks, r.qa_pairs) for r in df.itertuples()],
        index=df.index,
    )
    out = pd.concat([df[["ticker", "quarter"]], feats], axis=1)
    out = out.sort_values(["ticker", "quarter"])
    for c in ["tone", "evasiveness", "uncertainty", "specificity"]:
        out[c + "_delta"] = out.groupby("ticker")[c].diff().fillna(0.0)
    return out.loc[df.index].drop(columns=["ticker", "quarter"])


class TextEmbedder:
    """TF-IDF -> SVD dense embeddings. fit() ONLY on training rows (leakage!).

    Drop-in replacement for a transformer:
        emb = model.encode(texts)   # sentence-transformers / FinBERT pooled
    """

    def __init__(self, dim: int = 48):
        self.vec = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), min_df=3)
        self.svd = TruncatedSVD(n_components=dim, random_state=0)
        self.dim = dim

    @staticmethod
    def corpus(df: pd.DataFrame) -> list[str]:
        return [r.prepared_remarks + " " + " ".join(a for _, a in r.qa_pairs)
                for r in df.itertuples()]

    def fit(self, train_df: pd.DataFrame):
        X = self.vec.fit_transform(self.corpus(train_df))
        self.svd.fit(X)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        Z = self.svd.transform(self.vec.transform(self.corpus(df)))
        return pd.DataFrame(Z, index=df.index,
                            columns=[f"emb_{i}" for i in range(self.dim)])
