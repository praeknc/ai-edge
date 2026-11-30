"""Build the review search index (RAG over guest reviews of the training listings).

For every training listing (model/artifacts/reference.csv.gz) take its most recent reviews before the snapshot,
clean them, embed them with BAAI/bge-small-en-v1.5 (fastembed, ONNX, no PyTorch) and save a small index that is
committed to the repository and loaded by app/tools/reviews.py (FAISS inner-product search).

Privacy: reviewer names and reviewer ids are never read into the index; review ids are dropped. Only the review
text, its date and the listing id remain.

Inputs:  Inside Airbnb reviews.csv.gz per quarter in --raw-dir (default ../airbnb-pricing/data/raw/<quarter>/,
         downloaded by airbnb-pricing/scripts/download_data.py; not committed)
Outputs: data/reviews/reviews.csv.gz   listing_id, date, text
         data/reviews/embeddings.npz   int8 embeddings (unit vectors x 127), same row order
Run:     python scripts/build_review_index.py [--raw-dir PATH] [--per-listing 5]
"""
import argparse
import html
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "reviews"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
SNAPSHOTS = {"2026Q2": "2026-06-16", "2026Q3": "2026-09-20"}
MIN_CHARS, MAX_CHARS = 40, 500


def clean(text):
    """Plain text, single spaces, at most MAX_CHARS (cut at a word); None if too short or mostly non-English."""
    t = html.unescape(re.sub(r"<[^>]+>", " ", str(text)))
    t = re.sub(r"\s+", " ", t).strip()
    letters = [c for c in t if c.isalpha()]
    if len(t) < MIN_CHARS or not letters or sum(c.isascii() for c in letters) / len(letters) < 0.9:
        return None
    if len(t) > MAX_CHARS:
        t = t[:MAX_CHARS].rsplit(" ", 1)[0] + "…"
    return t


def recent_reviews(raw_dir, ids_by_quarter, per_listing):
    """The most recent cleaned reviews of each training listing (only columns without personal data are read)."""
    parts = []
    for q, date in SNAPSHOTS.items():
        r = pd.read_csv(Path(raw_dir) / q / "reviews.csv.gz", usecols=["listing_id", "id", "date", "comments"])
        r = r[r.listing_id.isin(ids_by_quarter[q]) & (r.date <= date)]
        parts.append(r)
    r = pd.concat(parts).drop_duplicates("id")                    # Sep files repeat June's reviews
    r["text"] = r.comments.map(clean)
    r = r.dropna(subset=["text"]).sort_values("date", ascending=False)
    r = r.groupby("listing_id", sort=False).head(per_listing)
    return r[["listing_id", "date", "text"]].reset_index(drop=True)


def embed(texts):
    from fastembed import TextEmbedding
    model = TextEmbedding(MODEL_NAME)
    out, t0 = [], time.time()
    for i in range(0, len(texts), 2000):
        out.extend(model.passage_embed(texts[i:i + 2000], batch_size=64))
        print(f"  embedded {min(i + 2000, len(texts)):,}/{len(texts):,} ({time.time() - t0:.0f}s)", flush=True)
    E = np.asarray(out, dtype=np.float32)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT.parent / "airbnb-pricing" / "data" / "raw"))
    ap.add_argument("--per-listing", type=int, default=5)
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    ref = pd.read_csv(ROOT / "model" / "artifacts" / "reference.csv.gz", usecols=["id", "quarter"])
    ids_by_quarter = {q: set(ref.loc[ref.quarter == q, "id"]) for q in SNAPSHOTS}
    reviews = recent_reviews(args.raw_dir, ids_by_quarter, args.per_listing)
    print(f"{len(reviews):,} reviews from {reviews.listing_id.nunique():,} listings")
    E = embed(reviews.text.tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    reviews.to_csv(OUT / "reviews.csv.gz", index=False)
    np.savez_compressed(OUT / "embeddings.npz", E=np.round(E * 127).astype(np.int8), model=MODEL_NAME)
    sizes = {p.name: f"{p.stat().st_size / 1e6:.1f} MB" for p in OUT.iterdir()}
    print("wrote", sizes)


if __name__ == "__main__":
    sys.exit(main())
