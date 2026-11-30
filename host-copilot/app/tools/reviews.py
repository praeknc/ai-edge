"""search_reviews: retrieval over guest reviews of comparable listings (RAG), plus a praise / complaint summary.

Retrieval: reviews of the training listings are embedded with BAAI/bge-small-en-v1.5 (scripts/build_review_index.py).
For a host's question, the reviews of comparable listings in the area are selected (same neighbourhood and room
type, widened when there are too few), the question is embedded with the same model, and FAISS returns the most
similar reviews within that set. The language model (Claude mode) summarises only these snippets.

Summary ("review gap"): the share of reviews mentioning each aspect (keyword lists from the research notebooks),
for higher-priced and lower-priced comparable listings (split at the median price). These are reviews of similar
listings, not of the host's own listing, and keyword counts are a rough signal.
"""
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from model.loader import ef
from app.tools.pricing import listing_context, summary

ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "data" / "reviews"
MIN_SCOPE = 60
ASPECTS = {  # key: (label, kind)
    "asp_clean": ("Cleanliness", "praise"), "asp_location": ("Location", "praise"), "asp_host": ("Host communication", "praise"),
    "asp_spacious": ("Space", "praise"), "asp_quiet": ("Quiet", "praise"), "asp_transit": ("Transit (the T)", "praise"),
    "asp_luxury": ("Style and design", "praise"), "asp_view": ("View", "praise"),
    "asp_noise": ("Noise", "complaint"), "asp_small": ("Small or cramped", "complaint"),
    "asp_dirty": ("Dirt, smells or pests", "complaint"), "asp_problem": ("Broken things and problems", "complaint"),
}
DEFAULT_QUERY = "What do guests like and dislike about their stay?"


@lru_cache(maxsize=1)
def index():
    """Review table (with listing area and price), unit-vector embeddings and a FAISS inner-product index."""
    import faiss
    reviews = pd.read_csv(INDEX / "reviews.csv.gz")
    E = np.load(INDEX / "embeddings.npz")["E"].astype(np.float32) / 127.0
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    ref = pd.read_csv(ROOT / "model" / "artifacts" / "reference.csv.gz",
                      usecols=["id", "quarter", "neighbourhood", "room_type", "latitude", "longitude", "price"])
    latest = ref.sort_values("quarter").groupby("id").last()          # September price when listed in both
    reviews = reviews.join(latest, on="listing_id")
    for key, pattern in ef.ASPECTS.items():
        reviews[key] = reviews.text.str.contains(pattern, flags=re.I, regex=True)
    idx = faiss.IndexFlatIP(E.shape[1])
    idx.add(E)
    return reviews, E, idx


@lru_cache(maxsize=1)
def query_model():
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from fastembed import TextEmbedding
    return TextEmbedding("BAAI/bge-small-en-v1.5")


def embed_query(text):
    v = np.asarray(list(query_model().query_embed([text]))[0], dtype=np.float32)
    return v / np.linalg.norm(v)


def scope(L, reviews):
    """Rows of reviews from comparable listings: same neighbourhood and room type, then the neighbourhood,
    then the same room type within 2 km, until at least MIN_SCOPE reviews."""
    room = "Private room" if L["room_type"] == "Shared room" else L["room_type"]
    hood = reviews.neighbourhood == L["neighbourhood"]
    km = np.sqrt(((reviews.latitude - L["lat"]) * 111.0) ** 2 + ((reviews.longitude - L["lon"]) * 82.0) ** 2)
    kinds = {"Entire home/apt": "entire homes", "Private room": "private rooms", "Hotel room": "hotel rooms"}
    steps = [(hood & (reviews.room_type == room), f"{kinds.get(room, room)} in {L['neighbourhood']}"),
             (hood, f"listings in {L['neighbourhood']}"),
             ((km <= 2) & (reviews.room_type == room), f"{kinds.get(room, room)} within 2 km")]
    for mask, desc in steps:
        if mask.sum() >= MIN_SCOPE:
            return np.where(mask)[0], desc
    return np.where(steps[-1][0])[0], steps[-1][1]


def retrieve(q_vec, rows, k):
    """FAISS search restricted to the given review rows; returns (rows, similarities), best first."""
    import faiss
    reviews, E, idx = index()
    params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(rows.astype(np.int64)))
    sims, ids = idx.search(q_vec[None, :], min(k, len(rows)), params=params)
    keep = ids[0] >= 0
    return ids[0][keep], sims[0][keep]


def aspect_table(sub, sims):
    """Share of reviews mentioning each aspect, overall and for higher- vs lower-priced listings."""
    high = sub.price >= sub.price.median()
    out = []
    for key, (label, kind) in ASPECTS.items():
        hits = sub[key].to_numpy()
        example = None
        if hits.any():
            best = np.argmax(np.where(hits, sims, -np.inf))
            example = sub.text.iloc[best]
        out.append({"key": key, "label": label, "kind": kind, "share": round(100 * hits.mean(), 1),
                    "share_high": round(100 * sub.loc[high, key].mean(), 1),
                    "share_low": round(100 * sub.loc[~high, key].mean(), 1),
                    "gap": round(100 * (sub.loc[high, key].mean() - sub.loc[~high, key].mean()), 1),
                    "example": example})
    return out


def search_reviews(listing, query=None, k=6):
    """Reviews of comparable listings most relevant to the question, and what guests praise and complain about."""
    query = (query or "").strip() or DEFAULT_QUERY
    model, L, filled, zone = listing_context(listing)
    reviews, E, _ = index()
    rows, scope_desc = scope(L, reviews)
    q = embed_query(query)
    top, top_sims = retrieve(q, rows, int(max(3, min(10, k))))
    sub = reviews.iloc[rows]
    sims_all = E[rows] @ q
    aspects = aspect_table(sub, sims_all)
    praises = sorted([a for a in aspects if a["kind"] == "praise"], key=lambda a: -a["share"])[:3]
    complaints = sorted([a for a in aspects if a["kind"] == "complaint"], key=lambda a: -a["share"])[:2]
    snippets = [{"text": reviews.text.iloc[i], "date": reviews.date.iloc[i], "neighbourhood": reviews.neighbourhood.iloc[i],
                 "listing_price": int(round(reviews.price.iloc[i])), "similarity": round(float(s), 3)}
                for i, s in zip(top, top_sims)]
    data = {
        "query": query, "snippets": snippets,
        "scope": {"description": scope_desc, "n_reviews": int(len(rows)), "n_listings": int(sub.listing_id.nunique()),
                  "median_price": int(round(sub.price.median()))},
        "aspects": aspects, "praises": [a["label"] for a in praises], "complaints": [a["label"] for a in complaints],
        "method": ("Retrieval: bge-small-en-v1.5 embeddings and a FAISS index over recent reviews of comparable "
                   "listings. Aspect shares: keyword matches, split at the comparables' median price."),
        "caveat": ("These are reviews of similar listings nearby, not of your listing. They show what guests notice "
                   "in your area; keyword counts are a rough signal."),
        "listing": summary(L, zone), "filled_fields": filled,
    }
    return {"component": "review_gap", "data": data}
