"""find_comps: the most similar real listings and a SHAP waterfall of the price gap.

Comparable listings are training listings of the same season, room type and stay market (nightly or monthly),
ranked by a distance that weighs
1 km of location about the same as 1 bedroom, 2 guests or 1 bathroom of difference.

The waterfall explains the gap between the comparables' average model estimate and your estimate. LightGBM's
TreeSHAP values add up exactly to each log prediction, so the gap in log price is the sum of the per-feature
differences (yours minus the comparables' average). Features are grouped into families, and each family's
log difference is turned into dollars step by step, so the bars add up exactly to your estimate.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from model import vocab
from app.tools.pricing import CAVEAT, interval_note, listing_context, money, priced, summary

ART = Path(__file__).resolve().parents[2] / "model" / "artifacts"
FAMILIES = [  # (family, feature-name test), first match wins
    ("Location", lambda f: f in ("latitude", "longitude", "dist_km", "n_landmarks_2km", "d_nearest_landmark")
     or f.startswith(("d_", "nb_", "zone_", "ring_", "supply_"))),
    ("Bathroom type", lambda f: f == "baths_shared"),
    ("Size and beds", lambda f: f in ("bedrooms", "bedrooms_known", "accommodates", "bedrooms_d", "beds", "baths")),
    ("Room and property type", lambda f: f in ("private_room", "hotel_room") or f.startswith("prop_")),
    ("Amenities", lambda f: f.startswith("am_")),
    ("Reviews and ratings", lambda f: f.startswith("rs_") or f in ("log_reviews", "reviews_per_month",
     "number_of_reviews_ltm", "has_review_scores", "months_since_first_review", "days_since_review")),
    ("Stay rules and licence", lambda f: f in ("log_min_nights", "availability_365", "licensed", "exempt")),
    ("Host", lambda f: f in ("host_size_band", "superhost", "identity_verified", "tenure_q")),
    ("Title and description", lambda f: f.startswith("kw_") or f == "desc_len"),
    ("Season and night", lambda f: f == "q_sep" or f.startswith("quote_dow_")),
]


@lru_cache(maxsize=1)
def reference():
    """Training listings (key fields and real prices) and their feature rows, in the same order."""
    ref = pd.read_csv(ART / "reference.csv.gz")
    X = np.load(ART / "reference_features.npz")["X"]
    return ref, X


def family_of(feature):
    return next((name for name, test in FAMILIES if test(feature)), "Other")


def nearest(L, ref, RX, names, k):
    """Indices of the k most similar training listings and their distances. Same season, room type and stay
    market (nightly: minimum stay under 28 nights; monthly: 28+), the last relaxed if fewer than k match."""
    room = "Private room" if L["room_type"] == "Shared room" else L["room_type"]
    pool = ref[(ref.quarter == L["quarter"]) & (ref.room_type == room)]
    monthly = np.expm1(RX[pool.index, names.index("log_min_nights")]) >= 27.5
    same_market = monthly == (L["minimum_nights"] >= 28)
    if same_market.sum() >= k:
        pool = pool[same_market]
    d_km = np.sqrt(((pool.latitude - L["lat"]) * 111.0) ** 2 + ((pool.longitude - L["lon"]) * 82.0) ** 2)
    score = np.sqrt(d_km ** 2 + (pool.bedrooms.fillna(9) - L["bedrooms"]) ** 2
                    + ((pool.accommodates - L["accommodates"]) / 2) ** 2 + (pool.baths.fillna(9) - L["baths"]) ** 2)
    order = np.argsort(score.to_numpy())[:k]
    return pool.index[order].to_numpy(), d_km.to_numpy()[order]


def waterfall(model, x_you, X_comps):
    """Dollar steps from the comparables' average estimate to yours, one step per feature family."""
    names = model.feature_names
    c_you = model.booster.predict(x_you, pred_contrib=True)[0]
    c_comps = model.booster.predict(X_comps, pred_contrib=True).mean(axis=0)
    diff = pd.Series(c_you[:-1] - c_comps[:-1], index=names)
    by_family = diff.groupby(diff.index.map(family_of)).sum()
    start = float(np.exp(c_comps.sum()))
    steps, level = [], start
    for fam in by_family.abs().sort_values(ascending=False).index:
        new = level * float(np.exp(by_family[fam]))
        top = diff[diff.index.map(family_of) == fam].abs().sort_values(ascending=False).index[:3]
        steps.append({"family": fam, "usd": round(new - level, 2), "top_features": list(top)})
        level = new
    return start, steps, level


def amenity_differences(L, comps):
    """Amenities most comparables have and you lack, and the reverse (majority of the comparables)."""
    keys = [k for k in vocab.AMENITIES if k in comps.columns]
    share = comps[keys].mean()
    yours = {k for k, v in L["amenities"].items() if v}
    they_have = [vocab.label(k) for k in keys if share[k] >= 0.6 and k not in yours]
    you_have = [vocab.label(k) for k in keys if share[k] <= 0.4 and k in yours]
    return they_have, you_have


def find_comps(listing, k=5):
    """The k most similar real listings, their prices, amenity differences, and a waterfall of the price gap."""
    k = int(max(3, min(10, k)))
    model, L, filled, zone = listing_context(listing)
    ref, RX = reference()
    idx, dist = nearest(L, ref, RX, model.feature_names, k)
    comps = ref.loc[idx]
    x_you = model.features([L])[model.feature_names].to_numpy(dtype=np.float64)
    X_comps = RX[idx].astype(np.float64)
    start, steps, end = waterfall(model, x_you, X_comps)
    you = priced(model.price([L])[0])
    est_comps = np.exp(model.booster.predict(X_comps))
    they_have, you_have = amenity_differences(L, comps)
    rows = [{"neighbourhood": r.neighbourhood, "distance_km": round(float(d), 2), "bedrooms": None if pd.isna(r.bedrooms) else int(r.bedrooms),
             "guests": int(r.accommodates), "baths": None if pd.isna(r.baths) else float(r.baths),
             "price": money(r.price), "estimate": money(e)}
            for (_, r), d, e in zip(comps.iterrows(), dist, est_comps)]
    shown = [{**st, "usd": money(st["usd"])} for st in steps if abs(st["usd"]) >= 0.5]
    if shown:                                     # rounding: let the largest step absorb it so the bars add up
        big = max(shown, key=lambda st: abs(st["usd"]))
        big["usd"] += you["price"] - money(start) - sum(st["usd"] for st in shown)
    data = {
        "you": you, "comps": rows, "k": k,
        "comps_median_price": money(np.median(comps.price)), "comps_average_estimate": money(start),
        "waterfall": {"start": money(start), "end": you["price"], "steps": shown},
        "they_have": they_have, "you_have": you_have,
        "method": ("Comparables: same season, room type and stay market, nearest by location (1 km), bedrooms, guests/2 and "
                   "bathrooms. Waterfall: TreeSHAP differences between your listing and the comparables' average, "
                   "grouped into feature families."),
        "interval": interval_note(model), "listing": summary(L, zone), "filled_fields": filled, "caveat": CAVEAT,
    }
    return {"component": "comps_waterfall", "data": data}
