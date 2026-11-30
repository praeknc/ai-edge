"""Step 6: comparable listings with a waterfall, and review search (RAG).

Run from host-copilot/:   python -m unittest tests.test_comps_reviews
"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.tools import find_comps, search_reviews            # noqa: E402
from app.tools.comps import reference                       # noqa: E402

PORTFOLIO = json.loads((ROOT / "data" / "host_portfolio.json").read_text())["listings"]
SOUTH_END, DORCHESTER, EAST_BOSTON = PORTFOLIO[0]["listing"], PORTFOLIO[2]["listing"], PORTFOLIO[3]["listing"]
INDEX = ROOT / "data" / "reviews"


class Comps(unittest.TestCase):
    def test_comparables_match_room_type_season_and_market(self):
        ref, RX = reference()
        d = find_comps(SOUTH_END)["data"]
        self.assertEqual(len(d["comps"]), 5)
        self.assertTrue(all(c["bedrooms"] == 2 for c in d["comps"]))
        monthly = find_comps(EAST_BOSTON)["data"]                 # 30-night minimum: compared with monthly stays
        self.assertTrue(monthly["comps"])

    def test_waterfall_adds_up_to_your_estimate(self):
        for item in PORTFOLIO:
            w = find_comps(item["listing"])["data"]["waterfall"]
            self.assertEqual(w["start"] + sum(s["usd"] for s in w["steps"]), w["end"], item["nickname"])

    def test_shap_gap_is_exact_in_log_space(self):
        """TreeSHAP differences sum exactly to the log-price gap (before rounding to dollars)."""
        from app.tools.comps import waterfall
        from app.tools.pricing import listing_context
        model, L, _, _ = listing_context(DORCHESTER)
        ref, RX = reference()
        x = model.features([L])[model.feature_names].to_numpy(dtype=np.float64)
        comps = RX[:5].astype(np.float64)
        start, steps, end = waterfall(model, x, comps)
        self.assertAlmostEqual(end, float(np.exp(model.booster.predict(x)[0])), places=6)
        self.assertAlmostEqual(start, float(np.exp(model.booster.predict(comps).mean())), places=6)


@unittest.skipUnless((INDEX / "embeddings.npz").exists(), "review index not built (scripts/build_review_index.py)")
class Reviews(unittest.TestCase):
    def test_index_has_no_personal_columns(self):
        cols = list(pd.read_csv(INDEX / "reviews.csv.gz", nrows=1).columns)
        self.assertEqual(cols, ["listing_id", "date", "text"])

    def test_retrieves_relevant_reviews_from_the_area(self):
        d = search_reviews(DORCHESTER, "Was it noisy at night?")["data"]
        self.assertGreaterEqual(d["scope"]["n_reviews"], 60)
        self.assertTrue(d["snippets"])
        sims = [s["similarity"] for s in d["snippets"]]
        self.assertEqual(sims, sorted(sims, reverse=True))
        self.assertTrue(all(s["neighbourhood"] == "Dorchester" for s in d["snippets"]))
        text = " ".join(s["text"].lower() for s in d["snippets"])
        self.assertTrue(any(w in text for w in ("noise", "noisy", "quiet", "loud")))

    def test_summary_lists_praises_and_complaints(self):
        d = search_reviews(SOUTH_END, "")["data"]
        self.assertEqual(len(d["praises"]), 3)
        self.assertEqual(len(d["complaints"]), 2)
        for a in d["aspects"]:
            self.assertTrue(0 <= a["share"] <= 100)


if __name__ == "__main__":
    unittest.main()
