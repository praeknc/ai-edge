# Host Copilot

**An AI pricing assistant for Boston Airbnb hosts.** A host picks one of their listings and asks questions in plain
English ("What should I charge?", "Can I get $700 a night?", "Is a dishwasher worth it?", "What do guests complain
about near me?"). A language model agent understands the question and calls tools; the tools answer with a
LightGBM pricing model trained on 7,039 Boston listings, a review search index, and a few statistical methods. The
app shows each answer as an interactive card (price ranges, what-if panels, plans, charts, real reviews) with one or
two sentences of narration.

The one design rule behind everything: **the language model never produces a number.** Every price, range, cost,
lift and payback figure comes from a tool, is shown with its uncertainty, and is checked against the tool output
before it reaches the host.

> Written for a data scientist or ML engineer who wants to understand, run, evaluate or extend the system.
> The pricing model itself was built in [`../airbnb-pricing`](../airbnb-pricing) (notebooks and README there).

**Contents**
1. [The business problem and the tasks](#1-the-business-problem-and-the-tasks)
2. [System architecture and the end-to-end agentic workflow](#2-system-architecture-and-the-end-to-end-agentic-workflow)
3. [Knowledge sources, data, tools and external systems](#3-knowledge-sources-data-tools-and-external-systems)
4. [Design choices: models, prompts, tools and agent behaviour](#4-design-choices-models-prompts-tools-and-agent-behaviour)
5. [Setup and usage](#5-setup-and-usage)
6. [Evaluation, with sample inputs and outputs](#6-evaluation-with-sample-inputs-and-outputs)
7. [Limitations and risks: diagnosis and recommendations](#7-limitations-and-risks-diagnosis-and-recommendations)
8. [Workflow augmentation, practical impact and the path to adoption](#8-workflow-augmentation-practical-impact-and-the-path-to-adoption)
9. [Repository map and reproducing from scratch](#9-repository-map-and-reproducing-from-scratch)

---

## 1. The business problem and the tasks

**Problem.** Most short-term-rental hosts price by gut feel or by copying a neighbour. They cannot easily answer the
questions that drive revenue: *Am I underpriced? Which changes are worth paying for? Is my target price realistic?
What do guests in my area care about?* Generic dynamic-pricing tools give a number without explaining it, and a
general chatbot will confidently invent numbers it has no basis for. In our data the gap is real: the demo's South
End condo is listed at $320 while similar listings are estimated at $538.

**Users.** Individual hosts and small property managers (the demo host has 5 listings).

**What Host Copilot does: seven well-defined tasks**, each backed by a tool and a UI card:

| # | Task | The host asks | Tool → card | Output |
|---|---|---|---|---|
| 1 | **Price check** | "What should I charge?" | `predict_price` → `price_card` | Recommended nightly price, 90% range, gap to the host's listed price, changes worth testing in their area |
| 2 | **Test changes** | "What if I add a dishwasher and set a 1-night minimum?" | `what_if` → `whatif_panel` | New price and range, each change's contribution, upfront cost, payback; live toggles |
| 3 | **Reach a target** | "Can I get $700 a night with $2,000?" | `goal_seek` → `plan_cards` | A plain-language verdict (reachable … outside the data), the evidence, and up to 3 cheapest plans |
| 4 | **Best upgrades** | "Which upgrades pay back fastest?" | `roi_rank` → `roi_bubble` | Changes ranked by payback months: cost, lift per night, yearly gain |
| 5 | **Cost lookup** | "How much is an EV charger?" | `get_amenity_cost` → `cost_card` | Assumed cost range and monthly running cost |
| 6 | **Compare listings** | "How do I compare with similar listings?" | `find_comps` → `comps_waterfall` | The 5 most similar real listings and a waterfall explaining the price gap |
| 7 | **What guests say** | "What do guests complain about near me?" | `search_reviews` → `review_gap` | The most relevant real reviews of comparable listings, praises and complaints |

Out of scope on purpose: legal, tax, insurance and regulatory advice (for example whether a listing may register),
and anything not about pricing this listing.

---

## 2. System architecture and the end-to-end agentic workflow

![Technical architecture](docs/diagrams/architecture.png)

Five layers, from offline training to the app:

| Layer | Where | What it does |
|---|---|---|
| 1. Data and training (offline) | `../airbnb-pricing/` | Inside Airbnb data → cleaning and 141 features → LightGBM model; effect analyses |
| 2. Model layer | `model/` | Exported model, loader (host listing → features), amenity and lever vocabulary, area-effect rule |
| 3. Tools | `app/tools/` | Seven deterministic Python functions; each returns `{"component": ..., "data": ...}` |
| 4. Agent | `app/agent.py`, `app/prompts.py`, `app/mock_llm.py` | Claude tool-use loop (or an offline keyword router), prompts, faithfulness check, turn log |
| 5. App | `app/frontend.py`, `app/components/` | Streamlit pages; a renderer maps each `component` name to widgets and Plotly charts |

### What happens in one turn

![Workflow and capabilities](docs/diagrams/workflow.png)

```
Host types: "Can I get $700 a night?"                    (listing = South End condo, from the sidebar)
   │
   ▼
Agent (app/agent.py)
   • sends: fixed system prompt + 7 strict tool schemas + history
            + a per-turn system message with the listing profile and goals
   • Claude replies with a tool call:  goal_seek(target_price=700, budget=2000)
   │
   ▼
Tool (app/tools/planning.py + feasibility.py)
   • the listing is injected from the sidebar, never taken from the model
   • scores every bundle of changes that work in this area with the LightGBM model
   • judges the target: chance from the model's error distribution + counts of real comparable listings
   → {"component": "plan_cards", "data": {status, verdict, options, evidence, ...}}
   │
   ▼
Claude writes 1–2 sentences from the result (up to 5 tool calls per question)
   │
   ▼
Faithfulness check (app/faithfulness.py): every $ figure in the reply must appear in a tool output
   │
   ▼
App renders the reply + the plan card + 3 suggested next steps; the turn is logged to logs/turns.jsonl
```

Widget interactions (sliders, toggles, amenity chips, "Apply to what-if", capability cards, next-step buttons,
the review search box) **call the tools directly** and never go through the language model. Only typed questions
use the agent. This keeps interactive exploration instant, free and deterministic.

### The host's journey in the app

1. **Sign in** as the demo host (no password).
2. **Your listings**: 5 cards, each showing the listed price against the model estimate.
3. **Open copilot** for one listing: the sidebar is prefilled with its details and goals.
4. **Ask or click**: 7 capability cards, or a question in your own words.
5. **Answer card** plus up to 3 next-step buttons built from the answer's data.
6. **Navigate**: ← My listings (each listing keeps its own chat), ↻ Restart chat, ⟲ Reset details. The open
   listing is kept in the URL, so a browser refresh returns to it.

| Your listings | Copilot for one listing |
|---|---|
| ![Listings](docs/host_listings.png) | ![Copilot](docs/host_copilot.png) |

---

## 3. Knowledge sources, data, tools and external systems

### Data and knowledge sources

| Source | What we use | Where | Notes |
|---|---|---|---|
| **Inside Airbnb, Boston** (CC BY 4.0) | Detailed listings, June and September 2026 (the only snapshots with prices), plus Dec 2025 and Mar 2026 for listing history | `../airbnb-pricing/data/` | 7,039 priced listings from 1,272 hosts after cleaning |
| **Neighbourhood boundaries** | GeoJSON of Boston's official neighbourhoods | `../airbnb-pricing/data/` | Used by the data pre-check |
| **Guest reviews** | The 5 most recent cleaned reviews of each training listing: 15,108 reviews of 3,411 listings | `data/reviews/` | Reviewer names and ids were never read; only listing id, date and text are stored |
| **Exported model artifacts** | Booster, 90% interval, error distribution, area effects, reference listings and their features | `model/artifacts/` | Produced by `model/export_model.py` |
| **Amenity and lever costs** | Placeholder cost ranges (not quotes) | `data/amenity_costs.csv` | Marked as assumptions everywhere they appear |
| **Demo portfolio** | 5 synthetic listings in the Inside Airbnb 90-column format | `data/synthetic_listings.csv`, `data/host_portfolio.json` | Not real and not used for training (§9) |

### Tools

| Tool | Method | Key outputs |
|---|---|---|
| `predict_price` | LightGBM on 141 features; 90% range from out-of-fold residual quantiles | price, low, high, gap to the listed price, area opportunities |
| `what_if` | Re-prices every combination of the requested changes; exact Shapley split | before/after with ranges, contribution per change, cost, payback |
| `goal_seek` | Scores every bundle of up to 10 candidate changes (≤ 1,024) within budget; feasibility verdict | verdict, chance, comparable listings at or above the target, up to 3 plans |
| `roi_rank` | Single-change lifts, costs, payback = cost ÷ (lift × booked nights ÷ 12 − monthly cost) | ranked changes |
| `get_amenity_cost` | Lookup in the cost table | cost range, monthly cost |
| `find_comps` | Nearest neighbours (same season, room type, stay market); TreeSHAP differences by feature family | 5 comparables, amenity differences, waterfall |
| `search_reviews` | RAG: `bge-small-en-v1.5` query embedding + FAISS search limited to comparable listings | top review snippets, praise / complaint shares |

### External systems

| System | Used for | Required? |
|---|---|---|
| **Anthropic API** (Claude, `claude-sonnet-5-5` by default) | Understanding questions, choosing tools, narration | Optional: without a key the app runs in offline mode |
| **MIT Parley proxy** (`ANTHROPIC_BASE_URL`) | Routing Claude requests through the university's gateway | Optional |
| **Hugging Face** | Downloading the `bge-small-en-v1.5` query model (about 70 MB) on first review search | For review search only |
| **Streamlit Community Cloud** | Hosting | Optional |

---

## 4. Design choices: models, prompts, tools and agent behaviour

![AI and ML techniques](docs/diagrams/techniques.png)

### Pricing model: LightGBM on 141 features

* **Why LightGBM.** We compared linear regression, Ridge, Lasso, a decision tree, random forest, gradient boosting,
  CatBoost, LightGBM, a tabular neural network (MLP) and an ensemble, all with cross-validation grouped by host.
  LightGBM was the most accurate, and the MLP was clearly worse ($110 vs $96 error in that comparison). An ensemble
  of LightGBM, CatBoost and the MLP came within $1 of LightGBM alone, so we kept the single model, which is simpler
  and easier to explain.
* **Why host-grouped validation.** Large hosts price many listings alike. A random split lets the model see a host's
  other listings and overstated R² by about 0.07. All reported errors come from listings whose host the model never
  saw.
* **Why text and photo embeddings are not in the price model.** We tested them honestly (§6): classic TF-IDF text
  lowered the error by $1.04, but pure-noise features lowered it by up to $1.07 in the same setup; sentence
  embeddings of descriptions and reviews (`bge-small-en-v1.5`) and photo embeddings (CLIP ViT-B/32) made it slightly
  worse. They would also need the host's text and photos at prediction time. The deployed model uses only what a
  host can describe in a form.
* **Exact reproduction.** `model/export_model.py` repeats the notebook's final fit and checks the exported model
  against the predictions the notebook stored: the difference is 0.

### Statistical choices in the tools

* **A range with every price.** The 90% range multiplies the estimate by the 5th and 95th percentiles of
  out-of-fold errors on unseen hosts (×0.60 to ×1.73). It is honest about how uncertain a single listing's price is.
* **Only substantial, stable, area-specific effects.** Across Boston, amenities move the model's price by at most
  about 3% and carry only 3.6% of the model's split gain. So a change is listed as an effect only if, in the
  listing's neighbourhood (or zone when data is thin), its median out-of-fold lift is at least 3% and $8, all 5
  cross-validation models agree on its direction, at least 80% of listings move that way, and at least 15 listings
  have and lack it. Everything else is shown as "no reliable effect here", with the reason.
* **What a host can actually change.** Amenities are tagged *purchase*, *policy* or *building*. Plans use only
  purchases and free policies, minimum-stay moves (at most one per plan) and licence registration. Superhost status
  is earned, not bought, and switching between monthly and nightly stays is a different market; both are shown in
  what-if with warnings but never planned.
* **Exact Shapley values** for what-if contributions: with k requested changes the model prices all 2^k
  combinations, so contributions add up exactly to the total change.
* **Verdicts instead of bare "unreachable".** A target gets *reachable, possible, a stretch, unlikely, very unlikely*
  or *outside what the data can estimate*, from the chance that listings like this one charge it (the out-of-fold
  error distribution) and the number of comparable real listings that do.

### Agent and prompts

* **Tool use, not RAG, for numbers.** Prices and plans are calculations on the host's listing, not facts in
  documents. Tools give exact, reproducible, testable numbers. **RAG is used where the answer lives in text**: guest
  reviews.
* **Model:** `claude-sonnet-5-5` by default (configurable with `CLAUDE_MODEL`), effort `low` for short chat replies,
  strict JSON schemas on all 7 tools, at most 5 tool calls per question.
* **System prompt** (`app/prompts.py`): use a tool for every figure, always give a range, say results are
  associations and not guarantees, ask one clarifying question when a target, budget or amenity is missing, name the
  nearest supported option for an unknown amenity, lead target questions with the verdict, summarise only retrieved
  review snippets, and refuse legal, tax and regulatory advice.
* **Context without breaking the cache.** The system prompt and tool list never change; the listing profile and goals
  are sent each turn as a short system message after the question, and the history only grows. A turn that fails
  (refusal, API error) is rolled back.
* **The listing never comes from the model.** The agent injects it from the sidebar and drops any `listing` argument
  the model sends; a test covers this.
* **Faithfulness check.** Every dollar figure in a reply is matched against the numbers in that turn's tool outputs;
  anything else is flagged in the UI and logged.
* **Offline mode.** Without an API key, a keyword-scoring router picks the tool and template sentences narrate the
  result. Unclear questions get "did you mean" options instead of a guess.

### Interface

* **Cards over text.** Each tool names a UI component; the host gets an interactive card, and the chat stays short.
* **Discoverability.** Every conversation opens with 7 capability cards, and every answer ends with up to 3
  suggested next steps built from its data.

---

## 5. Setup and usage

### Install (Python 3.10+)

Keep the whole repository: Host Copilot reads `../airbnb-pricing/src` and `../airbnb-pricing/data`.

```bash
cd host-copilot
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**macOS:** LightGBM needs OpenMP. Without it, importing LightGBM fails with `Library not loaded: @rpath/libomp.dylib`.

```bash
brew install libomp
```

### Run

```bash
MOCK_LLM=1 streamlit run app/frontend.py                          # offline mode: no API key needed
ANTHROPIC_API_KEY=... MOCK_LLM=0 streamlit run app/frontend.py   # Claude mode
```

Open http://localhost:8501, sign in as the demo host, choose a listing and click a capability card or type a
question. The first review search downloads the query model once (behind a proxy, set `HF_HUB_DISABLE_XET=1`).

### Settings

Settings come from environment variables or from Streamlit secrets (`.streamlit/secrets.toml`, git-ignored; a
template is in `.streamlit/secrets.toml.example`). Secrets are copied into the environment at start-up.

| Setting | Meaning |
|---|---|
| `ANTHROPIC_API_KEY` | API key. Never commit it. |
| `ANTHROPIC_BASE_URL` | Optional proxy, e.g. MIT Parley `https://parley.api.mit.edu` |
| `MOCK_LLM` | `1` = offline keyword routing; `0` = Claude (falls back to offline if there is no key) |
| `CLAUDE_MODEL` | Default `claude-sonnet-5-5` |
| `CLAUDE_EFFORT` | Default `low` |
| `CLAUDE_SERVER_FALLBACK` | `1` = server-side refusal fallback (an Anthropic beta); use `0` behind a proxy |

### Deploy on Streamlit Community Cloud

1. Push the whole repository to GitHub.
2. On share.streamlit.io: **Create app** → choose the repo and branch → **Main file path**
   `host-copilot/streamlit_app.py` (`requirements.txt` and `packages.txt`, which installs `libgomp1` for LightGBM,
   sit next to it).
3. **Advanced settings**: Python 3.11 or 3.12; paste the secrets template with your real key into **Secrets**.

### Tests

```bash
python -m unittest discover tests        # 71 tests, about 40 seconds
```

---

## 6. Evaluation, with sample inputs and outputs

### 6.1 Pricing model

All numbers are on listings whose host the model never saw (5-fold cross-validation grouped by host, 7,039 listings).

| Measure | Result |
|---|---|
| Average error per night (MAE) | **$84.74** |
| R² on log price | **0.80** |
| Listings priced within ±20% | 51% |
| 90% range | prediction × 0.60 to × 1.73 |
| Out-of-time test: train on June (+ September), test on 661 September listings from new hosts | MAE $98.84 with June only; **$87.28** with both; the 80% range covered 83% of them |
| Exported model vs notebook predictions (200 stored rows) | identical (max difference 0) |

**The path to this model.** Each step adds inputs to the one above it, under the same cross-validation:

| Step | Error per night | Change | Folds better |
|---|---|---|---|
| Listing basics + time and location zones | $112.60 | | |
| + detailed attributes (size, bathrooms, amenities, reviews) | $87.12 | −$25.47 | 5 of 5 |
| + landmarks and nearby supply | $86.81 | −$0.31 | 4 of 5 |
| + listing age and night of the week (**deployed**) | **$84.74** | −$2.08 | 5 of 5 |
| + classic text (TF-IDF) | $83.70 | −$1.04 | 5 of 5 |
| + text embeddings (bge-small) | $83.91 | +$0.21 | 2 of 5 |
| + photo embeddings (CLIP) | $84.37 | +$0.46 | 0 of 5 |

A noise test kept us honest: 11 of 15 pure-noise features passed our original "keep if it helps in 4 of 5 folds"
rule, with gains of up to $1.07. That is why the text and photo steps, and the small amenity effects, are treated
as not proven.

**Where the model is weaker** (out-of-fold, by segment): cheapest 20% of listings average error $27.9 but
over-priced by 19.6%; priciest 20% average error $216.8 and under-priced by 22.3%; hotel rooms $198.2; listings
with no reviews $117.6 vs $78.9 with reviews. Like most regressors, it pulls extreme listings toward the middle.

### 6.2 Tools, agent and app: 71 automated tests

| Test file | Tests | What it proves |
|---|---|---|
| `test_pricing.py` | 16 | Exported model and loader reproduce the notebook exactly (stored predictions and 40 raw-input listings); 80% band matches the notebook; TreeSHAP sums to the prediction; what-if contributions add up; add-then-remove is symmetric; unsupported amenities get suggestions |
| `test_planning.py` | 21 | Every goal-seek option is re-scored independently and checked against target and budget; plans never use building features, earned status or market switches; payback formula; verdicts get worse as targets rise; "outside the data" above the comparables and the $2,000 cap; comparable-listing counts match the raw data |
| `test_comps_reviews.py` | 6 | Comparables match room type, season and market; waterfall sums to the estimate in dollars and exactly in log space; review index has no personal columns; retrieval returns relevant, in-area, ranked reviews |
| `test_agent.py` | 12 | Claude loop against a scripted fake client: tool call then answer, 5-call limit, refusal rolled back, invented figure flagged, the model cannot replace the listing, history is append-only, turns are logged; offline routing of plain-language questions |
| `test_frontend.py` | 12 | Headless Streamlit runs: sign-in, listings, per-listing chats, restart and reset, refresh returns to the listing, what-if re-prices without a chat turn, plan slider and "Apply to what-if", review search box, clarification options |
| `test_synthetic.py` | 4 | Synthetic listings have the 90 training columns, read into identical features through the project pipeline, and do not coincide with training listings |

### 6.3 Sample inputs and outputs: successes

Real outputs from the app in offline mode, on the synthetic demo listings.

| Listing | Input | Output |
|---|---|---|
| South End condo (listed $320) | "What should I charge?" | "Listings like yours charge about $538 a night (90% range $320–$932)." The card adds: "$218 below the model estimate" and "worth testing in your area: Dishwasher (median +$16 in South End)". |
| South End condo | "If I want $700 per night, is it possible?" | "**A stretch**: listings like yours are estimated at $538, and about 1 in 5 similar listings charge $700 or more (14 of 68 two-bedroom entire homes in South End in the data do). The changes you can make close $11 of the $162 gap; the rest comes from things like size, finish and reviews." |
| Downtown 1BR (3-night minimum, unregistered) | "What if I set a 1-night minimum and register?" | "The estimate moves from $354 to $388 a night (range $231–$673)." Best payback in this area: registration, +$16 a night for an assumed $250, about 0.9 months. |
| Dorchester room | "What do guests complain about near me?" | Searched 1,002 reviews of 239 Dorchester private rooms; guests praise host communication and cleanliness, complain most about broken things; the "Noise" topic retrieves reviews about thin walls and loud neighbours. |
| Jamaica Plain house | "How do I compare with similar listings?" | "The 5 most similar listings are listed at a median of $338; yours is estimated at $432 (90% range $258–$749). The biggest difference is season and night (+$42)." The waterfall adds up exactly to $432. |

| What-if panel | Plan cards with a verdict | Review search |
|---|---|---|
| ![What-if](docs/whatif_panel.png) | ![Plan](docs/plan_cards.png) | ![Reviews](docs/review_gap.png) |

### 6.4 Sample inputs and outputs: failure modes and how the system handles them

| Input | What happens | Assessment |
|---|---|---|
| "What if I add a fire pit?" | "Fire pit isn't something the model can see (closest: BBQ grill, Backyard)." | **Handled**: the model has 30 amenity groups; unknown items are named, not guessed |
| "What if I add a hot tub?" (South End) | $538 → $545, "none of them has a reliable effect in South End" | **Handled honestly**: too few South End listings have hot tubs to judge |
| "What if I go nightly with a 2-night minimum?" (East Boston monthly) | $127 → $285, with the warning "that switches between monthly and nightly stays, a different market" | **Handled with a warning**: a large model effect that is not a like-for-like price change |
| "Can I charge $3,000 a night?" | "Outside what the data can estimate: $3,000 is above the $2,000 cap of the prices the model was trained on." | **Handled**: the model does not extrapolate silently |
| "Can you help with my taxes?" | "I can't help with legal, tax or insurance questions…" plus capability options | **Handled**: out of scope |
| "Tell me about Boston" | "I'm not sure which of these you mean", with clickable options | **Handled in offline mode**; no wrong answer |
| South End condo listed at $320, "What should I charge?" | The narration says "Your $320 is within that range" | **Weakness**: true (the range starts at $320) but misleading, since it is $218 below the estimate. The listing card already says "$218 below"; the narration should use the same rule |
| "Compare my price" (offline mode) | Routed to the price check, not to comparable listings | **Weakness of offline routing**: keyword rules miss some phrasings; Claude mode is designed for this |
| Downtown 1BR, target $400 with $2,000 | Unreachable; best plan reaches $375 | **Real limitation**: the changes a host can buy move prices little (§7) |
| A review that quotes "$500/night", repeated by Claude | Would be flagged as an unverified figure | **Known false positive** of the faithfulness check (§7) |

### 6.5 What has not been measured yet

* **Claude mode has not been run live.** The agent loop is tested against a scripted fake client that returns
  API-shaped responses, but no development environment had an API key. Tool-choice accuracy, faithfulness rate and
  the comparison with a no-tools baseline need the planned evaluation suite (`eval/`: 30 labelled host questions,
  including failure cases; tool-call accuracy, numeric faithfulness, goal-seek validity, component accuracy; and the
  same questions sent to a plain LLM to count unverifiable price figures).
* **Offline routing accuracy** is covered by tests on about a dozen phrasings, not by a held-out question set.
* **Business impact** (bookings, revenue, host satisfaction) has not been measured; §8 proposes how.

---

## 7. Limitations and risks: diagnosis and recommendations

| # | Limitation or risk | Diagnosis | Recommendation |
|---|---|---|---|
| 1 | **Effects are associations, not causes** | The model learned from what listings charge, not from experiments. Listings with an elevator or a second bathroom are also bigger and newer. | Every effect carries this caveat. Validate key levers with host A/B tests or price experiments before promising outcomes. |
| 2 | **Wide price ranges** | A single listing's price varies a lot for reasons the data does not show (finish, photos, host quality). The 90% range spans ×0.60 to ×1.73. | Show the range always (done). Add a model of the error size, so quiet listings get narrower ranges than unusual ones. |
| 3 | **Amenities barely move prices** | 3.6% of the model's split gain; most amenity effects are below 3% and not stable. Plans for many listings close only a small part of a gap. | Be honest about it (done: area rule, verdicts). The levers that matter are size, private bathroom, guest capacity, minimum stay and night-of-week pricing; add capacity and bathroom levers to what-if. |
| 4 | **Regression to the middle** | The cheapest listings are over-estimated (+19.6%) and the priciest under-estimated (−22.3%). | Flag listings in the outer price deciles; consider quantile models or segment-specific models. |
| 5 | **Listed prices, not booked prices** | Inside Airbnb shows asking prices. A higher price may lower occupancy; revenue is not modelled. Payback assumes 200 booked nights a year. | Add occupancy data (calendars, booking feeds) and optimise revenue, not price. |
| 6 | **Data coverage and drift** | One city, two priced snapshots (June and September 2026). Seasonality is a single June-versus-September contrast. | Retrain each quarter with new snapshots; monitor the error on new listings; extend to more cities for more data. |
| 7 | **Placeholder costs** | `amenity_costs.csv` holds rough assumptions, so payback figures are illustrative. | Replace with local contractor quotes or let hosts enter their own costs. |
| 8 | **Offline routing is shallow** | Keyword scoring cannot understand free wording (e.g. "compare my price" goes to the price check). | Use Claude mode; keep offline mode for demos and as a fallback; grow the routing tests from logged questions. |
| 9 | **Claude mode unverified live; proxy compatibility** | No live calls yet; MIT Parley may not pass the beta endpoint or the model name. | Run the evaluation suite with a key; if Parley rejects requests, switch to the standard Messages endpoint. |
| 10 | **Faithfulness check covers dollars only** | Percentages and month counts are not checked; dollar figures quoted from reviews are flagged although they are real. | Extend the check to % and months; treat numbers inside retrieved snippets as verified. |
| 11 | **Review search shows neighbours, not the host** | The demo listings are synthetic and have no reviews; results come from comparable listings. Aspect shares use keyword lists. | For real hosts, index their own reviews too; replace keyword aspects with a sentiment or aspect model. |
| 12 | **Privacy and public data** | Reviews are public (CC BY 4.0) but personal. | Reviewer names and ids are never stored; only 5 recent reviews per listing; review retention and opt-out rules before any production use. |
| 13 | **Regulatory questions** | Licence registration shows a price association, but eligibility depends on city rules. | The app refuses regulatory advice and adds a note; link to official city guidance in production. |
| 14 | **Demo-only sign-in** | No authentication; the portfolio is a fixed demo file. | Add real authentication and a listings source (Airbnb export or host input) before real users. |

---

## 8. Workflow augmentation, practical impact and the path to adoption

### How it changes the host's workflow

| Today | With Host Copilot |
|---|---|
| Copy a neighbour's price or use a black-box tool | A recommended price with a range and a comparison with the 5 most similar listings, explained feature by feature |
| Guess whether an upgrade is worth it | What-if and payback for that listing, in its area, with costs |
| Pick a target price by hope | A verdict (reachable … outside the data) backed by how many similar listings charge it |
| Read reviews of competitors one by one | Search reviews of comparable listings by topic: what guests praise and complain about |
| Ask a general chatbot and get invented numbers | Every figure comes from the model and is checked before it is shown |

The copilot **augments** the host's decision; it does not set prices automatically. Hosts stay in control, and every
answer shows its evidence and uncertainty.

### Practical impact (expected, not yet measured)

* **Spotting underpricing.** The South End demo listing is $218 below the model estimate; for real hosts this is the
  largest and cheapest gain, and it needs no investment.
* **Avoiding wasted spending.** The area rule stops hosts paying for upgrades that do not move prices in their area
  (for example a $9,000 hot tub in South End).
* **Pricing by night and season.** The analysis shows Friday nights about 7% above weekdays and June about 7% above
  September; hosts charging one flat price leave money on the table.

How to measure it: a pilot with a small group of hosts, comparing their listed price changes, occupancy and revenue
over a season with a matched group that does not use the copilot, plus usage logs (`logs/turns.jsonl`) and a short
satisfaction survey.

### Path to implementation

1. **Validate (weeks 1–4):** run the evaluation suite with Claude; review logged turns; fix routing and faithfulness gaps.
2. **Pilot (one season):** 20–50 hosts or one property manager, with real listings imported and their own reviews
   indexed; measure the metrics above.
3. **Harden:** authentication, real listing import, quarterly retraining with drift monitoring, cost table from local
   quotes, an occupancy model.
4. **Scale:** more cities (more data also helps the text and photo models), a mobile-friendly UI, and integration
   with the host's channel manager to apply prices with one click after review.

### Adoption and change management

* **Trust through transparency.** Ranges, verdicts, comparables, real review snippets and "association, not
  guarantee" notes are there so hosts can judge the evidence themselves.
* **Start with low-effort wins.** Price checks and comparables need no spending; upgrades come later.
* **Keep the host in the loop.** Recommendations, never automatic price changes, until the pilot shows the value.
* **Train and support.** The capability cards and next-step buttons teach what the copilot can do; a short onboarding
  for property managers.
* **Feedback loop.** Logged questions show what hosts ask and where routing fails; use them to improve prompts, tools
  and tests.

---

## 9. Repository map and reproducing from scratch

```
host-copilot/
  app/
    frontend.py            Streamlit pages: sign-in, your listings, copilot
    agent.py               Claude tool-use loop, offline mode, tool calls, turn log
    prompts.py             system prompt, per-turn context message, 7 strict tool schemas
    mock_llm.py            offline intent scoring and narration templates
    faithfulness.py        dollar-figure check against tool outputs
    suggestions.py         capability cards and next-step actions
    tools/                 pricing.py (predict_price, what_if), planning.py (goal_seek, roi_rank),
                           feasibility.py, costs.py, comps.py (find_comps), reviews.py (search_reviews)
    components/            one renderer per card (price, what-if, plans, ROI, cost, comps, reviews)
  model/
    export_model.py        re-fits the notebook's final model and exports the artifacts
    loader.py              host listing → raw row → project pipeline → 141 features → price
    vocab.py, effects.py   amenity and lever vocabulary; area-effect rule
    artifacts/             model, interval, error distribution, effects, reference listings
  analysis/                change_effects.py, more_levers.py (effect studies)
  scripts/                 make_synthetic_listings.py, build_review_index.py
  data/                    host_portfolio.json, synthetic_listings.csv, amenity_costs.csv, reviews/
  docs/                    screenshots and diagrams (diagrams/*.html are the editable sources)
  tests/                   71 tests
```

**From scratch** (after `pip install -r requirements.txt`):

```bash
python model/export_model.py                 # about 30 s: model, interval, reference tables
python analysis/change_effects.py            # about 1 min: area effects of amenities and levers
python scripts/make_synthetic_listings.py    # the 5 demo listings, with parity and no-overlap checks
python scripts/build_review_index.py --raw-dir ../airbnb-pricing/data/raw   # about 1 h on 4 CPUs
python -m unittest discover tests
```

`build_review_index.py` needs the raw Inside Airbnb review files (`../airbnb-pricing/scripts/download_data.py`; not
committed). All other inputs are in the repository, and the random seed is fixed (42), so the exported model is
identical on every run.

**Data credits:** Inside Airbnb (CC BY 4.0), Boston, December 2025 – September 2026.
