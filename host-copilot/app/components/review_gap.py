"""review_gap: what guests in comparable listings praise and complain about, with the retrieved reviews."""
import plotly.graph_objects as go
import streamlit as st

from app.components.common import blocks, listing_caption, usd
from app.tools import search_reviews

TOPICS = {"Noise": "Was it noisy at night?", "Cleanliness": "Was the place clean?",
          "Check-in": "How was check-in and access?", "Location & transit": "Is the location convenient, near the T?",
          "Space & beds": "Was the space and the beds comfortable?", "Host": "How responsive was the host?",
          "Parking": "Was parking easy?"}


def rerun(bid, query):
    """Search again inside this card (direct tool call, no language model)."""
    b = blocks()[bid]
    query = (query or "").strip()
    if not query:
        return
    args = {**b["args"], "query": query}
    b.update(search_reviews(**args), args=args)


def on_topic(bid):
    topic = st.session_state.get(f"{bid}-topic")
    if topic:
        st.session_state[f"{bid}-q"] = TOPICS[topic]
        rerun(bid, TOPICS[topic])


def on_search(bid):
    rerun(bid, st.session_state.get(f"{bid}-q"))


def aspect_figure(d):
    """Share of reviews mentioning each aspect, higher- vs lower-priced comparable listings."""
    rows = sorted(d["aspects"], key=lambda a: a["share"])
    labels = [("⚠ " if a["kind"] == "complaint" else "") + a["label"] for a in rows]
    hover = [(a["example"] or "No review mentions this")[:160] for a in rows]
    fig = go.Figure()
    fig.add_bar(y=labels, x=[a["share_high"] for a in rows], orientation="h", name="Higher-priced listings",
                marker_color="#2f6db5", customdata=hover, hovertemplate="%{y}: %{x}% of reviews<br>%{customdata}<extra></extra>")
    fig.add_bar(y=labels, x=[a["share_low"] for a in rows], orientation="h", name="Lower-priced listings",
                marker_color="#a9c4ea", customdata=hover, hovertemplate="%{y}: %{x}% of reviews<br>%{customdata}<extra></extra>")
    fig.update_layout(barmode="group", height=470, margin=dict(l=10, r=10, t=10, b=40),
                      xaxis_title="% of reviews mentioning it", legend=dict(orientation="h", y=-0.12))
    return fig


def render(bid, block):
    d = block["data"]
    sc = d["scope"]
    with st.container(border=True):
        listing_caption(d)
        if f"{bid}-q" not in st.session_state:
            st.session_state[f"{bid}-q"] = d["query"]
        st.pills("Quick topics", list(TOPICS), key=f"{bid}-topic", on_change=on_topic, args=(bid,))
        c_q, c_b = st.columns([5, 1], vertical_alignment="bottom")
        c_q.text_input("Ask the reviews", key=f"{bid}-q", on_change=on_search, args=(bid,),
                       placeholder="e.g. Do guests mention street noise or parking?")
        c_b.button("Search", key=f"{bid}-go", on_click=on_search, args=(bid,), width="stretch")
        d = blocks()[bid]["data"]
        sc = d["scope"]
        st.markdown(f"**Searched:** {sc['n_reviews']:,} recent reviews of {sc['n_listings']} {sc['description']} "
                    f"(median price {usd(sc['median_price'])})  \n**Question:** {d['query']}")
        c1, c2 = st.columns(2)
        c1.markdown("**Guests praise most:** " + ", ".join(d["praises"]))
        c2.markdown("**Most common complaints:** " + ", ".join(d["complaints"]))
        st.markdown("**Most relevant reviews**")
        for s in d["snippets"]:
            st.markdown(f"> {s['text']}")
            st.caption(f"{s['neighbourhood']} · listed at {usd(s['listing_price'])} · {s['date']} · "
                       f"similarity {s['similarity']:.2f}")
        with st.expander("What guests mention: higher- vs lower-priced listings"):
            st.plotly_chart(aspect_figure(d), width="stretch", key=f"{bid}-chart", config={"displayModeBar": False})
            st.caption("Higher-priced = at or above the comparables' median price. Hover a bar for an example review.")
        st.caption(d["method"] + " " + d["caveat"])
