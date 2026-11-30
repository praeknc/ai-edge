"""comps_waterfall: the most similar real listings and a waterfall explaining the price gap."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.common import footnote, interval_text, listing_caption, usd


def waterfall_figure(d):
    w = d["waterfall"]
    labels = ["Comparables' average"] + [s["family"] for s in w["steps"]] + ["Your estimate"]
    values = [w["start"]] + [s["usd"] for s in w["steps"]] + [w["end"]]
    hover = ["Average model estimate of the comparables"] + \
            ["Biggest drivers: " + ", ".join(s["top_features"]) for s in w["steps"]] + ["Your model estimate"]
    fig = go.Figure(go.Waterfall(
        x=labels, y=values, measure=["absolute"] + ["relative"] * len(w["steps"]) + ["total"],
        text=[usd(values[0])] + [f"{'+' if v >= 0 else '-'}${abs(v):,}" for v in values[1:-1]] + [usd(values[-1])],
        textposition="outside", customdata=hover, hovertemplate="%{x}<br>%{customdata}<extra></extra>",
        increasing={"marker": {"color": "#2f6db5"}}, decreasing={"marker": {"color": "#c0504d"}},
        totals={"marker": {"color": "#7a869a"}}, connector={"line": {"color": "#c5cad4"}}))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=90), yaxis_title="$ per night", showlegend=False)
    fig.update_xaxes(tickangle=-30)
    return fig


def render(bid, block):
    d = block["data"]
    with st.container(border=True):
        listing_caption(d)
        c1, c2, c3 = st.columns(3)
        c1.metric("Your estimate", usd(d["you"]["price"]))
        c1.caption(interval_text(d["you"]))
        c2.metric(f"Comparables' listed prices (median of {d['k']})", usd(d["comps_median_price"]))
        c3.metric("Comparables' average estimate", usd(d["comps_average_estimate"]))
        st.plotly_chart(waterfall_figure(d), width="stretch", key=f"{bid}-chart", config={"displayModeBar": False})
        st.caption("How the model gets from the comparables' average to your estimate. 'Season and night' includes "
                   "the night you price (a Friday by default) versus the nights the comparables were quoted for.")
        table = pd.DataFrame(d["comps"]).rename(columns={
            "neighbourhood": "Neighbourhood", "distance_km": "Distance (km)", "bedrooms": "Bedrooms", "guests": "Guests",
            "baths": "Baths", "price": "Listed price ($)", "estimate": "Model estimate ($)"})
        st.dataframe(table, hide_index=True, width="stretch")
        if d["they_have"] or d["you_have"]:
            a, b = st.columns(2)
            a.markdown("**Most comparables have, you don't:** " + (", ".join(d["they_have"]) or "none"))
            b.markdown("**You have, most comparables don't:** " + (", ".join(d["you_have"]) or "none"))
        st.caption(d["method"])
        footnote(d)
