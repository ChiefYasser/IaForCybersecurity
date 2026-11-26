"""Starter dashboard: shows what the Suricata sensor recorded. Extended in task B4."""
import json
from collections import deque
from pathlib import Path

import pandas as pd
import streamlit as st

LOG = Path("/logs/eve.json")

st.set_page_config(page_title="AI Cyber Lab", layout="wide")
st.title("AI Cyber Lab: sensor events")
st.button("Refresh")

events = []
if LOG.exists():
    with LOG.open(encoding="utf-8", errors="replace") as f:
        for line in deque(f, maxlen=5000):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a line still being written

events = [e for e in events if e.get("event_type") != "stats"]
if not events:
    st.info("No events yet. Run the smoke test, then press Refresh.")
    st.stop()

df = pd.json_normalize(events)
alerts = df[df["event_type"] == "alert"]
left, right = st.columns(2)
left.metric("Events (from the last 5000 log lines)", len(df))
right.metric("Alerts", len(alerts))
st.bar_chart(df["event_type"].value_counts())
st.subheader("Latest alerts")
cols = [c for c in ["timestamp", "src_ip", "dest_ip", "dest_port", "alert.signature"] if c in alerts]
st.dataframe(alerts[cols].iloc[::-1], use_container_width=True, hide_index=True)
