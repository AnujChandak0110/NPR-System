from __future__ import annotations

import json
import mimetypes
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="NPR Parking Intelligence", page_icon="🚘", layout="wide")


def _build_multipart(file_name: str, file_bytes: bytes, zone: str) -> tuple[bytes, str]:
    boundary = f"----WebKitFormBoundary{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    crlf = "\r\n"

    chunks = [
        f"--{boundary}{crlf}".encode("utf-8"),
        f'Content-Disposition: form-data; name="zone"{crlf}{crlf}'.encode("utf-8"),
        f"{zone}{crlf}".encode("utf-8"),
        f"--{boundary}{crlf}".encode("utf-8"),
        f'Content-Disposition: form-data; name="file"; filename="{file_name}"{crlf}'.encode("utf-8"),
        f"Content-Type: {mime}{crlf}{crlf}".encode("utf-8"),
        file_bytes,
        crlf.encode("utf-8"),
        f"--{boundary}--{crlf}".encode("utf-8"),
    ]

    body = b"".join(chunks)
    return body, boundary


def call_health(api_base: str) -> tuple[bool, str]:
    url = f"{api_base.rstrip('/')}/health"
    try:
        with urllib.request.urlopen(url, timeout=8) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            status = payload.get("status", "unknown")
            model_loaded = payload.get("model_loaded", False)
            return True, f"status={status}, model_loaded={model_loaded}"
    except Exception as exc:
        return False, str(exc)


def call_predict(api_base: str, file_name: str, file_bytes: bytes, zone: str) -> dict:
    url = f"{api_base.rstrip('/')}/predict"
    body, boundary = _build_multipart(file_name=file_name, file_bytes=file_bytes, zone=zone)

    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
    )

    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


st.title("Number Plate Recognition Dashboard")
st.caption("CV + CNN + Transformer based parking analytics")

with st.sidebar:
    st.header("API Controls")
    api_base = st.text_input("API Base URL", value="http://127.0.0.1:8000")

    if st.button("Check /health", use_container_width=True):
        ok, msg = call_health(api_base)
        if ok:
            st.success(msg)
        else:
            st.error(msg)

st.subheader("Live Prediction")
left, right = st.columns([1.2, 1])

with left:
    uploaded = st.file_uploader("Upload vehicle image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        st.image(uploaded, caption="Selected image", use_container_width=True)

with right:
    zone = st.selectbox("Select parking zone", options=["A", "B", "C", "D", "E"], index=0)
    run_predict = st.button("Run /predict", use_container_width=True, type="primary")

if run_predict:
    if uploaded is None:
        st.warning("Please upload an image before running prediction.")
    else:
        try:
            file_bytes = uploaded.getvalue()
            result = call_predict(
                api_base=api_base,
                file_name=uploaded.name,
                file_bytes=file_bytes,
                zone=zone,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Plate", str(result.get("plate", "UNKNOWN")))
            m2.metric("Confidence", f"{float(result.get('confidence', 0.0)):.3f}")
            m3.metric("BBox", str(result.get("bbox", [0, 0, 0, 0])))
            st.success("Prediction successful. Event saved for analytics.")
        except urllib.error.HTTPError as exc:
            st.error(f"HTTP error: {exc.code} {exc.reason}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.divider()
st.subheader("Parking Analytics")

root = Path(__file__).resolve().parents[1]
analytics_file = root / "artifacts" / "analytics" / "events.csv"

if not analytics_file.exists():
    st.warning(
        "No analytics file found yet. Run at least one /predict request from this dashboard "
        "or API client to generate artifacts/analytics/events.csv"
    )
    st.stop()


df = pd.read_csv(analytics_file)
required_cols = {"plate", "zone", "timestamp"}
if not required_cols.issubset(df.columns):
    st.error(f"events.csv must have columns: {required_cols}")
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"])
df["hour"] = df["timestamp"].dt.hour

col1, col2 = st.columns(2)
with col1:
    zone_counts = df["zone"].value_counts().reset_index()
    zone_counts.columns = ["zone", "count"]
    fig_zone = px.bar(zone_counts, x="zone", y="count", title="Vehicles by Zone")
    st.plotly_chart(fig_zone, use_container_width=True)

with col2:
    fig_hour = px.histogram(df, x="hour", nbins=24, title="Hourly Traffic")
    st.plotly_chart(fig_hour, use_container_width=True)

st.subheader("Latest Detections")
st.dataframe(df.sort_values("timestamp", ascending=False).head(100), use_container_width=True)
