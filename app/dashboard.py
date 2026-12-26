import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.detector import ShelfDetector
from src.logger import (
    AUDITS_PATH,
    REVIEWS_PATH,
    init_storage,
    log_audit,
    update_gap_status,
)

st.set_page_config(page_title="StockLens", layout="wide")
init_storage()

st.title("StockLens — Retail Shelf Gap & Analytics Platform")

st.sidebar.header("Model Settings")
weight_options = ["best.pt", "yolov8n.pt"]
selected_weight = st.sidebar.selectbox("Detection Weights", weight_options, index=0)

mode_options = ["auto", "void", "coco"]
default_mode_idx = 1 if selected_weight == "best.pt" else 2
selected_mode = st.sidebar.selectbox(
    "Detection Mode", mode_options, index=default_mode_idx
)

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.30, 0.05)
gap_multiplier = st.sidebar.slider("Row-Gap Sensitivity (COCO mode)", 1.0, 3.0, 1.5, 0.1)
aisle_name = st.sidebar.text_input("Aisle / Section", value="Beverages")

tab_audit, tab_review, tab_analytics = st.tabs(
    ["Audit Shelf", "Review & Logs", "Analytics"]
)

with tab_audit:
    uploaded = st.file_uploader(
        "Upload a retail shelf photo", type=["jpg", "jpeg", "png"]
    )
    if uploaded is not None:
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if st.button("Run StockLens Audit", type="primary"):
            detector = ShelfDetector(
                weights=selected_weight,
                conf_threshold=conf_threshold,
                models_dir=str(ROOT_DIR / "models"),
                mode=selected_mode,
            )
            annotated, detections, gaps, summary = detector.detect_and_find_gaps(
                image_bgr, gap_multiplier=gap_multiplier
            )
            audit_row = log_audit(
                image_name=uploaded.name,
                annotated_bgr=annotated,
                gaps=gaps,
                summary=summary,
                aisle=aisle_name,
            )

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Detected Items / Voids", summary["item_count"])
            c2.metric("Flagged Gaps", summary["gap_count"])
            c3.metric("Estimated Gap %", f"{summary['estimated_gap_pct']:.1f}%")
            c4.metric("Weights Used", Path(detector.weights_loaded).name)

            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption=f"Audit ID: {audit_row['audit_id']} | Aisle: {aisle_name} | Mode: {selected_mode}",
                use_container_width=True,
            )
            st.success(f"Saved audit `{audit_row['audit_id']}` to `logs/shelf_audits.csv`.")

with tab_review:
    st.subheader("Audit History")
    if AUDITS_PATH.exists():
        audits_df = pd.read_csv(AUDITS_PATH)
        if audits_df.empty:
            st.info("No audits yet. Upload a shelf photo in the Audit Shelf tab.")
        else:
            st.dataframe(
                audits_df.sort_values("timestamp", ascending=False),
                use_container_width=True,
            )

            st.subheader("Human-in-the-Loop Gap Review")
            reviews_df = pd.read_csv(REVIEWS_PATH)
            if reviews_df.empty:
                st.info("No gaps logged to review yet.")
            else:
                latest_audit_id = st.selectbox(
                    "Select Audit to Review",
                    audits_df.sort_values("timestamp", ascending=False)["audit_id"].tolist(),
                )
                subset = reviews_df[reviews_df["audit_id"] == latest_audit_id]
                if subset.empty:
                    st.write("No flagged gaps for this audit.")
                else:
                    status_options = [
                        "Pending Review",
                        "Confirmed Out-of-Stock",
                        "Restocked",
                        "False Positive",
                    ]
                    for _, row in subset.iterrows():
                        cols = st.columns([2, 2, 3, 2])
                        cols[0].write(f"**{row['gap_id']}** (Row {row['row_index']})")
                        cols[1].write(f"Width: {row['width_px']} px")
                        current_idx = (
                            status_options.index(row["status"])
                            if row["status"] in status_options
                            else 0
                        )
                        new_status = cols[2].selectbox(
                            "Status",
                            status_options,
                            index=current_idx,
                            key=f"{row['audit_id']}_{row['gap_id']}",
                            label_visibility="collapsed",
                        )
                        if cols[3].button(
                            "Save", key=f"btn_{row['audit_id']}_{row['gap_id']}"
                        ):
                            update_gap_status(row["audit_id"], row["gap_id"], new_status)
                            st.success(f"Updated {row['gap_id']} -> {new_status}")
                            st.rerun()

with tab_analytics:
    st.subheader("Stock-Out & Review Analytics")
    if AUDITS_PATH.exists() and REVIEWS_PATH.exists():
        audits_df = pd.read_csv(AUDITS_PATH)
        reviews_df = pd.read_csv(REVIEWS_PATH)

        if audits_df.empty:
            st.info("Run at least one shelf audit to see analytics.")
        else:
            confirmed = len(reviews_df[reviews_df["status"] == "Confirmed Out-of-Stock"])
            false_pos = len(reviews_df[reviews_df["status"] == "False Positive"])
            reviewed_total = confirmed + false_pos
            precision_val = (
                f"{(confirmed / reviewed_total) * 100:.1f}%"
                if reviewed_total > 0
                else "N/A"
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Audits", len(audits_df))
            m2.metric("Total Gaps Flagged", int(audits_df["gap_count"].sum()))
            m3.metric("Avg Estimated Gap %", f"{audits_df['estimated_gap_pct'].mean():.1f}%")
            m4.metric("Reviewed Precision", precision_val)

            aisle_summary = (
                audits_df.groupby("aisle", as_index=False)
                .agg(
                    avg_gap_pct=("estimated_gap_pct", "mean"),
                    total_gaps=("gap_count", "sum"),
                    audits=("audit_id", "nunique"),
                )
            )
            aisle_summary["avg_gap_pct"] = aisle_summary["avg_gap_pct"].round(2)

            fig_aisle = px.bar(
                aisle_summary,
                x="aisle",
                y="avg_gap_pct",
                color="aisle",
                text="avg_gap_pct",
                hover_data=["total_gaps", "audits"],
                labels={
                    "aisle": "Aisle / Section",
                    "avg_gap_pct": "Avg Estimated Gap (%)",
                    "total_gaps": "Total Gaps",
                    "audits": "Audits",
                },
                title="Avg Estimated Gap % by Aisle",
            )
            fig_aisle.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_aisle.update_layout(showlegend=False, yaxis_range=[0, max(100, aisle_summary["avg_gap_pct"].max() * 1.2)])
            st.plotly_chart(fig_aisle, use_container_width=True)

            if not reviews_df.empty:
                status_counts = reviews_df["status"].value_counts().reset_index()
                status_counts.columns = ["status", "count"]
                fig_status = px.pie(
                    status_counts,
                    names="status",
                    values="count",
                    hole=0.4,
                    title="Gap Review Status Breakdown",
                )
                st.plotly_chart(fig_status, use_container_width=True)