
from collections import Counter

import streamlit as st
import pandas as pd
import plotly.express as px


def apply_dashboard_theme():
    """Apply the dark cybersecurity theme to dashboard components."""

    st.markdown(
        """
        <style>
        /* Dashboard metric cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(
                145deg,
                #151d35 0%,
                #1b2542 100%
            );
            border: 1px solid #34446b;
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.18);
        }

        div[data-testid="stMetricLabel"] {
            color: #a5b4d4 !important;
            font-size: 0.9rem;
        }

        div[data-testid="stMetricValue"] {
            color: #e2e8ff !important;
            font-weight: 700;
        }

        /* Dashboard headings */
        h1, h2, h3 {
            color: #e2e8ff;
        }

        /* Captions */
        div[data-testid="stCaptionContainer"] {
            color: #9baaca;
        }

        /* Alerts */
        div[data-testid="stAlert"] {
            border-radius: 12px;
        }

        /* Chart containers */
        div[data-testid="stPlotlyChart"] {
            background: #151d35;
            border: 1px solid #34446b;
            border-radius: 14px;
            padding: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def calculate_risk_summary(findings):
    """
    Calculate summary statistics from leakage findings.

    Confirmed issues and review warnings are counted
    separately. No issues found does not guarantee
    that a dataset is free from leakage.
    """

    if not isinstance(findings, list):
        raise ValueError("Findings must be a list.")

    required_fields = {
        "issue",
        "severity",
        "confidence",
    }

    for finding in findings:
        if not isinstance(finding, dict):
            raise ValueError(
                "Each finding must be a dictionary."
            )

        if not required_fields.issubset(finding):
            raise ValueError(
                "A finding is missing required fields."
            )

        if finding["severity"] not in {
            "HIGH", "MEDIUM", "LOW"
        }:
            raise ValueError("Invalid finding severity.")

        if finding["confidence"] not in {
            "CONFIRMED", "REVIEW"
        }:
            raise ValueError("Invalid finding confidence.")

    severity_counts = Counter(
        finding["severity"]
        for finding in findings
    )

    confidence_counts = Counter(
        finding["confidence"]
        for finding in findings
    )

    category_counts = Counter(
        finding["issue"]
        for finding in findings
    )

    return {
        "total_findings": len(findings),
        "confirmed": confidence_counts["CONFIRMED"],
        "needs_review": confidence_counts["REVIEW"],
        "high_severity": severity_counts["HIGH"],
        "medium_severity": severity_counts["MEDIUM"],
        "low_severity": severity_counts["LOW"],
        "category_counts": dict(category_counts),
    }


def display_risk_dashboard(findings):
    """
    Render the risk summary in Streamlit.
    """

    summary = calculate_risk_summary(findings)

    apply_dashboard_theme()

    st.header("Leakage Risk Dashboard")

    st.caption(
        "Summary of findings from the selected "
        "leakage checks."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Findings",
        summary["total_findings"]
    )

    col2.metric(
        "Confirmed",
        summary["confirmed"]
    )

    col3.metric(
        "Needs Review",
        summary["needs_review"]
    )

    col4.metric(
        "High Severity",
        summary["high_severity"]
    )

    st.subheader("Severity Summary")

    c1, c2, c3 = st.columns(3)

    c1.metric("High", summary["high_severity"])
    c2.metric("Medium", summary["medium_severity"])
    c3.metric("Low", summary["low_severity"])

    if summary["total_findings"] == 0:
        st.success(
            "No issues detected by the selected checks."
        )

        st.info(
            "This does not guarantee that the "
            "dataset is leakage-free."
        )

    else:
        st.write(
            "**Detected issue categories:**"
        )

        for category, count in sorted(
            summary["category_counts"].items()
        ):
            st.write(f"- {category}: {count}")

        if summary["needs_review"] > 0:
            st.info(
                "Review findings require additional "
                "context before treating them as "
                "confirmed data leakage."
            )

    return summary


def display_risk_charts(findings):
    """
    Display leakage risk visualizations using Plotly.
    """

    summary = calculate_risk_summary(findings)

    st.subheader("Leakage Visualizations")

    if summary["total_findings"] == 0:
        st.info(
            "No findings available to visualize."
        )
        return

    col1, col2 = st.columns(2)

    # ----------------------------------
    # Chart 1: Severity Distribution
    # ----------------------------------

    severity_df = pd.DataFrame({
        "Severity": ["HIGH", "MEDIUM", "LOW"],
        "Count": [
            summary["high_severity"],
            summary["medium_severity"],
            summary["low_severity"]
        ]
    })

    severity_df = severity_df[
        severity_df["Count"] > 0
    ]

    fig_severity = px.pie(
        severity_df,
        names="Severity",
        values="Count",
        title="Severity Distribution",
        hole=0.4,
        color="Severity",
        color_discrete_map={
            "HIGH": "#EF4444",
            "MEDIUM": "#F59E0B",
            "LOW": "#22C55E"
        }
    )

    fig_severity.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151D35",
        plot_bgcolor="#151D35",
        font=dict(
            family="Arial",
            color="#DCE6FF",
            size=12
        ),
        title_font=dict(
            size=17,
            color="#E2E8FF"
        ),
        legend=dict(
            title_text="Severity",
            orientation="h",
            yanchor="bottom",
            y=-0.18,
            xanchor="center",
            x=0.5
        ),
        margin=dict(
            l=20,
            r=20,
            t=65,
            b=55
        )
    )

    fig_severity.update_traces(
        textposition="inside",
        textfont=dict(
            size=13,
            color="#FFFFFF"
        ),
        marker=dict(
            line=dict(
                color="#151D35",
                width=3
            )
        )
    )

    with col1:
        st.plotly_chart(
            fig_severity,
            use_container_width=True
        )

    # ----------------------------------
    # Chart 2: Finding Confidence
    # ----------------------------------

    confidence_df = pd.DataFrame({
        "Confidence": ["CONFIRMED", "REVIEW"],
        "Count": [
            summary["confirmed"],
            summary["needs_review"]
        ]
    })

    confidence_df = confidence_df[
        confidence_df["Count"] > 0
    ]

    fig_confidence = px.bar(
        confidence_df,
        x="Confidence",
        y="Count",
        color="Confidence",
        title="Finding Confidence",
        text="Count",
        color_discrete_map={
            "CONFIRMED": "#EF4444",
            "REVIEW": "#3B82F6"
        }
    )

    fig_confidence.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151D35",
        plot_bgcolor="#151D35",
        font=dict(
            family="Arial",
            color="#DCE6FF",
            size=12
        ),
        title_font=dict(
            size=17,
            color="#E2E8FF"
        ),
        showlegend=False,
        xaxis_title="Confidence",
        yaxis_title="Number of Findings",
        yaxis=dict(
            gridcolor="#34446B",
            zerolinecolor="#34446B"
        ),
        margin=dict(
            l=45,
            r=25,
            t=65,
            b=45
        )
    )

    fig_confidence.update_traces(
        marker_line_color="#A5B4FC",
        marker_line_width=1,
        textfont=dict(
            color="#FFFFFF",
            size=14
        )
    )

    with col2:
        st.plotly_chart(
            fig_confidence,
            use_container_width=True
        )

    # ----------------------------------
    # Chart 3: Leakage Categories
    # ----------------------------------

    category_df = pd.DataFrame(
        [
            {"Category": name, "Count": count}
            for name, count
            in summary["category_counts"].items()
        ]
    )

    category_df = category_df.sort_values(
        "Count",
        ascending=True
    )

    fig_categories = px.bar(
        category_df,
        x="Count",
        y="Category",
        orientation="h",
        title="Detected Leakage Categories",
        text="Count"
    )

    fig_categories.update_layout(
        template="plotly_dark",
        paper_bgcolor="#151D35",
        plot_bgcolor="#151D35",
        font=dict(
            family="Arial",
            color="#DCE6FF",
            size=12
        ),
        title_font=dict(
            size=17,
            color="#E2E8FF"
        ),
        xaxis_title="Number of Findings",
        yaxis_title="",
        xaxis=dict(
            gridcolor="#34446B",
            zerolinecolor="#34446B"
        ),
        yaxis=dict(
            automargin=True
        ),
        height=max(
            350,
            len(category_df) * 60 + 130
        ),
        margin=dict(
            l=30,
            r=35,
            t=65,
            b=45
        )
    )

    fig_categories.update_traces(
        marker_color="#8B5CF6",
        marker_line_color="#C4B5FD",
        marker_line_width=1,
        textfont=dict(
            color="#FFFFFF",
            size=13
        )
    )

    st.plotly_chart(
        fig_categories,
        use_container_width=True
    )

    st.caption(
        "Charts show the number of detected findings, "
        "not the probability or overall severity of "
        "data leakage in the dataset."
    )
