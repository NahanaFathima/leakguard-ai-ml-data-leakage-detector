
import numpy as np
import pandas as pd
import streamlit as st

from src.loader import load_csv, validate_dataset
from src.detectors.target_proxy import detect_target_copy
from src.detectors.overlap import (
    detect_train_test_overlap,
    detect_group_overlap,
)
from src.schemas import standardize_results

import json

from src.detectors.metadata import detect_metadata_leakage
from src.detectors.temporal import detect_temporal_leakage
from src.detectors.preprocessing import detect_preprocessing_leakage
from src.detectors.target_proxy import detect_target_proxies
from src.fix_engine import apply_column_fixes

from src.fix_engine import (
    create_group_aware_split,
    create_chronological_split,
    create_duplicate_safe_split,
)

from src.evaluator import (
    evaluate_classification,
    evaluate_regression,
    compare_leakage_impact,
)
from src.dashboard import (
    display_risk_dashboard,
    display_risk_charts,
)
from src.explainability import display_finding_explanation
from src.reporting import (
    generate_audit_report,
    export_report_json,
)
from src.reporting import export_report_markdown

st.set_page_config(
    page_title="ML Data Leakage Detector",
    page_icon="🔍",
    layout="wide",
)

# --------------------------------------------------
# Global UI styling (presentation only)
# --------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --lg-bg: #0b1020;
        --lg-panel: #151d35;
        --lg-panel-soft: #1b2542;
        --lg-border: #34446b;
        --lg-text: #e2e8ff;
        --lg-muted: #9baaca;
        --lg-violet: #8b5cf6;
        --lg-cyan: #22d3ee;
    }

    .stApp {
        background:
            radial-gradient(circle at 85% 0%, rgba(91, 65, 170, 0.14), transparent 32%),
            #0b1020;
        color: var(--lg-text);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, 0.88);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #151b30 0%, #101729 100%);
        border-right: 1px solid var(--lg-border);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
        color: var(--lg-text);
    }

    .lg-hero {
        position: relative;
        overflow: hidden;
        padding: 28px 30px;
        margin: 4px 0 26px 0;
        border: 1px solid #35446d;
        border-radius: 18px;
        background: linear-gradient(115deg, #17213d 0%, #171b38 58%, #202047 100%);
        box-shadow: 0 12px 34px rgba(0, 0, 0, 0.22);
    }

    .lg-hero:after {
        content: "";
        position: absolute;
        width: 220px;
        height: 220px;
        right: -70px;
        top: -120px;
        border-radius: 50%;
        background: rgba(34, 211, 238, 0.12);
        filter: blur(8px);
    }

    .lg-eyebrow {
        color: #67e8f9;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 9px;
    }

    .lg-title {
        color: #f1f5ff;
        font-size: clamp(1.8rem, 3vw, 2.55rem);
        line-height: 1.15;
        font-weight: 800;
        margin: 0 0 10px 0;
    }

    .lg-subtitle {
        color: #b5c2df;
        font-size: 1rem;
        margin: 0;
        max-width: 760px;
    }

    h1, h2, h3 {
        color: var(--lg-text) !important;
        letter-spacing: -0.02em;
    }

    h2 {
        padding-bottom: 8px;
        border-bottom: 1px solid rgba(91, 111, 157, 0.25);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #151d35 0%, #1b2542 100%);
        border: 1px solid var(--lg-border);
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 5px 18px rgba(0, 0, 0, 0.16);
    }

    [data-testid="stMetricLabel"] {
        color: #a5b4d4 !important;
    }

    [data-testid="stMetricValue"] {
        color: #e2e8ff !important;
        font-weight: 750;
    }

    .stButton > button, .stDownloadButton > button {
        border: 1px solid #6254a6;
        border-radius: 10px;
        color: #f3f4ff;
        background: linear-gradient(100deg, #6246b5, #365c9f);
        font-weight: 650;
        transition: all 0.18s ease;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #67e8f9;
        color: #ffffff;
        box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.12);
        transform: translateY(-1px);
    }

    [data-testid="stTextInput"] input,
    [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"],
    [data-testid="stMultiSelect"] div[data-baseweb="select"] {
        border-radius: 9px;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--lg-border);
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stExpander"] {
        border: 1px solid var(--lg-border);
        border-radius: 12px;
        background: rgba(21, 29, 53, 0.55);
    }

    [data-testid="stAlert"] {
        border-radius: 11px;
    }

    [data-testid="stPlotlyChart"] {
        border: 1px solid var(--lg-border);
        border-radius: 14px;
        overflow: hidden;
    }

    [data-testid="stCaptionContainer"] {
        color: var(--lg-muted);
    }

    hr {
        border-color: rgba(91, 111, 157, 0.28);
    }

/* ==========================================
   LEAKGUARD AI - ENHANCED CONTROL STYLING
   ========================================== */

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111a32 0%,
        #151d35 55%,
        #101729 100%
    ) !important;
    border-right: 1px solid #394b78;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #a5b4fc !important;
    font-weight: 750;
}

[data-testid="stSidebar"] hr {
    border-color: #34446b;
}

/* Sidebar radio controls */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #dce6ff !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 0.65rem;
}

/* Detection option cards */
div[data-testid="stCheckbox"] {
    background: linear-gradient(
        110deg,
        rgba(27, 37, 66, 0.95),
        rgba(21, 29, 53, 0.85)
    );
    border: 1px solid #34446b;
    border-radius: 11px;
    padding: 10px 14px;
    margin-bottom: 9px;
    transition: border-color 0.2s ease,
                background 0.2s ease;
}

div[data-testid="stCheckbox"]:hover {
    border-color: #22d3ee;
    background: #202b4b;
}

div[data-testid="stCheckbox"] label {
    color: #e2e8ff !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(21, 29, 53, 0.75);
    border: 1px solid #34446b;
    border-radius: 13px;
    padding: 12px;
}

[data-testid="stFileUploaderDropzone"] {
    background: #18233f !important;
    border: 1px dashed #6474aa !important;
    border-radius: 10px !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #22d3ee !important;
}

/* Primary scan button */
.stButton > button {
    min-height: 45px;
    padding: 0.65rem 1.4rem;
    background: linear-gradient(
        105deg,
        #7047d8,
        #405fc0
    );
    border: 1px solid #8b72e8;
    border-radius: 11px;
    color: #ffffff !important;
    font-weight: 700;
    box-shadow: 0 5px 18px rgba(91, 65, 190, 0.22);
}

.stButton > button:hover {
    background: linear-gradient(
        105deg,
        #8059ed,
        #3478d5
    );
    border-color: #67e8f9;
    box-shadow: 0 0 18px rgba(34, 211, 238, 0.2);
    transform: translateY(-2px);
}

/* Section spacing */
[data-testid="stVerticalBlock"] > div {
    scroll-margin-top: 20px;
}

/* Main section headings */
.stApp h2 {
    color: #c4b5fd !important;
}

/* Input labels */
.stApp label {
    color: #dce6ff;
}

/* Expander interaction */
[data-testid="stExpander"] {
    background: #151d35;
    border: 1px solid #394b78;
    border-radius: 12px;
}

[data-testid="stExpander"]:hover {
    border-color: #6474aa;
}

    /* Sidebar brand panel */
    [data-testid="stSidebar"] .lg-sidebar-brand {
        padding: 18px 16px;
        margin: 0 0 22px 0;
        border: 1px solid rgba(103, 232, 249, 0.28);
        border-radius: 15px;
        background: linear-gradient(135deg, #202d50, #171d3b 70%, #24204a);
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.20);
    }

    [data-testid="stSidebar"] .lg-brand-name {
        color: #f1f5ff;
        font-size: 1.12rem;
        font-weight: 800;
        letter-spacing: 0.02em;
    }

    [data-testid="stSidebar"] .lg-brand-tagline {
        color: #9fb0d4;
        font-size: 0.72rem;
        margin-top: 5px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] {
        padding: 13px 12px;
        border: 1px solid #34446b;
        border-radius: 12px;
        background: rgba(27, 37, 66, 0.72);
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #e2e8ff !important;
        font-weight: 550;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
        gap: 0.75rem;
    }

    /* Full-width detection option cards */
    [data-testid="stMain"] [data-testid="stCheckbox"] {
        width: 100%;
        box-sizing: border-box;
        min-height: 52px;
        display: flex;
        align-items: center;
        padding: 12px 16px;
        margin: 0 0 10px 0;
        border: 1px solid #35466f;
        border-radius: 12px;
        background: linear-gradient(110deg, #1b2746, #151e37);
        transition: border-color 160ms ease, background 160ms ease, transform 160ms ease;
    }

    [data-testid="stMain"] [data-testid="stCheckbox"] > label {
        width: 100%;
        margin: 0;
        align-items: center;
    }

    [data-testid="stMain"] [data-testid="stCheckbox"]:hover {
        border-color: #22d3ee;
        background: linear-gradient(110deg, #22345a, #1a2948);
        transform: translateX(2px);
    }

    [data-testid="stMain"] [data-testid="stCheckbox"] p {
        color: #e5edff !important;
        font-weight: 600;
    }

/* =================================
   LEAGUARD - SIDEBAR REDESIGN
   ================================= */

[data-testid="stSidebar"] {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(111, 78, 190, 0.20),
            transparent 35%
        ),
        linear-gradient(180deg, #11182e, #0c1224) !important;
    border-right: 1px solid #35446f;
}

.sidebar-brand {
    background: linear-gradient(135deg, #202b50, #302354);
    border: 1px solid #56649b;
    border-radius: 17px;
    padding: 23px 15px;
    margin: 10px 0 35px;
    text-align: center;
    box-shadow: 0 8px 25px rgba(0,0,0,.25);
}

.brand-icon {
    font-size: 35px;
    margin-bottom: 8px;
}

.brand-name {
    color: #ffffff;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 1.5px;
}

.brand-subtitle {
    color: #9baedb;
    font-size: 9px;
    letter-spacing: 2px;
    margin-top: 8px;
}

.sidebar-section-title {
    color: #67e8f9;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin: 12px 0 15px;
}

[data-testid="stSidebar"] label {
    color: #dce6ff !important;
    font-weight: 600;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div {
    background: #202b49;
    border: 1px solid #52638e;
    border-radius: 10px;
}

/* =================================
   DETECTION OPTION GRID
   ================================= */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(
        135deg,
        #1b2747,
        #151f39
    );
    border: 1px solid #3c4f7b !important;
    border-radius: 13px !important;
    padding: 8px 13px !important;
    margin-bottom: 9px;
    transition: all .2s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #22d3ee !important;
    box-shadow: 0 0 15px rgba(34,211,238,.12);
    transform: translateY(-2px);
}

[data-testid="stCheckbox"] {
    width: 100% !important;
}

[data-testid="stCheckbox"] > label {
    width: 100% !important;
    min-height: 35px;
    display: flex !important;
    align-items: center;
    color: #e5edff !important;
    font-weight: 600;
}

[data-testid="stCheckbox"] p {
    color: #e5edff !important;
    font-size: 14px;
}


    </style>
    """,
    unsafe_allow_html=True,
)

# Render the hero separately from the CSS. Keeping HTML flush-left prevents
# Markdown from interpreting the indented markup as a code block.
st.markdown(
    """
<div class="lg-hero">
    <div class="lg-eyebrow">ML Security · Data Quality · Model Reliability</div>
    <div class="lg-title">🔍 ML Data Leakage Detector</div>
    <p class="lg-subtitle">Audit machine learning datasets for potential data leakage and unreliable evaluation.</p>
</div>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Demo dataset
# --------------------------------------------------

def make_demo_dataset():
    rng = np.random.default_rng(42)
    rows = 100

    study_hours = rng.integers(1, 10, rows)
    attendance = rng.integers(50, 101, rows)

    score = (
        study_hours * 5
        + attendance * 0.4
        + rng.normal(0, 8, rows)
    )

    passed = (score >= 55).astype(int)

    return pd.DataFrame({
        "study_hours": study_hours,
        "attendance": attendance,
        "passed": passed,
    })


# --------------------------------------------------
# Dataset setup
# --------------------------------------------------

st.sidebar.markdown(
    """
    <div class="lg-sidebar-brand">
        <div class="lg-brand-name">🛡️ LeakGuard AI</div>
        <div class="lg-brand-tagline">ML Security · Dataset Audit</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="brand-icon">🛡️</div>
    <div class="brand-name">LEAKGUARD AI</div>
    <div class="brand-subtitle">INTELLIGENT DATA AUDITING</div>
</div>
<div class="sidebar-section-title">DATASET CONFIGURATION</div>
""", unsafe_allow_html=True)

source = st.sidebar.selectbox(
    "SELECT DATA SOURCE",
    ["Demo Dataset", "Upload CSV"],
    key="dataset_source"
)

df = None

if source == "Demo Dataset":
    df = make_demo_dataset()
    st.success("Demo dataset loaded successfully.")

else:
    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv"],
        key="main_csv"
    )

    if uploaded_file is not None:
        try:
            df = load_csv(uploaded_file)
        except ValueError as error:
            st.error(str(error))
            st.stop()


# --------------------------------------------------
# Dataset preview and configuration
# --------------------------------------------------

if df is not None:

    try:
        validate_dataset(df)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric(
        "Missing Values",
        int(df.isna().sum().sum())
    )

    st.subheader("Target Configuration")

    target = st.selectbox(
        "Select target column",
        df.columns.tolist(),
        index=len(df.columns) - 1
    )

    task_type = st.radio(
        "Machine Learning Task",
        ["Classification", "Regression"],
        horizontal=True
    )

    st.write("**Selected Target:**", target)
    st.write("**Task Type:**", task_type)

    if st.button("Validate Dataset"):
        try:
            validate_dataset(df, target=target)
            st.success("Dataset validation passed!")
        except ValueError as error:
            st.error(str(error))

    # ----------------------------------------------
    # Leakage detection
    # ----------------------------------------------

    
    # ----------------------------------------------
    # Advanced Leakage Detection
    # ----------------------------------------------

    st.divider()
    st.header("Leakage Detection")

    st.write(
        "Choose the checks you want to perform "
        "on your dataset."
    )

    
    st.subheader("Detection Options")

    st.caption(
        "Select the security checks to perform on your dataset."
    )

    detection_left, detection_right = st.columns(2, gap="medium")

    with detection_left:
        with st.container(border=True):
            check_target = st.checkbox(
                "Direct Target Copy",
                value=True
            )

        with st.container(border=True):
            check_metadata = st.checkbox(
                "Metadata Leakage",
                value=True
            )

        with st.container(border=True):
            check_group = st.checkbox(
                "Group Overlap",
                value=False
            )

        with st.container(border=True):
            check_preprocessing = st.checkbox(
                "Preprocessing Leakage",
                value=False
            )

    with detection_right:
        with st.container(border=True):
            check_proxy = st.checkbox(
                "Strong Target Association",
                value=True
            )

        with st.container(border=True):
            check_overlap = st.checkbox(
                "Train/Test Overlap",
                value=True
            )

        with st.container(border=True):
            check_temporal = st.checkbox(
                "Temporal Leakage",
                value=False
            )

    # ----------------------------------------------
    # Optional train/test files
    # ----------------------------------------------

    st.subheader("Optional Train/Test Analysis")

    train_file = st.file_uploader(
        "Upload Training CSV",
        type=["csv"],
        key="train_csv"
    )

    test_file = st.file_uploader(
        "Upload Testing CSV",
        type=["csv"],
        key="test_csv"
    )

    train_df = None
    test_df = None
    split_error = None

    if train_file is not None and test_file is not None:
        try:
            train_df = load_csv(train_file)
            test_df = load_csv(test_file)
            st.success("Train and test datasets loaded.")

        except ValueError as error:
            split_error = str(error)
            st.error(split_error)

    elif train_file is not None or test_file is not None:
        st.info("Upload both files for split-based checks.")

    group_column = None
    timestamp_column = None

    if train_df is not None and test_df is not None:

        common_columns = sorted(
            set(train_df.columns) & set(test_df.columns)
        )

        if check_group:
            group_column = st.selectbox(
                "Select Group ID Column",
                ["None"] + common_columns,
                key="group_id_select"
            )

        if check_temporal:
            timestamp_column = st.selectbox(
                "Select Timestamp Column",
                ["None"] + common_columns,
                key="timestamp_select"
            )

    # ----------------------------------------------
    # Optional preprocessing workflow
    # ----------------------------------------------

    recipe_file = None

    if check_preprocessing:

        st.subheader("Preprocessing Workflow")

        recipe_file = st.file_uploader(
            "Upload Preprocessing JSON",
            type=["json"],
            key="preprocess_json"
        )

        st.caption(
            "Upload a JSON recipe describing the order "
            "of split, fit, and transform operations."
        )

    # ----------------------------------------------
    # Run detection
    # ----------------------------------------------

    current_signature = (
        source,
        target,
        task_type,
        df.to_csv(index=False),
        (
            train_file.getvalue()
            if train_file is not None else None
        ),
        (
            test_file.getvalue()
            if test_file is not None else None
        ),
        (
            recipe_file.getvalue()
            if recipe_file is not None else None
        ),
        group_column,
        timestamp_column,
        check_target,
        check_proxy,
        check_metadata,
        check_overlap,
        check_group,
        check_temporal,
        check_preprocessing,
    )

    if st.button("Scan for Leakage", type="primary"):

        try:
            validate_dataset(df, target=target)

            if split_error is not None:
                raise ValueError(split_error)

            findings = []

            if check_target:
                results = detect_target_copy(df, target)
                findings.extend(
                    standardize_results(results)
                )

            if check_proxy:
                results = detect_target_proxies(df, target)
                findings.extend(
                    standardize_results(results)
                )

            if check_metadata:
                results = detect_metadata_leakage(df, target)
                findings.extend(
                    standardize_results(results)
                )

            if train_df is not None and test_df is not None:

                if check_overlap:
                    result = detect_train_test_overlap(
                        train_df, test_df, target=target
                    )
                    findings.extend(
                        standardize_results(result)
                    )

                if check_group and group_column not in (
                    None, "None"
                ):
                    result = detect_group_overlap(
                        train_df, test_df, group_column
                    )
                    findings.extend(
                        standardize_results(result)
                    )

                if check_temporal and timestamp_column not in (
                    None, "None"
                ):
                    result = detect_temporal_leakage(
                        train_df, test_df, timestamp_column
                    )
                    findings.extend(
                        standardize_results(result)
                    )

            if check_preprocessing and recipe_file is not None:

                if recipe_file.size > 1024 * 1024:
                    raise ValueError(
                        "JSON file must be smaller than 1 MB."
                    )

                try:
                    recipe = json.loads(
                        recipe_file.getvalue().decode("utf-8")
                    )
                except (json.JSONDecodeError, UnicodeError):
                    raise ValueError(
                        "Invalid preprocessing JSON file."
                    )

                results = detect_preprocessing_leakage(
                    recipe
                )

                findings.extend(
                    standardize_results(results)
                )

            st.session_state["scan_results"] = findings
            st.session_state["scan_signature"] = (
                current_signature
            )

        except ValueError as error:
            st.session_state.pop("scan_results", None)
            st.session_state.pop("scan_signature", None)
            st.error(str(error))

    # ----------------------------------------------
    # Display findings
    # ----------------------------------------------

    if (
        "scan_results" in st.session_state
        and st.session_state.get("scan_signature")
        == current_signature
    ):

        findings = st.session_state["scan_results"]
        display_risk_dashboard(findings)
        display_risk_charts(findings)

        st.subheader("Scan Results")

        if not findings:
            st.success(
                "No issues detected by the selected checks."
            )
            st.info(
                "This does not guarantee that the dataset "
                "is free from leakage."
            )

        else:
            st.warning(
                f"{len(findings)} potential leakage "
                "issue(s) identified."
            )

            for i, finding in enumerate(findings, 1):

                with st.expander(
                    f"{i}. {finding['issue']} "
                    f"— {finding['severity']}",
                    expanded=True
                ):

                    st.write(
                        "**Column:**",
                        finding["column"] or "N/A"
                    )

                    st.write(
                        "**Severity:**",
                        finding["severity"]
                    )

                    st.write(
                        "**Confidence:**",
                        finding["confidence"]
                    )

                    st.write(
                        "**Explanation:**",
                        finding["explanation"]
                    )

                    st.write(
                        "**Suggested Fix:**",
                        finding["suggested_fix"]
                    )

                    if finding["evidence"]:
                        st.write("**Evidence:**")
                        st.json(finding["evidence"])
                    st.divider()
                    display_finding_explanation(finding)


    # ----------------------------------------------
    # Phase 4.2: Review and Apply Fixes
    # ----------------------------------------------

    if (
        "scan_results" in st.session_state
        and st.session_state.get("scan_signature")
        == current_signature
    ):

        findings = st.session_state["scan_results"]

        # Only offer direct target-copy fixes.
        fixable_columns = sorted(set(
            finding["column"]
            for finding in findings
            if finding["issue"] == "Direct Target Copy"
            and finding["confidence"] == "CONFIRMED"
            and finding["column"] is not None
            and finding["column"] != target
            and finding["column"] in df.columns
        ))

        st.divider()
        st.header("Review and Apply Fixes")

        if not fixable_columns:
            st.info(
                "No confirmed direct target-copy columns "
                "are available for automatic removal."
            )

        else:
            st.write(
                "Select the detected columns you want "
                "to remove from the model features."
            )

            selected_columns = st.multiselect(
                "Columns to remove",
                options=fixable_columns,
                key="approved_fix_columns"
            )

            if selected_columns:

                st.subheader("Fix Preview")

                st.write("**Original columns:**")
                st.write(df.columns.tolist())

                remaining_columns = [
                    col for col in df.columns
                    if col not in selected_columns
                ]

                st.write("**Columns after correction:**")
                st.write(remaining_columns)

                st.write("**Columns to be removed:**")
                st.write(selected_columns)

                confirm_fix = st.checkbox(
                    "I have reviewed these changes "
                    "and approve removing the selected "
                    "columns from the corrected copy."
                )

                if st.button(
                    "Apply Approved Fixes",
                    disabled=not confirm_fix,
                    type="primary"
                ):

                    try:
                        corrected_df, fix_manifest = (
                            apply_column_fixes(
                                df,
                                target,
                                selected_columns
                            )
                        )

                        st.session_state["fixed_dataset"] = (
                            corrected_df
                        )
                        st.session_state["fix_manifest"] = (
                            fix_manifest
                        )
                        st.session_state["fix_signature"] = (
                            current_signature,
                            tuple(sorted(selected_columns))
                        )

                    except ValueError as error:
                        st.error(str(error))

                fix_signature = (
                    current_signature,
                    tuple(sorted(selected_columns))
                )

                if (
                    "fixed_dataset" in st.session_state
                    and st.session_state.get("fix_signature")
                    == fix_signature
                ):

                    corrected_df = st.session_state[
                        "fixed_dataset"
                    ]

                    fix_manifest = st.session_state[
                        "fix_manifest"
                    ]

                    st.success(
                        "Approved fixes applied to a "
                        "separate dataset copy!"
                    )

                    st.subheader("Corrected Dataset Preview")

                    st.dataframe(
                        corrected_df.head(10),
                        use_container_width=True
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Original Columns",
                        len(df.columns)
                    )

                    col2.metric(
                        "Corrected Columns",
                        len(corrected_df.columns)
                    )

                    st.subheader("Fix Manifest")

                    st.json(fix_manifest)

                    st.download_button(
                        "Download Corrected CSV",
                        data=corrected_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="corrected_dataset.csv",
                        mime="text/csv"
                    )

                    st.download_button(
                        "Download Fix Manifest",
                        data=json.dumps(
                            fix_manifest,
                            indent=2
                        ),
                        file_name="fix_manifest.json",
                        mime="application/json"
                    )
                    
    # ----------------------------------------------
    # Phase 4.3.4: Safe Train/Test Split Corrections
    # ----------------------------------------------

    st.divider()
    st.header("Safe Train/Test Split Corrections")

    st.write(
        "Create new training and testing partitions "
        "without modifying the original dataset."
    )

    split_method = st.selectbox(
        "Choose splitting method",
        [
            "Duplicate-Safe Split",
            "Group-Aware Split",
            "Chronological Split",
        ],
        key="safe_split_method"
    )

    split_size = st.slider(
        "Requested test size (%)",
        min_value=10,
        max_value=40,
        value=25,
        step=5,
        key="safe_split_size"
    )

    test_fraction = split_size / 100

    split_group = None
    split_timestamp = None
    split_gap = 0

    if split_method == "Group-Aware Split":
        split_group = st.selectbox(
            "Select Group ID Column",
            [
                col for col in df.columns
                if col != target
            ],
            key="safe_split_group"
        )

        st.info(
            "Records belonging to the same group will "
            "remain in one partition."
        )

    elif split_method == "Chronological Split":
        split_timestamp = st.selectbox(
            "Select Timestamp Column",
            [
                col for col in df.columns
                if col != target
            ],
            key="safe_split_timestamp"
        )

        split_gap = st.number_input(
            "Gap (distinct timestamp periods)",
            min_value=0,
            max_value=100,
            value=0,
            step=1,
            key="safe_split_gap"
        )

        st.info(
            "Earlier dates will be assigned to training "
            "and later dates to testing."
        )

    else:
        st.info(
            "Identical feature records will remain "
            "in the same partition."
        )

    st.warning(
        "Splitting does not remove target-copy or "
        "post-outcome features. Review leakage findings "
        "before using these partitions for ML training."
    )
    

    # Identify the exact configuration being previewed.
    split_signature = (
        df.to_csv(index=False),
        target,
        split_method,
        test_fraction,
        split_group,
        split_timestamp,
        int(split_gap),
    )

    # ----------------------------------------------
    # Generate a proposed split for review
    # ----------------------------------------------

    if st.button("Preview Proposed Split"):

        try:
            validate_dataset(df, target=target)

            if split_method == "Group-Aware Split":
                new_train, new_test, manifest = (
                    create_group_aware_split(
                        df,
                        target=target,
                        group_column=split_group,
                        test_size=test_fraction,
                        random_state=42
                    )
                )

            elif split_method == "Chronological Split":
                new_train, new_test, manifest = (
                    create_chronological_split(
                        df,
                        target=target,
                        timestamp_column=split_timestamp,
                        test_size=test_fraction,
                        gap=int(split_gap)
                    )
                )

            else:
                new_train, new_test, manifest = (
                    create_duplicate_safe_split(
                        df,
                        target=target,
                        test_size=test_fraction,
                        random_state=42
                    )
                )

            st.session_state["proposed_train"] = new_train
            st.session_state["proposed_test"] = new_test
            st.session_state["proposed_manifest"] = manifest
            st.session_state["proposed_signature"] = (
                split_signature
            )

        except (ValueError, RuntimeError) as error:
            st.session_state.pop("proposed_signature", None)
            st.error(str(error))

    # ----------------------------------------------
    # Review the proposed partitions
    # ----------------------------------------------

    if (
        st.session_state.get("proposed_signature")
        == split_signature
    ):

        new_train = st.session_state["proposed_train"]
        new_test = st.session_state["proposed_test"]
        manifest = st.session_state["proposed_manifest"]

        st.subheader("Split Preview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Original Rows", len(df))
        col2.metric("Training Rows", len(new_train))
        col3.metric("Testing Rows", len(new_test))

        st.write("**Training Dataset Preview**")
        st.dataframe(
            new_train.head(10),
            use_container_width=True
        )

        st.write("**Testing Dataset Preview**")
        st.dataframe(
            new_test.head(10),
            use_container_width=True
        )

        st.subheader("Split Manifest")
        st.json(manifest)

        # Approval is required before downloads.
        approve_split = st.checkbox(
            "I have reviewed this split and approve "
            "exporting these training and testing datasets.",
            key="approve_safe_split"
        )

        if approve_split:

            st.success(
                "Split approved. You can download "
                "the new datasets."
            )

            st.download_button(
                "Download Training CSV",
                data=new_train.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="safe_train.csv",
                mime="text/csv",
                key="download_safe_train"
            )

            st.download_button(
                "Download Testing CSV",
                data=new_test.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="safe_test.csv",
                mime="text/csv",
                key="download_safe_test"
            )

            st.download_button(
                "Download Split Manifest",
                data=json.dumps(
                    manifest,
                    indent=2
                ),
                file_name="split_manifest.json",
                mime="application/json",
                key="download_split_manifest"
            )

    # ----------------------------------------------
    # Phase 5.4: ML Model Evaluation Dashboard
    # ----------------------------------------------

    st.divider()
    st.header("ML Model Evaluation")

    st.write(
        "Train a baseline model using selected "
        "training and testing partitions."
    )

    # Identify available evaluation datasets.
    evaluation_sources = []

    if train_df is not None and test_df is not None:
        evaluation_sources.append(
            "Uploaded Train/Test Files"
        )

    if (
        st.session_state.get("proposed_signature")
        == split_signature
    ):
        evaluation_sources.append(
            "Proposed Safe Split"
        )

    if not evaluation_sources:
        st.info(
            "First upload training and testing CSV files, "
            "or create a split using the section above."
        )

    else:
        evaluation_source = st.selectbox(
            "Select Evaluation Dataset",
            evaluation_sources,
            key="evaluation_source"
        )

        if evaluation_source == "Uploaded Train/Test Files":
            eval_train = train_df
            eval_test = test_df

        else:
            eval_train = st.session_state[
                "proposed_train"
            ]
            eval_test = st.session_state[
                "proposed_test"
            ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Training Records",
            len(eval_train)
        )

        col2.metric(
            "Testing Records",
            len(eval_test)
        )

        # Identify candidate features.
        available_features = [
            col for col in eval_train.columns
            if col != target
            and col in eval_test.columns
        ]

        # Identify direct target copies using
        # the training partition.
        detected_copies = []

        if target in eval_train.columns:
            copy_findings = detect_target_copy(
                eval_train,
                target
            )

            detected_copies = [
                finding["column"]
                for finding in copy_findings
                if finding["column"] in available_features
            ]

        st.subheader("Feature Configuration")

        excluded_features = st.multiselect(
            "Exclude features from model training",
            available_features,
            default=detected_copies,
            key="evaluation_exclusions"
        )

        if detected_copies:
            st.warning(
                "Direct target-copy candidates detected: "
                + ", ".join(detected_copies)
                + ". Review and exclude them."
            )

        st.caption(
            "Also exclude identifiers, timestamps, or "
            "post-outcome features when inappropriate "
            "for the prediction task."
        )

        enable_comparison = st.checkbox(
            "Compare intentionally leaky and repaired models",
            value=False,
            disabled=not bool(detected_copies),
            key="evaluation_comparison"
        )

        if enable_comparison:
            st.warning(
                "The intentionally leaky model is for "
                "demonstration only. Its score must not "
                "be reported as valid model performance."
            )

        st.info(
            "Model scores are meaningful only when the "
            "train/test split and feature availability "
            "match the intended prediction task."
        )

        if st.button(
            "Run Model Evaluation",
            type="primary",
            key="run_model_evaluation"
        ):

            try:
                if len(eval_train) < 30 or len(eval_test) < 10:
                    raise ValueError(
                        "This dashboard requires at least "
                        "30 training and 10 testing records "
                        "for its initial demonstration. "
                        "Use a larger dataset."
                    )

                if target not in eval_train.columns:
                    raise ValueError(
                        "Target missing from training data."
                    )

                if target not in eval_test.columns:
                    raise ValueError(
                        "Target missing from testing data."
                    )

                if enable_comparison:

                    additional_exclusions = [
                        col for col in excluded_features
                        if col not in detected_copies
                    ]

                    result = compare_leakage_impact(
                        eval_train,
                        eval_test,
                        target=target,
                        leakage_columns=detected_copies,
                        task_type=task_type,
                        additional_excluded_columns=(
                            additional_exclusions
                        ),
                    )

                    metrics = result[
                        "repaired_model"
                    ]["metrics"]

                else:
                    evaluator = (
                        evaluate_classification
                        if task_type == "Classification"
                        else evaluate_regression
                    )

                    metrics, model = evaluator(
                        eval_train,
                        eval_test,
                        target=target,
                        excluded_columns=excluded_features
                    )

                st.success(
                    "Model evaluation completed!"
                )

                st.subheader("Model Performance")

                if task_type == "Classification":

                    m1, m2, m3, m4 = st.columns(4)

                    m1.metric(
                        "Accuracy",
                        f"{metrics['accuracy']:.4f}"
                    )

                    m2.metric(
                        "Weighted F1",
                        f"{metrics['f1_weighted']:.4f}"
                    )

                    m3.metric(
                        "Precision",
                        f"{metrics['precision_weighted']:.4f}"
                    )

                    m4.metric(
                        "Recall",
                        f"{metrics['recall_weighted']:.4f}"
                    )

                else:
                    m1, m2, m3 = st.columns(3)

                    m1.metric(
                        "MAE",
                        f"{metrics['mae']:.4f}"
                    )

                    m2.metric(
                        "RMSE",
                        f"{metrics['rmse']:.4f}"
                    )

                    r2_value = metrics["r2"]

                    m3.metric(
                        "R²",
                        (
                            f"{r2_value:.4f}"
                            if r2_value is not None
                            else "N/A"
                        )
                    )

                st.write(
                    "**Model:**",
                    metrics["model"]
                )

                st.write(
                    "**Features Used:**",
                    metrics["features_used"]
                )

                st.write(
                    "**Excluded Features:**",
                    metrics["excluded_columns"]
                )
                

                if enable_comparison:

                    st.subheader(
                        "Before/After Leakage Comparison"
                    )

                    metric_name = result[
                        "comparison_metric"
                    ]

                    leaky_score = result[
                        "leaky_model"
                    ]["metrics"][metric_name]

                    repaired_score = result[
                        "repaired_model"
                    ]["metrics"][metric_name]

                    comparison_df = pd.DataFrame({
                        "Model": [
                            "Intentionally Leaky",
                            "Repaired Features"
                        ],
                        metric_name: [
                            leaky_score,
                            repaired_score
                        ]
                    })

                    st.dataframe(
                        comparison_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.bar_chart(
                        comparison_df.set_index("Model")
                    )

                    st.warning(result["warning"])

            except (ValueError, TypeError) as error:
                st.error(str(error))
                
    # ----------------------------------------------
    # Phase 7.2: Audit Report Generation
    # ----------------------------------------------

    st.divider()
    st.header("Leakage Audit Report")

    st.write(
        "Generate and download a structured JSON "
        "report of the current leakage scan."
    )

    scan_is_current = (
        "scan_results" in st.session_state
        and st.session_state.get("scan_signature")
        == current_signature
    )

    if not scan_is_current:
        st.info(
            "Run Scan for Leakage first to generate "
            "an audit report."
        )

    else:
        findings_for_report = st.session_state[
            "scan_results"
        ]

        if source == "Upload CSV":
            dataset_name = (
                uploaded_file.name
                if uploaded_file is not None
                else "Uploaded Dataset"
            )
        else:
            dataset_name = "Demo Dataset"

        report_signature = (
            current_signature,
            dataset_name,
        )

        if st.button(
            "Generate Audit Report",
            key="generate_audit_report"
        ):

            try:
                audit_report = generate_audit_report(
                    df=df,
                    target=target,
                    findings=findings_for_report,
                    dataset_name=dataset_name,
                    task_type=task_type,
                )

                report_json = export_report_json(
                    audit_report
                )

                st.session_state["audit_report"] = (
                    audit_report
                )

                st.session_state["audit_report_json"] = (
                    report_json
                )

                st.session_state["audit_report_signature"] = (
                    report_signature
                )

            except ValueError as error:
                st.session_state.pop(
                    "audit_report_signature", None
                )
                st.error(str(error))

        if (
            st.session_state.get(
                "audit_report_signature"
            ) == report_signature
        ):

            audit_report = st.session_state[
                "audit_report"
            ]

            st.success(
                "Audit report generated successfully!"
            )

            st.subheader("Report Summary")

            report_summary = audit_report[
                "risk_summary"
            ]

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Total Findings",
                report_summary["total_findings"]
            )

            c2.metric(
                "Confirmed",
                report_summary["confirmed"]
            )

            c3.metric(
                "Needs Review",
                report_summary["needs_review"]
            )

            st.write(
                "**Dataset:**",
                dataset_name
            )

            st.write(
                "**Target Column:**",
                target
            )

            st.write(
                "**Machine Learning Task:**",
                task_type
            )

            with st.expander("Preview Full JSON Report"):
                st.json(audit_report)

            st.download_button(
                "Download JSON Audit Report",
                data=st.session_state[
                    "audit_report_json"
                ],
                file_name="leakguard_audit_report.json",
                mime="application/json",
                key="download_audit_report",
            )
            
            markdown_report = export_report_markdown(
                audit_report
            )

            st.download_button(
                "Download Readable Audit Report",
                data=markdown_report,
                file_name="leakguard_audit_report.md",
                mime="text/markdown",
                key="download_markdown_report",
            )


            st.caption(
                "This initial report includes the "
                "current scan findings and dataset "
                "summary. Approved fixes, split details, "
                "and evaluation metrics will be connected "
                "in a later reporting step."
            )

            
else:
    st.info("Upload a CSV dataset to begin.")
