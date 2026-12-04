
import streamlit as st


EXPLANATIONS = {
    "Direct Target Copy": {
        "meaning": (
            "A feature column contains exactly the same "
            "values as the target column."
        ),
        "risk": (
            "The model may learn the answer directly "
            "instead of learning useful patterns."
        ),
        "action": (
            "Check whether the feature is available "
            "at prediction time. Remove it if it reveals "
            "the target."
        ),
    },

    "Train/Test Row Overlap": {
        "meaning": (
            "Identical feature records appear in both "
            "training and testing datasets."
        ),
        "risk": (
            "The model may be tested on examples it has "
            "already encountered during training."
        ),
        "action": (
            "Review duplicate records and consider "
            "duplicate-safe splitting."
        ),
    },

    "Group Overlap": {
        "meaning": (
            "The same entity IDs appear in both training "
            "and testing datasets."
        ),
        "risk": (
            "The model may memorize entity-specific "
            "patterns when evaluation requires unseen "
            "entities."
        ),
        "action": (
            "Use group-aware splitting when predicting "
            "for previously unseen groups."
        ),
    },

    "Temporal Split Leakage": {
        "meaning": (
            "Training timestamps overlap with or occur "
            "after testing timestamps."
        ),
        "risk": (
            "A forecasting model may be evaluated using "
            "an unrealistic chronological split."
        ),
        "action": (
            "Use chronological splitting and consider "
            "an appropriate gap between partitions."
        ),
    },

    "Preprocessing Leakage": {
        "meaning": (
            "The supplied workflow indicates that "
            "preprocessing was fitted using information "
            "outside the training partition."
        ),
        "risk": (
            "Test-set information may influence the "
            "transformations used during training."
        ),
        "action": (
            "Fit transformations using training data "
            "only. Consider a scikit-learn Pipeline."
        ),
    },

    "Strong Target Association": {
        "meaning": (
            "A feature has an unusually strong statistical "
            "relationship with the target."
        ),
        "risk": (
            "The feature might contain information "
            "derived from the target. However, strong "
            "correlation alone does not prove leakage."
        ),
        "action": (
            "Investigate where the feature comes from "
            "and whether it is available at prediction "
            "time. Do not automatically remove it."
        ),
    },

    "Potential Identifier Leakage": {
        "meaning": (
            "A column appears to identify a customer, "
            "patient, student, device, or another entity."
        ),
        "risk": (
            "The model might memorize entity-specific "
            "information instead of learning patterns "
            "that generalize to new entities."
        ),
        "action": (
            "Review whether the identifier is needed. "
            "Consider group-aware validation when "
            "predicting for unseen entities."
        ),
    },

    "Potential Post-Outcome Leakage": {
        "meaning": (
            "A feature may contain information recorded "
            "after the event being predicted."
        ),
        "risk": (
            "The model might use information that would "
            "not be available when making a real-world "
            "prediction."
        ),
        "action": (
            "Check when this feature becomes available. "
            "Exclude it if it contains future or "
            "post-outcome information."
        ),
    },
}


def explain_finding(finding):
    """
    Generate a human-readable explanation
    for a leakage finding.
    """

    if not isinstance(finding, dict):
        raise ValueError("Finding must be a dictionary.")

    issue = finding.get("issue")

    if not isinstance(issue, str) or not issue.strip():
        raise ValueError("Finding must have an issue name.")

    details = EXPLANATIONS.get(
        issue,
        {
            "meaning": (
                "The detector identified a possible "
                "data leakage concern."
            ),
            "risk": (
                "The effect depends on the dataset "
                "and prediction task."
            ),
            "action": (
                "Review the detector evidence and "
                "investigate the feature or workflow."
            ),
        }
    )

    column = finding.get("column")

    if column is not None and not isinstance(column, str):
        raise ValueError("Column must be a string or None.")

    return {
        "issue": issue,
        "column": column,
        "severity": finding.get("severity", "UNKNOWN"),
        "confidence": finding.get("confidence", "REVIEW"),
        "meaning": details["meaning"],
        "risk": details["risk"],
        "action": details["action"],
        "evidence": finding.get("evidence", {}),
    }


def display_finding_explanation(finding):
    """
    Display simple explanations inside Streamlit.
    """

    explanation = explain_finding(finding)

    st.markdown("#### Understanding This Finding")

    if explanation["column"]:
        st.write(
            "**Affected Column:**",
            explanation["column"]
        )

    st.write(
        "**What does this mean?**"
    )
    st.write(explanation["meaning"])

    st.write(
        "**Why does it matter?**"
    )
    st.write(explanation["risk"])

    st.write(
        "**Recommended Action**"
    )
    st.write(explanation["action"])

    if explanation["confidence"] == "REVIEW":
        st.info(
            "This is a review warning, not confirmed "
            "data leakage. Investigate the prediction "
            "context before taking action."
        )

    elif explanation["confidence"] == "CONFIRMED":
        st.caption(
            "The specified pattern was confirmed by "
            "the detector. Its practical impact still "
            "depends on the prediction context."
        )
