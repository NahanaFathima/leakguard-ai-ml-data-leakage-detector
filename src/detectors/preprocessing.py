
def detect_preprocessing_leakage(recipe):
    """
    Audit a declared preprocessing workflow.

    The recipe records the order of splitting and fitting.
    This function does not execute user code.
    """

    if not isinstance(recipe, dict):
        raise ValueError("Recipe must be a JSON object.")

    steps = recipe.get("steps")

    if not isinstance(steps, list) or not steps:
        raise ValueError("Recipe must contain a non-empty steps list.")

    findings = []
    split_completed = False

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ValueError(f"Step {index} must be an object.")

        operation = step.get("operation")

        if operation not in {"split", "fit", "transform"}:
            raise ValueError(
                f"Unsupported operation at step {index}."
            )

        if operation == "split":
            split_completed = True
            continue

        if operation != "fit":
            continue

        transformer = step.get("transformer")
        data_source = step.get("data")

        if not isinstance(transformer, str) or not transformer:
            raise ValueError(
                f"Missing transformer at step {index}."
            )

        if data_source not in {"all", "train", "test"}:
            raise ValueError(
                f"Invalid data source at step {index}."
            )

        unsafe = (
            not split_completed
            or data_source in {"all", "test"}
        )

        if unsafe:
            findings.append({
                "issue": "Preprocessing Leakage",
                "column": None,
                "severity": "HIGH",
                "confidence": "CONFIRMED",
                "explanation": (
                    f"{transformer} was fitted on "
                    f"'{data_source}' data at step {index}. "
                    "According to the supplied workflow, "
                    "the fit may use information outside "
                    "the training partition."
                ),
                "suggested_fix": (
                    "Split the data first and fit "
                    "preprocessing transformations only "
                    "on training data. Use a scikit-learn "
                    "Pipeline for safe evaluation."
                ),
                "step_number": index,
                "transformer": transformer,
                "data_source": data_source,
            })

    return findings
