# LeakGuard AI – ML Data Leakage Detector

**Identify, analyze, and manage data leakage risks in machine learning datasets before model training and evaluation.**

LeakGuard AI is an interactive machine learning dataset auditing application built with Python and Streamlit. It helps identify common data leakage risks that can lead to misleading model performance and unreliable evaluation results.

The application provides dataset validation, multiple leakage detection techniques, risk analysis, safer dataset splitting, model evaluation, and downloadable audit reports through an interactive dashboard.

## Key Features

### 1. Dataset Upload and Validation
- Upload CSV datasets for analysis.
- Validate dataset structure and contents.
- Identify invalid or problematic input files.

### 2. Data Leakage Detection
Detect different types of potential data leakage, including:

- **Target Leakage:** Detect features that directly reveal the target variable.
- **Target Proxy Detection:** Identify features that may indirectly represent the target.
- **Train-Test Overlap:** Identify duplicate records across training and testing datasets.
- **Group Overlap:** Check for overlapping groups between dataset splits.
- **Temporal Leakage:** Identify potential time-related leakage.
- **Preprocessing Leakage:** Analyze preprocessing operations for possible leakage risks.
- **Metadata Analysis:** Examine metadata-related leakage risks.

### 3. Leakage Risk Dashboard
- Display detected leakage findings.
- Categorize findings by severity and confidence.
- Visualize risk summaries and detection results.
- Present findings through interactive charts.

### 4. Leakage Fix Recommendations
- Review suggested corrections for detected issues.
- Examine proposed changes before applying them.
- Apply supported corrections through the application.

### 5. Safe Train-Test Splitting
- Generate safer train-test splits.
- Support duplicate-aware splitting strategies.
- Help reduce overlap-related evaluation risks.

### 6. Machine Learning Model Evaluation
- Evaluate machine learning models using training and testing datasets.
- View performance metrics.
- Compare evaluation results.

### 7. Audit Reports
- Generate dataset audit reports.
- Export reports in JSON and Markdown formats.
- Review leakage findings and risk information.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend / Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, SciPy |
| Data Visualization | Plotly |
| Testing | Pytest |

## Project Structure

```text
leakguard-ai-ml-data-leakage-detector/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── demo/
│
├── src/
│   ├── detectors/
│   │   ├── metadata.py
│   │   ├── overlap.py
│   │   ├── preprocessing.py
│   │   ├── target_proxy.py
│   │   └── temporal.py
│   │
│   ├── dashboard.py
│   ├── evaluator.py
│   ├── explainability.py
│   ├── fix_engine.py
│   ├── loader.py
│   ├── reporting.py
│   └── schemas.py
│
└── tests/
```

## Installation and Setup

### Prerequisites
- Python 3.10 or later recommended.
- Git.

### 1. Clone the repository

```bash
git clone https://github.com/NahanaFathima/leakguard-ai-ml-data-leakage-detector.git
```

### 2. Navigate to the project directory

```bash
cd leakguard-ai-ml-data-leakage-detector
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Running Tests

The project includes an automated test suite covering its major modules and functionality.

Run the tests using:

```bash
pytest -v
```

**Latest recorded test result:** 95 tests passed.

## Testing and Validation

The application has been tested using:
- Built-in demonstration datasets covering different leakage scenarios.
- A real-world Adult Census Income dataset.
- Separate training and testing datasets.
- Dataset validation and leakage detection workflows.
- Model evaluation and audit report generation.
- Duplicate-aware train-test splitting.

## Project Highlights

- Multiple data leakage detection techniques in one application.
- Interactive risk analysis and visualization.
- Reviewable leakage correction workflows.
- Safer dataset splitting strategies.
- Integrated machine learning model evaluation.
- Downloadable dataset audit reports.
- Automated testing across project modules.

## Author

**Nahana Fathima**

B.Tech – Computer Science and Engineering (Artificial Intelligence)

GitHub: [NahanaFathima](https://github.com/NahanaFathima)

---

*LeakGuard AI is a dataset auditing and analysis tool intended to help identify potential data leakage risks. Detection results should be reviewed in the context of the dataset and machine learning task.*
