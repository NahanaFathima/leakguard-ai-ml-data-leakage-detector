# LeakGuard AI – ML Data Leakage Detector

**An AI/ML dataset auditing tool that identifies potential data leakage risks before model training and evaluation.**

LeakGuard AI is a Python-based application designed to help machine learning practitioners identify, analyze, and manage common data leakage issues in datasets. It provides an interactive dashboard for dataset validation, leakage detection, safe data splitting, and model evaluation.

## Key Features

- **Dataset Upload & Validation:** Upload CSV datasets and check their structure and data quality.
- **Data Leakage Detection:** Identify potential target leakage, target proxies, train-test overlap, group overlap, temporal leakage, and preprocessing-related risks.
- **Leakage Risk Dashboard:** Visualize detected issues, severity levels, and risk summaries.
- **Safe Dataset Splitting:** Generate safer train-test splits using duplicate-aware splitting strategies.
- **Fix Recommendations:** Review suggested corrections before applying them.
- **ML Model Evaluation:** Evaluate machine learning models and compare performance metrics.
- **Audit Reports:** Generate downloadable JSON and Markdown reports.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Plotly
- Pytest

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/NahanaFathima/leakguard-ai-ml-data-leakage-detector.git
cd leakguard-ai-ml-data-leakage-detector
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the virtual environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Running Tests

Run the automated test suite using:

```bash
pytest -v
```

## Project Structure

```text
leakguard-ai-ml-data-leakage-detector/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   └── ...
│
├── tests/
│   └── ...
│
└── data/
    └── demo/
```

## Project Highlights

- Interactive Streamlit dashboard.
- Multiple data leakage detection techniques.
- Risk analysis and visualization.
- Safer train-test splitting.
- Model evaluation and downloadable audit reports.
- Automated test coverage.

## Author

**Nahana Fathima**

B.Tech Computer Science and Engineering (Artificial Intelligence)

GitHub: [NahanaFathima](https://github.com/NahanaFathima)