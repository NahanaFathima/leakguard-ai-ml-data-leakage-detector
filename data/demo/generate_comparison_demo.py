
import numpy as np
import pandas as pd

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

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance": attendance,
    "passed": passed,
    "result_copy": passed,
})

df.to_csv(
    "data/demo/leakage_comparison_demo.csv",
    index=False
)

print("Dataset created successfully!")
