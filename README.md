# Attendance Prediction Model

A machine learning project that predicts daily employee attendance (Present / Absent) for the next 30 days using a Random Forest classifier, and exports the result as an Excel calendar.

## Project Structure

```
attendance_prediction_model/
├── att.py                        # Generates the (synthetic) attendance dataset
├── prediction.py                 # Trains the model, evaluates it, predicts next 30 days
├── attendance_dataset.csv        # Dataset: 20 employees x 365 days (2025)
├── daily_attendance_calendar.xlsx# Output: 30-day predicted attendance calendar
└── README.md
```

## How It Works

1. **Data generation (`att.py`)** creates attendance records for 20 employees for every day of 2025. Each day is randomly marked `Present` (85%) or `Absent` (15%).
2. **Feature engineering (`prediction.py`)** builds these features per employee:
   - `day_of_week`, `is_saturday`, `day_of_month`, `month`
   - `emp_avg_attendance`: the employee's overall attendance rate
   - `present_last_1`: was the employee present yesterday
   - `present_last_3`: attendance rate over the previous 3 days
   - `absent_last_7`: number of absences in the previous 7 days
3. **Train/test split:** a time-based 80/20 split (the model is trained on earlier dates and tested on later dates).
4. **Model:** `RandomForestClassifier` (400 trees, `max_depth=14`, `min_samples_leaf=8`, `class_weight='balanced'`). A probability threshold of 0.6 is used during evaluation.
5. **Future prediction:** the model is retrained on all data and predicts attendance for the next 30 days. Sundays are treated as a weekly off (marked `Absent` by business rule).
6. **Output:** the predictions are saved as a calendar (employees as rows, dates as columns) to `daily_attendance_calendar.xlsx`.

## Requirements

- Python 3.8+
- pandas
- numpy
- scikit-learn
- openpyxl (for writing the Excel file)

Install them with:

```bash
pip install pandas numpy scikit-learn openpyxl
```

## Usage

1. **(Optional) Regenerate the dataset:**
   ```bash
   python att.py
   ```
2. **Run the model:**
   ```bash
   python prediction.py
   ```

> **Note:** both scripts currently use the path `C:/internship-attendance/attendance_dataset.csv`. Change `file_path` at the top of each script to match where your CSV lives (for example, `"attendance_dataset.csv"` to use the file in the project folder).

## Results

Evaluation on the held-out test set (1,432 samples):

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| 0 (Absent)  | 0.14 | 0.44 | 0.22 | 217  |
| 1 (Present) | 0.84 | 0.52 | 0.64 | 1215 |

| Metric | Value |
|--------|-------|
| Accuracy | **51.05%** |
| Macro avg F1 | 0.43 |
| Weighted avg F1 | 0.58 |

Sample console output:

```
MODEL EVALUATION
...
Accuracy: 51.05 %
Daily day-wise attendance prediction saved successfully
```

### Interpreting the results

The dataset is **synthetic**: attendance is assigned at random with a fixed 85% / 15% split, so there are no real patterns (habits, weekday effects, streaks) for the model to learn. Accuracy near 51% is therefore expected, and it is roughly what random guessing gives under these settings. The model does not perform well on this data, and its predictions should not be treated as meaningful.

## Future Improvements

- Replace the synthetic data with **real attendance records**, where patterns such as weekday trends, leave periods, and holidays exist.
- Add holiday and leave calendars as features.
- Compare other models (Logistic Regression, XGBoost, LightGBM) and tune the probability threshold.
- Use a metric suited to the class imbalance (e.g., F1 for the Absent class, PR-AUC) instead of accuracy alone.
- Use relative paths and a `requirements.txt` so the project runs on any machine.

## License

Add a license of your choice (e.g., MIT) before publishing.
