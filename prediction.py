import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# =========================
# STEP 1: LOAD & COMBINE DATA
# =========================

file_path = "D:/projects/attendance_prediction model/attendance_prediction model/attendance_dataset.csv"

df = pd.read_csv(file_path)

print("Loading Excel files...")


print("Combined data shape:", df.shape)

# =========================
# STEP 2: BASIC CLEANING
# =========================

df['present'] = (df['Status'] == "Present").astype(int)
df['Date'] = pd.to_datetime(df['Date'])



df = df.sort_values(['Name', 'Date'])

# =========================
# STEP 3: TIME FEATURES
# =========================

df['day_of_week'] = df['Date'].dt.weekday   # 0=Mon, 6=Sun
df['is_saturday'] = (df['day_of_week'] == 5).astype(int)
df['day_of_month'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month

# =========================
# STEP 4: ML FEATURES (ALL FEATURES FIRST)
# =========================

# Overall attendance habit
df['emp_avg_attendance'] = (
    df.groupby('Name')['present']
      .transform('mean')
)

# Previous day attendance
df['present_last_1'] = (
    df.groupby('Name')['present']
      .transform(lambda x: x.shift(1))
)

# Last 3 days attendance
df['present_last_3'] = (
    df.groupby('Name')['present']
      .transform(lambda x: x.shift(1).rolling(3).mean())
)

# Absence memory (last 7 days)
df['absent_last_7'] = (
    df.groupby('Name')['present']
      .transform(lambda x: (1 - x).shift(1).rolling(7).sum())
)

# Drop rows without enough history
df = df.dropna()

# =========================
# STEP 5: TRAIN–TEST SPLIT (80–20 TIME-BASED)
# =========================

df = df.sort_values('Date')
split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index]
test_df  = df.iloc[split_index:]

# =========================
# STEP 6: TRAIN MODEL + ACCURACY
# =========================

features = [
    'day_of_week',
    'is_saturday',
    'day_of_month',
    'month',
    'emp_avg_attendance',
    'present_last_1',
    'present_last_3',
    'absent_last_7'
]

X_train = train_df[features]
y_train = train_df['present']

X_test = test_df[features]
y_test = test_df['present']

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=14,
    min_samples_leaf=8,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Threshold tuning
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.6).astype(int)

print("\n📊 MODEL EVALUATION")
print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
print("✅ Accuracy:", round(accuracy * 100, 2), "%")

# =========================
# STEP 7: FINAL MODEL (TRAIN ON ALL DATA)
# =========================

final_model = RandomForestClassifier(
    n_estimators=400,
    max_depth=14,
    min_samples_leaf=8,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)

final_model.fit(df[features], df['present'])

# =========================
# STEP 8: CREATE FUTURE DATES (30 DAYS)
# =========================

last_date = df['Date'].max()
future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=30
)

# =========================
# STEP 9: FUTURE PREDICTION (CONSISTENT FEATURES)
# =========================

predictions = []

for emp in df['Name'].unique():
    emp_hist = df[df['Name'] == emp]

    for d in future_dates:
        weekday = d.weekday()

        # Sunday OFF (business rule)
        if weekday == 6:
            predictions.append([emp, d, "Absent"])
            continue

        row = {
            'day_of_week': weekday,
            'is_saturday': int(weekday == 5),
            'day_of_month': d.day,
            'month': d.month,
            'emp_avg_attendance': emp_hist['present'].mean(),
            'present_last_1': emp_hist.iloc[-1]['present'],
            'present_last_3': emp_hist['present'].tail(3).mean(),
            'absent_last_7': (1 - emp_hist['present'].tail(7)).sum()
        }

        X_future = pd.DataFrame([row])

        prob = final_model.predict_proba(X_future)[0][1]
        pred = 1 if prob >= 0.5 else 0

        predictions.append([
            emp,
            d,
            "Present" if pred == 1 else "Absent"
        ])

# =========================
# STEP 10: CALENDAR OUTPUT
# =========================

pred_df = pd.DataFrame(
    predictions,
    columns=['Name', 'Date', 'Prediction']
)

calendar_df = pred_df.pivot(
    index='Name',
    columns='Date',
    values='Prediction'
)

calendar_df = calendar_df.sort_index(axis=1)

calendar_df.columns = [
    col.date() if isinstance(col, pd.Timestamp) else col
    for col in calendar_df.columns
]

calendar_df.reset_index(inplace=True)
calendar_df.to_excel("daily_attendance_calendar.xlsx", index=False)

print("✅ Daily day-wise attendance prediction saved successfully")
