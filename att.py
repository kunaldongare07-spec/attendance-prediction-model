import pandas as pd
import numpy as np
import random

# List of random names
names = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun",
    "Sai", "Reyansh", "Krishna", "Ishaan", "Shaurya",
    "Anaya", "Diya", "Aadhya", "Myra", "Sara",
    "Riya", "Anika", "Ira", "Navya", "Meera"
]

dates = pd.date_range(start="2025-01-01", end="2025-12-31")

data = []

for name in names:
    for date in dates:
        status = np.random.choice(["Present", "Absent"], p=[0.85, 0.15])
        data.append([name, date.strftime("%Y-%m-%d"), status])

df = pd.DataFrame(data, columns=["Name", "Date", "Status"])

file_path = "D:/projects/attendance_prediction model/attendance_prediction model/attendance_dataset.csv"
df.to_csv(file_path, index=False)

print("File saved at:", file_path)