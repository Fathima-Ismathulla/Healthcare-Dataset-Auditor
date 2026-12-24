
import pandas as pd
import numpy as np

# ==========================================
# 1. CREATE HEALTHCARE DATASET
# ==========================================

data = {
    "Patient_ID": [
        "P001", "P002", "P003", "P004", "P005",
        "P006", "P007", "P008", "P009", "P002"
    ],
    "Age": [
        25, 40, np.nan, 150, 55,
        -5, 35, 60, 45, 40
    ],
    "Gender": [
        "Male", "Female", "Male", "Female", np.nan,
        "Male", "female", "Male", "Female", "Female"
    ],
    "Blood_Pressure": [
        "120/80", "130/85", "110/70", "140/90",
        np.nan, "125/80", "High", "118/78",
        "135/85", "130/85"
    ],
    "Glucose": [
        95.5, 110.0, np.nan, 145.0, 100.0,
        90.0, "High", 105.0, 250.0, 110.0
    ],
    "Weight": [
        65.5, 72.0, 80.0, np.nan, 55.5,
        68.0, 75.0, "Unknown", 90.0, 72.0
    ],
    "Appointment_Date": [
        "2026-01-10", "2026-01-12", "2026-01-15",
        "2026-01-18", "2026-01-20", "2026-01-22",
        "Invalid Date", "2026-01-25", None, "2026-01-12"
    ]
}

df = pd.DataFrame(data)


# ==========================================
# 2. UNDERSTANDING YOUR DATASET
# ==========================================

print("\n========== FIRST 5 RECORDS ==========\n")
print(df.head())

print("\n========== LAST 5 RECORDS ==========\n")
print(df.tail())

print("\n========== DATASET INFORMATION ==========\n")
df.info()

print("\n========== STATISTICAL SUMMARY ==========\n")
print(df.describe(include="all"))

print("\n========== COLUMN NAMES ==========\n")
print(df.columns)

print("\n========== DATA TYPES ==========\n")
print(df.dtypes)

print("\n========== DATASET SHAPE ==========\n")
print(df.shape)


# ==========================================
# 3. DATASET SHAPE
# ==========================================

print("\n========== DATASET SHAPE ==========\n")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])
print("Dataset Shape:", df.shape)


# ==========================================
# 4. DATA TYPES
# ==========================================

print("\n========== DATA TYPES ==========\n")

print(df.dtypes)

data_type_report = pd.DataFrame({
    "Column_Name": df.columns,
    "Data_Type": df.dtypes.astype(str).values
})


# ==========================================
# 5. MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========\n")

missing_report = pd.DataFrame({
    "Missing_Count": df.isnull().sum(),
    "Missing_Percentage": (
        df.isnull().sum() / len(df) * 100
    )
})

print(missing_report)

total_missing = int(df.isnull().sum().sum())


# ==========================================
# 6. DUPLICATE PATIENTS
# ==========================================

print("\n========== DUPLICATE PATIENTS ==========\n")

duplicate_patients = df[
    df["Patient_ID"].duplicated(keep=False)
]

duplicate_count = df["Patient_ID"].duplicated().sum()

print("Duplicate Patient Count:", duplicate_count)
print(duplicate_patients)


# ==========================================
# 7. EXACT DUPLICATE ROWS
# ==========================================

print("\n========== EXACT DUPLICATE ROWS ==========\n")

exact_duplicate_count = df.duplicated().sum()

print("Exact Duplicate Rows:", exact_duplicate_count)


# ==========================================
# 8. INVALID AGE
# ==========================================

print("\n========== INVALID AGE RECORDS ==========\n")

invalid_age = df[
    df["Age"].notna() &
    ((df["Age"] < 0) | (df["Age"] > 120))
]

print(invalid_age)


# ==========================================
# 9. INVALID GLUCOSE
# ==========================================

print("\n========== INVALID GLUCOSE RECORDS ==========\n")

glucose_numeric = pd.to_numeric(
    df["Glucose"], errors="coerce"
)

invalid_glucose = df[
    df["Glucose"].notna() &
    (
        glucose_numeric.isna() |
        (glucose_numeric <= 0)
    )
]

print(invalid_glucose)


# ==========================================
# 10. INVALID WEIGHT
# ==========================================

print("\n========== INVALID WEIGHT RECORDS ==========\n")

weight_numeric = pd.to_numeric(
    df["Weight"], errors="coerce"
)

invalid_weight = df[
    df["Weight"].notna() &
    (
        weight_numeric.isna() |
        (weight_numeric <= 0)
    )
]

print(invalid_weight)


# ==========================================
# 11. INVALID BLOOD PRESSURE
# ==========================================

print("\n========== INVALID BLOOD PRESSURE ==========\n")

bp_parts = df["Blood_Pressure"].str.extract(
    r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$"
)

systolic = pd.to_numeric(bp_parts[0], errors="coerce")
diastolic = pd.to_numeric(bp_parts[1], errors="coerce")

bp_valid = (
    systolic.between(50, 250) &
    diastolic.between(30, 150)
)

invalid_bp = df[
    df["Blood_Pressure"].notna() &
    ~bp_valid
]

print(invalid_bp)


# ==========================================
# 12. INVALID APPOINTMENT DATES
# ==========================================

print("\n========== INVALID APPOINTMENT DATES ==========\n")

date_parsed = pd.to_datetime(
    df["Appointment_Date"],
    errors="coerce"
)

invalid_dates = df[
    df["Appointment_Date"].notna() &
    date_parsed.isna()
]

print(invalid_dates)


# ==========================================
# 13. GENDER CONSISTENCY
# ==========================================

print("\n========== GENDER CATEGORIES ==========\n")

print(df["Gender"].value_counts(dropna=False))

gender_cleaned = df["Gender"].str.strip().str.title()

inconsistent_gender = df[
    df["Gender"].notna() &
    (df["Gender"] != gender_cleaned)
]

print("\nInconsistent Gender Records:")
print(inconsistent_gender)


# ==========================================
# 14. AUTOMATED DATA QUALITY REPORT
# ==========================================

audit_report = pd.DataFrame({

    "Quality_Check": [
        "Total Rows",
        "Total Columns",
        "Total Missing Values",
        "Duplicate Patient IDs",
        "Exact Duplicate Rows",
        "Invalid Age Records",
        "Invalid Glucose Records",
        "Invalid Weight Records",
        "Invalid Blood Pressure",
        "Invalid Appointment Dates",
        "Inconsistent Gender Records"
    ],

    "Result": [
        df.shape[0],
        df.shape[1],
        total_missing,
        duplicate_count,
        exact_duplicate_count,
        len(invalid_age),
        len(invalid_glucose),
        len(invalid_weight),
        len(invalid_bp),
        len(invalid_dates),
        len(inconsistent_gender)
    ]
})

print("\n========== FINAL DATA QUALITY REPORT ==========\n")

print(audit_report)


# ==========================================
# 15. EXPORT REPORTS
# ==========================================

# Original dataset
df.to_csv(
    "healthcare_dataset.csv",
    index=False
)

# Missing values report
missing_report.to_csv(
    "healthcare_missing_values_report.csv"
)

# Data types report
data_type_report.to_csv(
    "healthcare_data_types.csv",
    index=False
)

# Main audit report
audit_report.to_csv(
    "healthcare_data_quality_report.csv",
    index=False
)

audit_report.to_html(
    "healthcare_data_quality_report.html",
    index=False
)

# Invalid records
invalid_age.to_csv("invalid_age_records.csv", index=False)

invalid_glucose.to_csv(
    "invalid_glucose_records.csv", index=False
)

invalid_weight.to_csv(
    "invalid_weight_records.csv", index=False
)

invalid_bp.to_csv(
    "invalid_blood_pressure.csv", index=False
)

invalid_dates.to_csv(
    "invalid_appointment_dates.csv", index=False
)

duplicate_patients.to_csv(
    "duplicate_patient_records.csv", index=False
)

inconsistent_gender.to_csv(
    "inconsistent_gender_records.csv", index=False
)


# ==========================================
# 16. FINAL MESSAGE
# ==========================================

print("\n======================================")
print("HEALTHCARE DATA AUDIT COMPLETED!")
print("======================================")

print("\nAll audit reports generated successfully!")
