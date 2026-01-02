import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Step 1: Load raw data
print("Loading raw data...")
df = pd.read_csv('chronic_kidney_disease.csv')

print(f"Original data shape: {df.shape}")
print(f"Missing values before cleaning:\n{df.isnull().sum()}\n")

# Step 2: Replace missing values marked as '?'
df = df.replace('?', pd.NA)

# Step 3: Clean string columns (lowercase and strip whitespace)
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].str.strip().str.lower()

# Step 4: Convert numeric columns
numeric_cols = ['age', 'bp', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wbcc', 'rbcc']
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Step 5: Fill missing values
# For numeric columns, fill with mean
for col in numeric_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mean())

# For categorical columns, fill with mode (most common value)
nominal_cols = ['sg', 'al', 'su', 'rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
for col in nominal_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].mode()[0])

# Fill class column
df['class'] = df['class'].fillna(df['class'].mode()[0])

# Step 6: Encode categorical variables
le = LabelEncoder()
for col in nominal_cols + ['class']:
    if col in df.columns:
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])

# Step 7: Save cleaned data
df.to_csv('chronic_kidney_disease_cleaned.csv', index=False)

print(f"Cleaned data shape: {df.shape}")
print(f"Missing values after cleaning:\n{df.isnull().sum()}\n")
print("✓ Cleaned CSV saved as: chronic_kidney_disease_cleaned.csv")
print("\nFirst 5 rows of cleaned data:")
print(df.head())
