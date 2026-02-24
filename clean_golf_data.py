import pandas as pd
import numpy as np
from datetime import datetime
import os

print("--- Starting Golf Data Cleaning Process ---")

# --- 1. Load the merged dataset ---
input_file = "merged_golf_data_2018-2022.csv"
output_file = "cleaned_golf_data_2018-2022.csv"

if not os.path.exists(input_file):
    print(f"🚨 ERROR: Input file '{input_file}' not found.")
    exit()

try:
    print("\n--- Loading merged dataset... ---")
    df = pd.read_csv(input_file)
    initial_rows = len(df)
    print(f"✅ Loaded {initial_rows:,} rows of data.")
except Exception as e:
    print(f"🚨 ERROR: Could not load the data file. {e}")
    exit()

# --- 2. Basic Data Quality Checks ---
print("\n--- Performing initial data quality checks... ---")
print(f"Initial shape: {df.shape}")
print("\nColumns in dataset:")
print(df.columns.tolist())
print("\nMissing values per column:")
print(df.isnull().sum())

# --- 3. Remove Duplicate Entries ---
print("\n--- Removing duplicate entries... ---")
initial_dupes = df.duplicated().sum()
df = df.drop_duplicates()
print(f"Removed {initial_dupes:,} duplicate rows.")

# --- 4. Handle Missing Values ---
print("\n--- Handling missing values... ---")

# List of columns that should never be null
critical_columns = ['player_id', 'event_name', 'hole', 'par_player', 'strokes']
missing_critical = df[critical_columns].isnull().sum()
print("\nMissing values in critical columns:")
print(missing_critical)

# Remove rows with missing values in critical columns
df = df.dropna(subset=critical_columns)
print(f"Removed {initial_rows - len(df):,} rows with missing critical data.")

# --- 5. Data Type Corrections ---
print("\n--- Correcting data types... ---")

# Convert date columns to datetime
date_columns = [col for col in df.columns if 'date' in col.lower()]
for col in date_columns:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors='coerce')

# Ensure numeric columns are correct type
numeric_columns = ['par_player', 'par_course', 'strokes', 'yards', 'hole', 'average', 'rank']
for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# --- 6. Data Validation and Cleaning ---
print("\n--- Validating and cleaning data... ---")

# Remove invalid scores (e.g., negative strokes or unreasonable scores)
initial_len = len(df)
df = df[df['strokes'].between(1, 20)]  # Remove unreasonable stroke values
df = df[df['par_player'].between(3, 6)]  # Standard par values only
print(f"Removed {initial_len - len(df):,} rows with invalid par/stroke values.")

# Validate hole numbers
df = df[df['hole'].between(1, 18)]

# --- 7. Add Derived Columns ---
print("\n--- Adding useful derived columns... ---")

# Calculate strokes relative to par
df['strokes_to_par'] = df['strokes'] - df['par_player']

# Add season column (year)
if 'competition_start_date' in df.columns:
    df['season'] = df['competition_start_date'].dt.year

# --- 8. Final Cleaning ---
print("\n--- Performing final cleaning steps... ---")

# Sort the data
df = df.sort_values(['competition_start_date', 'event_name', 'player_id', 'hole'])

# Remove any remaining rows with all NaN values
df = df.dropna(how='all')

# --- 9. Save Cleaned Dataset ---
print("\n--- Saving cleaned dataset... ---")
try:
    df.to_csv(output_file, index=False)
    print(f"✅ Successfully saved cleaned data to '{output_file}'")
    print(f"\nFinal dataset shape: {df.shape}")
    print(f"Total rows removed: {initial_rows - len(df):,}")
    
    # Print sample of unique values in key columns
    print("\nSample of unique values in key columns:")
    for col in ['par_player', 'hole', 'season']:
        if col in df.columns:
            print(f"{col}: {sorted(df[col].unique())}")
            
except Exception as e:
    print(f"🚨 ERROR: Could not save the cleaned file. {e}")

# --- 10. Generate Data Quality Report ---
print("\n--- Generating data quality report... ---")
report = {
    "Total Rows": len(df),
    "Total Columns": len(df.columns),
    "Missing Values": df.isnull().sum().sum(),
    "Unique Players": df['player_id'].nunique(),
    "Unique Events": df['event_name'].nunique(),
    "Date Range": f"{df['competition_start_date'].min()} to {df['competition_start_date'].max()}"
}

print("\nData Quality Report:")
for key, value in report.items():
    print(f"{key}: {value}")

# Print some basic statistics
print("\nBasic Statistics:")
stats_columns = ['strokes', 'par_player', 'strokes_to_par']
print(df[stats_columns].describe()) 