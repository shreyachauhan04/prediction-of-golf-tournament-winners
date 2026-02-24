import pandas as pd
import numpy as np
import re
import os

print("--- Starting the Golf Data Merge Script (v2) ---")

# --- 1. Define File Paths ---
holes_file = "holesData2018-2022.csv"
course_file = "courseStats2018-2022.csv"
output_file = "merged_golf_data_2018-2022.csv"

# Check if the files exist
if not os.path.exists(holes_file) or not os.path.exists(course_file):
    print(f"🚨 ERROR: Make sure '{holes_file}' and '{course_file}' are in the same folder as this script.")
    exit()

# --- 2. Load Data ---
try:
    print("\n--- Loading data files... ---")
    df_holes = pd.read_csv(holes_file)
    df_course = pd.read_csv(course_file)
    print("✅ Data loaded successfully.")
except Exception as e:
    print(f"🚨 ERROR: Could not load the data files. {e}")
    exit()

# --- 3. Reshape Holes Data from Wide to Long Format ---
print("\n--- Reshaping player score data... ---")
try:
    # Identify the columns that identify a unique round for a player
    id_vars = [col for col in df_holes.columns if not col.startswith(('par_', 'strokes_'))]
    
    # Use pandas.wide_to_long to unpivot the data
    # This turns columns 'par_1', 'strokes_1', 'par_2', etc., into rows
    df_holes_long = pd.wide_to_long(
        df_holes,
        stubnames=['par', 'strokes'],
        i=id_vars,
        j='hole',
        sep='_',
        suffix='\d+'
    ).reset_index()
    print(f"✅ Player data successfully reshaped into a 'long' format with {len(df_holes_long):,} rows.")
except Exception as e:
    print(f"🚨 ERROR: Failed to reshape the holes data. {e}")
    exit()

# --- 4. Clean and Standardize Tournament Names ---
print("\n--- Standardizing tournament names... ---")
def clean_tournament_name(name):
    """A manual function to clean and standardize tournament names."""
    if pd.isna(name): return None
    name = str(name).lower()
    name = name.replace("the masters tournament", "masters tournament")
    name = name.replace("the open championship", "the open")
    name = name.replace("u.s. open", "us open")
    name = re.sub(r'[^\w\s]', '', name)
    suffixes_to_remove = ['championship', 'classic', 'invitational', 'open', 'challenge']
    for suffix in suffixes_to_remove:
        name = name.replace(suffix, '')
    name = " ".join(name.split())
    return name

# Use the correct column names provided by the user
df_holes_long['clean_name'] = df_holes_long['event_name'].apply(clean_tournament_name)
df_course['clean_name'] = df_course['tournament'].apply(clean_tournament_name)

# Convert start_date to datetime objects for accurate merging
df_holes_long['start_date'] = pd.to_datetime(df_holes_long['competition_start_date']).dt.date
df_course['start_date'] = pd.to_datetime(df_course['start_date']).dt.date

# --- 5. Merge the Datasets ---
print("\n--- Merging the two datasets... ---")
try:
    # Merge on the cleaned name, start date, and now the 'hole' column
    merged_df = pd.merge(
        df_holes_long,
        df_course,
        on=['clean_name', 'start_date', 'hole'],
        how='left',
        suffixes=('_player', '_course') # Suffixes for any other overlapping columns
    )
    print(f"✅ Merge complete. The final dataset has {merged_df.shape[0]:,} rows.")
except Exception as e:
    print(f"🚨 ERROR: The merge operation failed. {e}")
    exit()

# --- 6. Save the Merged File ---
print(f"\n--- Saving the merged file... ---")
try:
    # Drop the intermediate cleaning and redundant columns before saving
    columns_to_drop = ['clean_name', 'tournament', 'season', 'end_date']
    merged_df.drop(columns=[col for col in columns_to_drop if col in merged_df.columns], inplace=True)
    
    merged_df.to_csv(output_file, index=False)
    print(f"✅ Success! Merged file saved as '{output_file}' in the current folder.")
except Exception as e:
    print(f"🚨 ERROR: Could not save the file. {e}")