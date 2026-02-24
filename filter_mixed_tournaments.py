import pandas as pd
import numpy as np

print("--- Starting Additional Golf Data Filtering ---")

# Load the cleaned dataset
input_file = "cleaned_golf_data_2018-2022.csv"
output_file = "filtered_golf_data_2018-2022.csv"

try:
    print("\n--- Loading cleaned dataset... ---")
    df = pd.read_csv(input_file)
    initial_rows = len(df)
    print(f"✅ Loaded {initial_rows:,} rows of data.")
except Exception as e:
    print(f"🚨 ERROR: Could not load the data file. {e}")
    exit()

# --- 1. Filter to PGA Tour and Majors only ---
print("\n--- Filtering for PGA Tour and Majors... ---")
tour_mask = (df['tour_name'].str.lower().str.contains('pga tour', na=False)) | (df['is_major'] == True)
df_filtered = df[tour_mask].copy()
print(f"Rows after tour filtering: {len(df_filtered):,}")

# --- 2. Identify and remove mixed tournaments ---
print("\n--- Identifying mixed tournaments... ---")
# Check gender distribution in each tournament
tournament_gender = df_filtered.groupby('event_name')['gender'].nunique()
mixed_tournaments = tournament_gender[tournament_gender > 1].index
print(f"\nFound {len(mixed_tournaments)} mixed tournaments:")
print(mixed_tournaments.tolist())

# Remove mixed tournaments
df_filtered = df_filtered[~df_filtered['event_name'].isin(mixed_tournaments)]
print(f"\nRows after removing mixed tournaments: {len(df_filtered):,}")

# --- 3. Additional Cleaning ---
# Ensure we have complete rounds (18 holes)
print("\n--- Checking for complete rounds... ---")
holes_per_round = df_filtered.groupby(['event_name', 'player_id', 'round'])['hole'].count()
incomplete_rounds = holes_per_round[holes_per_round != 18].index
print(f"Found {len(incomplete_rounds)} incomplete rounds")

# Remove incomplete rounds
df_filtered = df_filtered[~df_filtered.set_index(['event_name', 'player_id', 'round']).index.isin(incomplete_rounds)]

# --- 4. Save Filtered Dataset ---
print("\n--- Saving filtered dataset... ---")
try:
    df_filtered.to_csv(output_file, index=False)
    print(f"✅ Successfully saved filtered data to '{output_file}'")
    
    # Print summary statistics
    print("\nFinal Dataset Summary:")
    print(f"Total rows: {len(df_filtered):,}")
    print(f"Unique tournaments: {df_filtered['event_name'].nunique()}")
    print(f"Unique players: {df_filtered['player_id'].nunique()}")
    print(f"Date range: {df_filtered['competition_start_date'].min()} to {df_filtered['competition_start_date'].max()}")
    
    # Show tournament types
    print("\nTournament Types:")
    print(df_filtered['tour_name'].value_counts())
    
except Exception as e:
    print(f"🚨 ERROR: Could not save the filtered file. {e}") 