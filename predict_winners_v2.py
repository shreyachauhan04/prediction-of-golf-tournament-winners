import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.utils import class_weight
import warnings
warnings.filterwarnings('ignore')

print("--- Starting Tournament Winner Prediction Model (v2) ---")

# --- 1. Load and Prepare Data ---
print("\n--- Loading and preparing data... ---")
try:
    # Load the filtered dataset
    df = pd.read_csv('filtered_golf_data_2018-2022.csv')
    print(f"✅ Loaded {len(df):,} rows of data.")
except Exception as e:
    print(f"🚨 ERROR: Could not load the data file. {e}")
    exit()

# --- 2. Enhanced Feature Engineering ---
print("\n--- Creating enhanced features for prediction... ---")

# Group by tournament and player to get tournament-level stats
tournament_stats = df.groupby(['event_name', 'competition_start_date', 'player_id']).agg({
    'strokes': ['sum', 'mean', 'std'],
    'strokes_to_par': ['sum', 'mean', 'std'],
    'yards': ['mean'],
    'par_player': ['mean']
}).reset_index()

# Flatten column names
tournament_stats.columns = ['event_name', 'start_date', 'player_id', 
                          'total_strokes', 'avg_strokes', 'std_strokes',
                          'total_strokes_to_par', 'avg_strokes_to_par', 'std_strokes_to_par',
                          'avg_yards', 'avg_par']

# Add player's recent performance (last 3 tournaments)
tournament_stats['start_date'] = pd.to_datetime(tournament_stats['start_date'])
tournament_stats = tournament_stats.sort_values('start_date')

def get_enhanced_performance(group):
    # Last 3 tournaments performance
    group['recent_avg_strokes'] = group['total_strokes'].rolling(window=3, min_periods=1).mean().shift(1)
    group['recent_avg_to_par'] = group['total_strokes_to_par'].rolling(window=3, min_periods=1).mean().shift(1)
    
    # Trend indicators
    group['stroke_trend'] = group['total_strokes'].diff().rolling(window=3, min_periods=1).mean().shift(1)
    group['par_trend'] = group['total_strokes_to_par'].diff().rolling(window=3, min_periods=1).mean().shift(1)
    
    # Consistency metrics
    group['recent_consistency'] = group['total_strokes'].rolling(window=5, min_periods=1).std().shift(1)
    
    return group

tournament_stats = tournament_stats.groupby('player_id').apply(get_enhanced_performance)

# Determine tournament winners (lowest total strokes)
winners = tournament_stats.loc[tournament_stats.groupby('event_name')['total_strokes'].idxmin()]
tournament_stats['is_winner'] = tournament_stats.apply(
    lambda x: 1 if x.name in winners.index else 0, axis=1
)

# --- 3. Prepare Features for Modeling ---
print("\n--- Preparing features for modeling... ---")

# Select features for prediction
features = [
    'avg_strokes', 'std_strokes', 
    'avg_strokes_to_par', 'std_strokes_to_par',
    'avg_yards', 'avg_par', 
    'recent_avg_strokes', 'recent_avg_to_par',
    'stroke_trend', 'par_trend', 
    'recent_consistency'
]

X = tournament_stats[features].fillna(0)
y = tournament_stats['is_winner']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Calculate class weights
class_weights = dict(enumerate(class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)))

# --- 4. Train and Evaluate Models ---
print("\n--- Training and evaluating models... ---")

# Initialize models with class weights
models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    ),
    'XGBoost': xgb.XGBClassifier(
        scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
        use_label_encoder=False,
        eval_metric='auc',
        random_state=42
    ),
    'Logistic Regression': LogisticRegression(
        class_weight='balanced',
        random_state=42,
        max_iter=1000
    )
}

# Train and evaluate each model
results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    results[name] = {
        'accuracy': accuracy,
        'auc_score': auc_score,
        'classification_report': classification_report(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'model': model
    }
    
    print(f"✅ {name} Metrics:")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   AUC-ROC Score: {auc_score:.4f}")
    print("\nClassification Report:")
    print(results[name]['classification_report'])
    print("\nConfusion Matrix:")
    print(results[name]['confusion_matrix'])

# --- 5. Feature Importance Analysis ---
print("\n--- Feature Importance Analysis ---")

# Get feature importance from Random Forest
rf_importance = pd.DataFrame({
    'feature': features,
    'importance': models['Random Forest'].feature_importances_
}).sort_values('importance', ascending=False)

print("\nRandom Forest Feature Importance:")
print(rf_importance)

# --- 6. Save Best Model ---
print("\n--- Saving best model... ---")
import joblib

# Find best model based on AUC score
best_model_name = max(results.items(), key=lambda x: x[1]['auc_score'])[0]
best_model = models[best_model_name]

try:
    joblib.dump(best_model, 'best_golf_predictor_v2.joblib')
    joblib.dump(scaler, 'feature_scaler_v2.joblib')
    print(f"✅ Successfully saved {best_model_name} as the best model")
except Exception as e:
    print(f"🚨 ERROR: Could not save the model. {e}")

print("\n--- Model Training Complete ---")
print(f"Best Model: {best_model_name}")
print(f"Best AUC-ROC Score: {results[best_model_name]['auc_score']:.4f}")

# --- 7. Example Prediction ---
print("\n--- Example Prediction for Latest Tournament ---")
latest_tournament = tournament_stats.sort_values('start_date').tail(1)
latest_features = latest_tournament[features].values
latest_features_scaled = scaler.transform(latest_features)
win_probability = best_model.predict_proba(latest_features_scaled)[0, 1]

print(f"\nPlayer: {latest_tournament['player_id'].iloc[0]}")
print(f"Tournament: {latest_tournament['event_name'].iloc[0]}")
print(f"Win Probability: {win_probability:.4f}") 