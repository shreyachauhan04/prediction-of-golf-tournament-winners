import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.utils import class_weight
from sklearn.ensemble import StackingClassifier
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

print("--- Starting Tournament Winner Prediction Model (v3 - Ensemble) ---")

# --- 1. Load and Prepare Data ---
print("\n--- Loading and preparing data... ---")
try:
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

# Add enhanced performance metrics
tournament_stats['start_date'] = pd.to_datetime(tournament_stats['start_date'])
tournament_stats = tournament_stats.sort_values('start_date')

def get_enhanced_performance(group):
    # Basic rolling statistics
    group['recent_avg_strokes'] = group['total_strokes'].rolling(window=3, min_periods=1).mean().shift(1)
    group['recent_avg_to_par'] = group['total_strokes_to_par'].rolling(window=3, min_periods=1).mean().shift(1)
    
    # Trend indicators
    group['stroke_trend'] = group['total_strokes'].diff().rolling(window=3, min_periods=1).mean().shift(1)
    group['par_trend'] = group['total_strokes_to_par'].diff().rolling(window=3, min_periods=1).mean().shift(1)
    
    # Consistency metrics
    group['recent_consistency'] = group['total_strokes'].rolling(window=5, min_periods=1).std().shift(1)
    
    # New: Performance variability
    group['performance_volatility'] = group['total_strokes'].rolling(window=5, min_periods=1).std().shift(1)
    
    # New: Trend strength
    group['trend_strength'] = abs(group['stroke_trend']) / (group['recent_consistency'] + 1)
    
    # New: Recent improvement indicator
    group['improving'] = (group['stroke_trend'] < 0).astype(int)
    
    return group

tournament_stats = tournament_stats.groupby('player_id').apply(get_enhanced_performance)

# Determine tournament winners
winners = tournament_stats.loc[tournament_stats.groupby('event_name')['total_strokes'].idxmin()]
tournament_stats['is_winner'] = tournament_stats.apply(
    lambda x: 1 if x.name in winners.index else 0, axis=1
)

# --- 3. Prepare Features for Modeling ---
print("\n--- Preparing features for modeling... ---")

features = [
    'avg_strokes', 'std_strokes', 
    'avg_strokes_to_par', 'std_strokes_to_par',
    'avg_yards', 'avg_par', 
    'recent_avg_strokes', 'recent_avg_to_par',
    'stroke_trend', 'par_trend', 
    'recent_consistency',
    'performance_volatility',
    'trend_strength',
    'improving'
]

# Create and fit the imputer
imputer = SimpleImputer(strategy='mean')
X = tournament_stats[features]
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
y = tournament_stats['is_winner']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Calculate class weights
class_weights = dict(enumerate(class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)))

# --- 4. Create Base Models ---
print("\n--- Creating base models... ---")

rf = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    random_state=42
)

xgb_model = xgb.XGBClassifier(
    scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
    use_label_encoder=False,
    eval_metric='auc',
    random_state=42
)

lr = LogisticRegression(
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)

# --- 5. Create Ensemble Models ---
print("\n--- Creating ensemble models... ---")

# Voting Classifier
voting_clf = VotingClassifier(
    estimators=[
        ('rf', rf),
        ('xgb', xgb_model),
        ('lr', lr)
    ],
    voting='soft'  # Use probability predictions
)

# Stacking Classifier
estimators = [
    ('rf', rf),
    ('xgb', xgb_model)
]

stacking_clf = StackingClassifier(
    estimators=estimators,
    final_estimator=lr,
    cv=5
)

# Dictionary of all models
models = {
    'Random Forest': rf,
    'XGBoost': xgb_model,
    'Logistic Regression': lr,
    'Voting Ensemble': voting_clf,
    'Stacking Ensemble': stacking_clf
}

# --- 6. Train and Evaluate Models ---
print("\n--- Training and evaluating models... ---")

results = {}
for name, model in models.items():
    print(f"\nTraining {name}...")
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    auc_score = roc_auc_score(y_test, y_pred_proba)
    
    # Cross validation score
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    
    results[name] = {
        'accuracy': accuracy,
        'auc_score': auc_score,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'classification_report': classification_report(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'model': model
    }
    
    print(f"✅ {name} Metrics:")
    print(f"   Accuracy: {accuracy:.4f}")
    print(f"   AUC-ROC Score: {auc_score:.4f}")
    print(f"   Cross-val AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    print("\nClassification Report:")
    print(results[name]['classification_report'])
    print("\nConfusion Matrix:")
    print(results[name]['confusion_matrix'])

# --- 7. Save Best Model ---
print("\n--- Saving best model... ---")
import joblib

# Find best model based on cross-validation score
best_model_name = max(results.items(), key=lambda x: x[1]['cv_mean'])[0]
best_model = models[best_model_name]

try:
    # Save the model, scaler, and imputer
    joblib.dump(best_model, 'best_golf_predictor_v3.joblib')
    joblib.dump(scaler, 'feature_scaler_v3.joblib')
    joblib.dump(imputer, 'feature_imputer_v3.joblib')
    print(f"✅ Successfully saved {best_model_name} as the best model")
except Exception as e:
    print(f"🚨 ERROR: Could not save the model. {e}")

print("\n--- Model Training Complete ---")
print(f"Best Model: {best_model_name}")
print(f"Best Cross-val AUC Score: {results[best_model_name]['cv_mean']:.4f}")

# --- 8. Example Prediction ---
print("\n--- Example Predictions for Latest Tournament ---")
latest_tournament = tournament_stats.sort_values('start_date').tail(5)  # Get last 5 players
latest_features = latest_tournament[features]

# Apply imputation and scaling to new data
latest_features_imputed = pd.DataFrame(imputer.transform(latest_features), columns=features)
latest_features_scaled = scaler.transform(latest_features_imputed)

print("\nPredictions from each model:")
for name, model in models.items():
    probabilities = model.predict_proba(latest_features_scaled)[:, 1]
    print(f"\n{name} Predictions:")
    for i, (prob, player_id) in enumerate(zip(probabilities, latest_tournament['player_id'])):
        print(f"Player {player_id}: {prob:.4f} win probability")