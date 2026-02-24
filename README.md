# Golf Tournament Winner Prediction System

## Overview
This system predicts winners in golf tournaments using machine learning, with data from 2018-2022. It employs multiple models and ensemble methods to handle the challenging task of predicting tournament winners.

## Data Pipeline
- **Raw Data**: 392,238 records covering:
  - Individual hole scores
  - Course statistics
  - Player performance metrics
- **Feature Engineering**:
  - Basic statistics (strokes, par, yards)
  - Rolling performance metrics
  - Trend indicators
  - Consistency metrics
  - Performance volatility
  - Trend strength analysis

## Model Versions

### Version 1 (Basic Implementation)
- Simple feature set
- Standard models without class balancing
- Results:
  - High accuracy (0.9923) but poor winner prediction
  - All models predict non-winners only
  - AUC-ROC scores around 0.50

### Version 2 (Enhanced Features)
- Added class balancing
- Improved feature engineering
- Results:
  - Better AUC-ROC scores (0.6799 for XGBoost)
  - Still struggles with winner prediction
  - More balanced probability distributions

### Version 3 (Ensemble Methods)
- Advanced ensemble techniques
- Missing value handling with imputation
- Cross-validation for robust evaluation
- Models:
  1. Random Forest
     - Accuracy: 0.9923
     - AUC-ROC: 0.6699
     - Cross-val AUC: 0.6618 (±0.2213)
  2. XGBoost
     - Accuracy: 0.9916
     - AUC-ROC: 0.7445
     - Cross-val AUC: 0.7109 (±0.1626)
  3. Logistic Regression
     - Accuracy: 0.5880
     - AUC-ROC: 0.5794
     - Cross-val AUC: 0.4677 (±0.1300)
  4. Voting Ensemble
     - Accuracy: 0.9923
     - AUC-ROC: 0.6284
     - Cross-val AUC: 0.6232 (±0.1572)
  5. Stacking Ensemble
     - Accuracy: 0.8984
     - AUC-ROC: 0.7523
     - Cross-val AUC: 0.6987 (±0.1811)

## Features
```python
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
```

## Model Files
- `best_golf_predictor.joblib` - Version 1 model
- `best_golf_predictor_v2.joblib` - Version 2 model
- `best_golf_predictor_v3.joblib` - Version 3 model
- `feature_scaler.joblib` - Feature scaler for V1
- `feature_scaler_v2.joblib` - Feature scaler for V2
- `feature_scaler_v3.joblib` - Feature scaler for V3
- `feature_imputer_v3.joblib` - Feature imputer for V3

## Data Files
- `merged_golf_data_2018-2022.csv` - Raw merged data
- `cleaned_golf_data_2018-2022.csv` - Cleaned dataset
- `filtered_golf_data_2018-2022.csv` - Final processed dataset

## Scripts
- `clean_golf_data.py` - Data cleaning pipeline
- `predict_winners.py` - Version 1 prediction model
- `predict_winners_v2.py` - Version 2 prediction model
- `predict_winners_v3.py` - Version 3 prediction model
- `golf_dashboard.py` - Interactive visualization dashboard

## Key Findings
1. Class Imbalance:
   - Only 15 winners vs 2,131 non-winners in test set
   - Required special handling through class weights and ensemble methods

2. Model Performance:
   - XGBoost performs best overall (Cross-val AUC: 0.7109)
   - Stacking Ensemble shows good balance (AUC-ROC: 0.7523)
   - Logistic Regression gives more diverse predictions

3. Prediction Patterns:
   - Random Forest: Conservative (mostly 0.0000)
   - XGBoost: Very low but non-zero probabilities
   - Logistic Regression: More balanced (~0.40-0.48)
   - Stacking Ensemble: Consistent probabilities (~0.458)

## Usage
1. Data Preparation:
```bash
python clean_golf_data.py
```

2. Run Predictions:
```bash
python predict_winners_v3.py  # Latest version
```

3. View Results:
```bash
streamlit run golf_dashboard.py
```

## Future Improvements
1. Data Enhancements:
   - Weather data integration
   - Course-specific features
   - Player ranking systems
   - Historical matchup data

2. Model Improvements:
   - Deep learning integration
   - Time series specific models
   - Bayesian optimization
   - Enhanced ensemble techniques

## Dependencies
- Python 3.11+
- scikit-learn
- XGBoost
- pandas
- numpy
- streamlit
- plotly
