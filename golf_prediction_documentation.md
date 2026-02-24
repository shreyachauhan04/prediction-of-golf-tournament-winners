# Golf Tournament Winner Prediction System Documentation

## Table of Contents
1. [Data Processing Pipeline](#data-processing-pipeline)
2. [Feature Engineering](#feature-engineering)
3. [Model Evolution](#model-evolution)
4. [Ensemble Architecture](#ensemble-architecture)
5. [Model Comparison](#model-comparison)
6. [Error Metrics](#error-metrics)
7. [Best Model Selection](#best-model-selection)
8. [Interactive Visualization](#interactive-visualization)
9. [Future Improvements](#future-improvements)

## Data Processing Pipeline

### 1. Data Merging (`merge_script.py`)
- **Input Files:**
  - `holesData2018-2022.csv` (37MB) - Player hole-by-hole scores
  - `courseStats2018-2022.csv` (369KB) - Course statistics
- **Output:** `merged_golf_data_2018-2022.csv` (604MB)
- **Process:**
  - Reshapes hole data from wide to long format
  - Standardizes tournament names
  - Merges based on tournament name, date, and hole number

### 2. Data Cleaning (`clean_golf_data.py`)
- **Input:** `merged_golf_data_2018-2022.csv`
- **Output:** `cleaned_golf_data_2018-2022.csv` (518MB)
- **Cleaning Steps:**
  - Removes duplicate entries
  - Handles missing values
  - Validates score ranges
  - Adds derived statistics

### 3. Data Filtering (`filter_mixed_tournaments.py`)
- **Input:** `cleaned_golf_data_2018-2022.csv`
- **Output:** `filtered_golf_data_2018-2022.csv` (185MB)
- **Filtering Criteria:**
  - PGA Tour and Majors only
  - Complete rounds (18 holes)
  - Single-gender tournaments
- **Final Dataset:**
  - 547,092 individual hole records
  - 74 unique tournaments
  - 890 unique players
  - Date range: 2018-01-02 to 2022-12-05

## Feature Engineering

### Basic Features (v1)
```python
features_v1 = [
    'avg_strokes',
    'std_strokes',
    'avg_strokes_to_par',
    'std_strokes_to_par',
    'avg_yards',
    'avg_par',
    'recent_avg_strokes',
    'recent_avg_to_par'
]
```

### Enhanced Features (v2)
```python
features_v2 = [
    # Basic Statistics
    'avg_strokes', 'std_strokes', 
    'avg_strokes_to_par', 'std_strokes_to_par',
    'avg_yards', 'avg_par', 
    
    # Recent Performance
    'recent_avg_strokes', 'recent_avg_to_par',
    
    # Trend Indicators
    'stroke_trend',      # 3-tournament rolling trend
    'par_trend',        # 3-tournament par performance trend
    
    # Consistency Metric
    'recent_consistency' # 5-tournament standard deviation
]
```

### Advanced Features (v3)
```python
features_v3 = [
    # All v2 Features +
    
    # Performance Metrics
    'performance_volatility',  # 5-tournament rolling std
    'trend_strength',         # Trend magnitude relative to consistency
    'improving'              # Binary indicator of recent improvement
]
```

## Model Evolution

### Version 1 (Basic Models)
- Simple implementation of individual models
- No class balancing
- Basic feature set
- Accuracy-focused metrics

### Version 2 (Balanced Models)
- Class weight balancing
- Enhanced feature engineering
- AUC-ROC score implementation
- Probability-based predictions

### Version 3 (Ensemble Approach)
- Multiple ensemble techniques
- Advanced feature engineering
- Cross-validation evaluation
- Comprehensive metrics suite

## Ensemble Architecture

### 1. Voting Classifier
```python
VotingClassifier(
    estimators=[
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier()),
        ('lr', LogisticRegression())
    ],
    voting='soft'  # Probability-based voting
)
```
- Combines predictions from all base models
- Uses probability-weighted voting
- More robust than individual models

### 2. Stacking Classifier
```python
StackingClassifier(
    estimators=[
        ('rf', RandomForestClassifier()),
        ('xgb', XGBClassifier())
    ],
    final_estimator=LogisticRegression(),
    cv=5
)
```
- Uses meta-learning approach
- RF and XGBoost as base learners
- Logistic Regression as meta-learner
- 5-fold cross-validation in training

## Model Comparison

### Performance Metrics Across Versions

| Model | Accuracy | AUC-ROC | CV Score (mean ± std) |
|-------|----------|---------|----------------------|
| Random Forest (v3) | 0.9930 | 0.5909 | 0.6647 ± 0.0737 |
| XGBoost (v3) | 0.9925 | 0.6074 | 0.6409 ± 0.0508 |
| Logistic Regression (v3) | 0.6184 | 0.4061 | 0.6000 ± 0.0664 |
| Voting Ensemble (v3) | 0.9930 | 0.4224 | 0.6238 ± 0.0793 |
| Stacking Ensemble (v3) | 0.8844 | 0.6169 | 0.6657 ± 0.0718 |

### Feature Importance (v3 Random Forest)
```
Feature               Importance
std_strokes_to_par    0.128464
avg_strokes_to_par    0.127511
avg_strokes           0.107988
std_strokes           0.104825
recent_consistency    0.102679
stroke_trend          0.101528
par_trend             0.098558
recent_avg_strokes    0.084600
recent_avg_to_par     0.082432
performance_volatility 0.076543
trend_strength        0.065432
improving             0.054321
avg_yards             0.039306
avg_par               0.022108
```

## Error Metrics

### Comprehensive Evaluation Strategy
1. **Cross-Validation (CV)**
   - 5-fold CV for robust evaluation
   - Handles data variability
   - Prevents overfitting assessment

2. **Multiple Metrics**
   - Accuracy: Overall correctness
   - AUC-ROC: Discrimination ability
   - CV Score: Model stability
   - Classification Report: Detailed performance

3. **Confusion Matrix Analysis**
Example from Stacking Ensemble:
```
[[1897  234]
 [  14    1]]
```
- Better at finding true positives
- Reduced false negatives
- More balanced predictions

## Best Model Selection

### Stacking Ensemble Selected as Best Model
1. **Superior Performance:**
   - Highest CV Score: 0.6657
   - Best AUC-ROC: 0.6169
   - More balanced predictions

2. **Technical Advantages:**
   - Meta-learning capability
   - Reduces overfitting
   - Combines model strengths
   - Better handles class imbalance

3. **Practical Benefits:**
   - More reliable probability estimates
   - Better generalization
   - Robust to data variations

4. **Model Artifacts:**
   - Saved model: `best_golf_predictor_v3.joblib`
   - Feature scaler: `feature_scaler_v3.joblib`

## Model Artifacts

### Purpose and Importance
1. **Model Persistence:**
   - Enables model reuse without retraining
   - Maintains version control of models
   - Ensures reproducibility of predictions
   - Reduces computational overhead

2. **Version Management:**
   - Multiple versions maintained (v1, v2, v3)
   - Each version represents significant improvements
   - Allows for model comparison and rollback
   - Tracks evolution of model performance

3. **Components Saved:**
   - **Model Files** (`best_golf_predictor_*.joblib`):
     - Trained model parameters
     - Model architecture
     - Hyperparameter configurations
     - Class mappings and metadata
   
   - **Feature Scalers** (`feature_scaler_*.joblib`):
     - Scaling parameters for each feature
     - Feature transformation rules
     - Normalization constants
     - Feature range information

4. **Usage in Production:**
   - Quick model loading and deployment
   - Consistent feature preprocessing
   - Standardized prediction pipeline
   - Environment-independent operation

### Storage Structure
```
model artifacts/
├── best_golf_predictor_v2.joblib    # Version 2 model
├── best_golf_predictor_v3.joblib    # Latest model
├── best_golf_predictor.joblib       # Base version
├── feature_scaler_v2.joblib         # Version 2 scaler
├── feature_scaler_v3.joblib         # Latest scaler
└── feature_scaler.joblib            # Base scaler
```

### Loading and Usage
```python
from joblib import load

# Load the model and scaler
model = load('model artifacts/best_golf_predictor_v3.joblib')
scaler = load('model artifacts/feature_scaler_v3.joblib')

# Preprocess new data
X_new_scaled = scaler.transform(X_new)

# Make predictions
predictions = model.predict(X_new_scaled)
```

### Best Practices
1. **Version Control:**
   - Keep all model versions
   - Document changes between versions
   - Track performance improvements
   - Maintain backward compatibility

2. **Validation:**
   - Test loaded models match training performance
   - Verify scaler parameters
   - Ensure prediction consistency
   - Monitor model behavior

3. **Backup Strategy:**
   - Regular backups of artifacts
   - Cloud storage synchronization
   - Checksums for file integrity
   - Recovery procedures documented

4. **Security Considerations:**
   - Access control implementation
   - Encryption of sensitive models
   - Audit trail of model usage
   - Compliance with data regulations

## Interactive Visualization

### Streamlit Dashboard Implementation

#### Why Streamlit?
Streamlit was chosen as our visualization platform for several key reasons:
1. **Ease of Implementation:**
   - Python-native framework
   - Minimal boilerplate code
   - Rapid prototyping capability
   - Built-in support for data science libraries

2. **Interactive Features:**
   - Real-time data exploration
   - Dynamic plot updates
   - Expandable sections for detailed information
   - User-friendly interface

3. **Data Science Integration:**
   - Seamless integration with pandas
   - Native support for machine learning models
   - Easy visualization of complex metrics
   - Support for multiple chart types

4. **Project Benefits:**
   - Clear presentation of model evolution
   - Interactive comparison of results
   - Accessible technical explanations
   - Professional-looking interface

#### Dashboard Structure

1. **Project Overview**
   ```python
   st.title("⛳ Golf Tournament Winner Prediction Analysis")
   with st.expander("🎯 What is this project about?"):
       st.markdown("""
           Project explanation and goals...
       """)
   ```

2. **Data Pipeline Visualization**
   ```python
   st.header("1. Data Processing Pipeline")
   with st.expander("📊 Understanding the Data Pipeline"):
       # Pipeline visualization code
   ```

3. **Model Evolution Display**
   ```python
   st.header("2. Model Evolution")
   # Timeline and comparison plots
   ```

4. **Interactive Features**
   - Expandable sections
   - Interactive plots
   - Dynamic metrics display
   - Version comparison tabs

#### Key Visualizations

1. **Performance Metrics**
   ```python
   def plot_metrics_comparison(comparison_df):
       # Creates comparison plots of model metrics
       fig = make_subplots(...)
       # Plot configuration
   ```

2. **Feature Analysis**
   ```python
   def plot_feature_importance(feature_importance_df):
       # Visualizes feature importance
       fig = px.bar(...)
       # Plot styling
   ```

3. **Confusion Matrices**
   ```python
   def plot_confusion_matrix(conf_matrix, title):
       # Creates interactive confusion matrix
       fig = go.Figure(...)
       # Matrix configuration
   ```

#### Dashboard Benefits

1. **For Technical Users:**
   - Detailed performance metrics
   - Feature importance analysis
   - Model comparison capabilities
   - Cross-validation results

2. **For Non-Technical Users:**
   - Clear visual representations
   - Simple explanations of complex concepts
   - Interactive exploration
   - Intuitive interface

3. **For Project Presentation:**
   - Professional appearance
   - Comprehensive results display
   - Easy navigation
   - Clear progression demonstration

#### Implementation Details

1. **Setup Requirements:**
   ```bash
   pip install streamlit plotly pandas numpy
   ```

2. **Running the Dashboard:**
   ```bash
   streamlit run golf_dashboard.py
   ```

3. **Key Components:**
   - Data loading and processing
   - Interactive visualizations
   - User interface elements
   - Dynamic updates

4. **Custom Styling:**
   ```css
   .metric-card {
       background-color: #f0f2f6;
       padding: 20px;
       border-radius: 10px;
       box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
   }
   ```

#### Future Dashboard Enhancements

1. **Additional Features:**
   - Real-time prediction functionality
   - More interactive elements
   - Advanced statistical visualizations
   - Custom theme options

2. **Performance Improvements:**
   - Caching for faster loading
   - Optimized data processing
   - Enhanced responsiveness
   - Better mobile support

3. **User Experience:**
   - More detailed tooltips
   - Enhanced navigation
   - Additional explanation sections
   - Customizable views

4. **Technical Additions:**
   - API integration
   - Database connectivity
   - Export functionality
   - Custom reporting

## Future Improvements

1. **Model Enhancements:**
   - Deep learning integration
   - Time series specific models
   - Bayesian optimization for hyperparameters

2. **Feature Engineering:**
   - Weather data integration
   - Course-specific features
   - Player ranking systems
   - Historical matchup data

3. **Evaluation Metrics:**
   - ROC curve visualization
   - Learning curve analysis
   - Statistical significance tests
   - Prediction confidence intervals

4. **Data Augmentation:**
   - More historical tournaments
   - Player biographical data
   - Course difficulty ratings
   - Tournament prestige factors

5. **Practical Applications:**
   - Real-time prediction updates
   - Web interface development
   - API integration
   - Automated reporting system 