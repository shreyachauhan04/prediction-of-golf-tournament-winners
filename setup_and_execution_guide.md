# Golf Tournament Prediction Project - Setup and Execution Guide

## Table of Contents
1. [Environment Setup](#environment-setup)
2. [Dependencies Installation](#dependencies-installation)
3. [Project Structure](#project-structure)
4. [Data Preparation](#data-preparation)
5. [Running the Models](#running-the-models)
6. [Viewing Results](#viewing-results)
7. [Troubleshooting](#troubleshooting)

## Environment Setup

### Python Installation
1. Download Python 3.8+ from [python.org](https://python.org)
2. During installation:
   - ✅ Add Python to PATH
   - ✅ Install pip
   - ✅ Install for all users

### Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv golf_env

# Activate virtual environment
# Windows:
golf_env\Scripts\activate
# Linux/Mac:
source golf_env/bin/activate
```

## Dependencies Installation

### Core Dependencies
```bash
# Install all required packages
pip install pandas numpy scikit-learn xgboost joblib streamlit plotly seaborn matplotlib

# Verify installations
python -c "import pandas as pd; print(pd.__version__)"
python -c "import sklearn; print(sklearn.__version__)"
python -c "import xgboost as xgb; print(xgb.__version__)"
```

### Version Requirements
```txt
pandas>=1.3.0
numpy>=1.19.0
scikit-learn>=0.24.0
xgboost>=1.4.0
joblib>=1.0.0
streamlit>=1.0.0
plotly>=5.0.0
seaborn>=0.11.0
matplotlib>=3.3.0
```

## Project Structure
```
golf_project/
│
├── data/
│   ├── holesData2018-2022.csv
│   └── courseStats2018-2022.csv
│
├── scripts/
│   ├── merge_script.py
│   ├── clean_golf_data.py
│   ├── filter_mixed_tournaments.py
│   ├── predict_winners_v1.py
│   ├── predict_winners_v2.py
│   ├── predict_winners_v3.py
│   ├── compile_results.py
│   └── golf_dashboard.py
│
├── model_results/
│   ├── model_results_{timestamp}.json
│   ├── model_comparison_{timestamp}.csv
│   └── feature_importance_{timestamp}.csv
│
└── docs/
    ├── golf_prediction_documentation.md
    └── setup_and_execution_guide.md
```

## Data Preparation

### 1. Data Merging
```bash
# Run the merge script
python merge_script.py

# Expected output:
# - merged_golf_data_2018-2022.csv (604MB)
# ✓ Success message with row counts
```

### 2. Data Cleaning
```bash
# Run the cleaning script
python clean_golf_data.py

# Expected output:
# - cleaned_golf_data_2018-2022.csv (518MB)
# ✓ Data quality report
```

### 3. Data Filtering
```bash
# Run the filtering script
python filter_mixed_tournaments.py

# Expected output:
# - filtered_golf_data_2018-2022.csv (185MB)
# ✓ Filtering statistics
```

## Running the Models

### 1. Version 1 (Basic Models)
```bash
# Run the first version
python predict_winners_v1.py

# Expected output:
# - Model training progress
# - Performance metrics
# - best_golf_predictor.joblib
```

### 2. Version 2 (Enhanced Models)
```bash
# Run the second version
python predict_winners_v2.py

# Expected output:
# - Enhanced model metrics
# - Feature importance
# - best_golf_predictor_v2.joblib
```

### 3. Version 3 (Ensemble Models)
```bash
# Run the final version
python predict_winners_v3.py

# Expected output:
# - Ensemble model results
# - Cross-validation scores
# - best_golf_predictor_v3.joblib
```

### 4. Compile Results
```bash
# Compile all results
python compile_results.py

# Expected output:
# - model_results_{timestamp}.json
# - model_comparison_{timestamp}.csv
# - feature_importance_{timestamp}.csv
```

## Viewing Results

### 1. Launch Dashboard
```bash
# Start the Streamlit dashboard
streamlit run golf_dashboard.py

# Access the dashboard:
# Local URL: http://localhost:8501
# Network URL: http://your-ip:8501
```

### 2. Dashboard Navigation
1. Open web browser
2. Navigate to provided URL
3. Explore different sections:
   - Data Processing Pipeline
   - Model Evolution
   - Feature Analysis
   - Performance Analysis
   - Best Model Analysis

## Troubleshooting

### Common Issues and Solutions

1. **Missing Dependencies**
   ```bash
   # Update pip
   python -m pip install --upgrade pip

   # Install missing package
   pip install [package_name]
   ```

2. **Memory Issues**
   - Free up system memory
   - Close unnecessary applications
   - Consider using smaller data sample for testing

3. **File Not Found Errors**
   - Verify file paths
   - Check working directory
   - Ensure data files are in correct location

4. **Dashboard Not Loading**
   ```bash
   # Kill existing Streamlit processes
   # Windows:
   taskkill /f /im streamlit.exe
   # Linux/Mac:
   pkill streamlit

   # Restart dashboard
   streamlit run golf_dashboard.py
   ```

### Getting Help
1. Check error messages in terminal
2. Verify package versions match requirements
3. Ensure all data files are present
4. Check system resources (memory, CPU)

### Best Practices
1. Run scripts in order (merge → clean → filter → models)
2. Keep virtual environment activated
3. Monitor system resources
4. Back up data files before processing

## Additional Notes

### Memory Requirements
- Minimum 8GB RAM recommended
- 1GB free disk space
- Multi-core processor recommended

### Performance Tips
1. Close unnecessary applications
2. Run on local machine (not network drive)
3. Use SSD for better performance
4. Monitor resource usage

### Data Backup
1. Keep original data files safe
2. Back up processed data regularly
3. Save model artifacts after training
4. Export results periodically 