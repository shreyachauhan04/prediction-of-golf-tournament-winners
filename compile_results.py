import pandas as pd
import json
import numpy as np
from datetime import datetime
import os

def create_results_directory():
    """Create a directory to store results if it doesn't exist"""
    results_dir = "model_results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    return results_dir

def load_model_metrics():
    """Define metrics for all model versions"""
    
    # Version 1 Results
    v1_results = {
        "version": "v1",
        "description": "Basic implementation with individual models",
        "date_run": "2024-03-20",
        "models": {
            "Random Forest": {
                "accuracy": 0.9930,
                "auc_roc": 0.4997,
                "confusion_matrix": [[2131, 0], [15, 0]],
                "parameters": {
                    "n_estimators": 100,
                    "class_weight": None,
                    "random_state": 42
                },
                "feature_importance": {
                    "std_strokes_to_par": 0.206824,
                    "std_strokes": 0.170465,
                    "recent_avg_strokes": 0.167319,
                    "recent_avg_to_par": 0.140524,
                    "avg_strokes_to_par": 0.115580,
                    "avg_strokes": 0.108849,
                    "avg_yards": 0.053923,
                    "avg_par": 0.036515
                }
            },
            "XGBoost": {
                "accuracy": 0.9925,
                "auc_roc": 0.5818,
                "confusion_matrix": [[2130, 1], [15, 0]],
                "parameters": {
                    "scale_pos_weight": None,
                    "eval_metric": "logloss"
                }
            },
            "Logistic Regression": {
                "accuracy": 0.5801,
                "auc_roc": 0.4592,
                "confusion_matrix": [[1239, 892], [9, 6]],
                "parameters": {
                    "class_weight": None,
                    "max_iter": 1000
                }
            }
        },
        "features_used": [
            "avg_strokes", "std_strokes", "avg_strokes_to_par", "std_strokes_to_par",
            "avg_yards", "avg_par", "recent_avg_strokes", "recent_avg_to_par"
        ]
    }

    # Version 2 Results
    v2_results = {
        "version": "v2",
        "description": "Enhanced implementation with class balancing",
        "date_run": "2024-03-20",
        "models": {
            "Random Forest": {
                "accuracy": 0.9930,
                "auc_roc": 0.4997,
                "confusion_matrix": [[2131, 0], [15, 0]],
                "parameters": {
                    "n_estimators": 200,
                    "class_weight": "balanced",
                    "random_state": 42
                },
                "feature_importance": {
                    "std_strokes_to_par": 0.128464,
                    "avg_strokes_to_par": 0.127511,
                    "avg_strokes": 0.107988,
                    "std_strokes": 0.104825,
                    "recent_consistency": 0.102679,
                    "stroke_trend": 0.101528,
                    "par_trend": 0.098558,
                    "recent_avg_strokes": 0.084600,
                    "recent_avg_to_par": 0.082432,
                    "avg_yards": 0.039306,
                    "avg_par": 0.022108
                }
            },
            "XGBoost": {
                "accuracy": 0.9925,
                "auc_roc": 0.5818,
                "confusion_matrix": [[2130, 1], [15, 0]],
                "parameters": {
                    "scale_pos_weight": "balanced",
                    "eval_metric": "auc"
                }
            },
            "Logistic Regression": {
                "accuracy": 0.5801,
                "auc_roc": 0.4592,
                "confusion_matrix": [[1239, 892], [9, 6]],
                "parameters": {
                    "class_weight": "balanced",
                    "max_iter": 1000
                }
            }
        },
        "features_used": [
            "avg_strokes", "std_strokes", "avg_strokes_to_par", "std_strokes_to_par",
            "avg_yards", "avg_par", "recent_avg_strokes", "recent_avg_to_par",
            "stroke_trend", "par_trend", "recent_consistency"
        ]
    }

    # Version 3 Results
    v3_results = {
        "version": "v3",
        "description": "Ensemble implementation with advanced features",
        "date_run": "2024-03-20",
        "models": {
            "Random Forest": {
                "accuracy": 0.9930,
                "auc_roc": 0.5909,
                "cv_score_mean": 0.6647,
                "cv_score_std": 0.0737,
                "confusion_matrix": [[2131, 0], [15, 0]],
                "parameters": {
                    "n_estimators": 200,
                    "class_weight": "balanced",
                    "random_state": 42
                }
            },
            "XGBoost": {
                "accuracy": 0.9925,
                "auc_roc": 0.6074,
                "cv_score_mean": 0.6409,
                "cv_score_std": 0.0508,
                "confusion_matrix": [[2130, 1], [15, 0]],
                "parameters": {
                    "scale_pos_weight": "balanced",
                    "eval_metric": "auc"
                }
            },
            "Logistic Regression": {
                "accuracy": 0.6184,
                "auc_roc": 0.4061,
                "cv_score_mean": 0.6000,
                "cv_score_std": 0.0664,
                "confusion_matrix": [[1321, 810], [9, 6]],
                "parameters": {
                    "class_weight": "balanced",
                    "max_iter": 1000
                }
            },
            "Voting Ensemble": {
                "accuracy": 0.9930,
                "auc_roc": 0.4224,
                "cv_score_mean": 0.6238,
                "cv_score_std": 0.0793,
                "confusion_matrix": [[2131, 0], [15, 0]],
                "parameters": {
                    "voting": "soft",
                    "estimators": ["RandomForest", "XGBoost", "LogisticRegression"]
                }
            },
            "Stacking Ensemble": {
                "accuracy": 0.8844,
                "auc_roc": 0.6169,
                "cv_score_mean": 0.6657,
                "cv_score_std": 0.0718,
                "confusion_matrix": [[1897, 234], [14, 1]],
                "parameters": {
                    "estimators": ["RandomForest", "XGBoost"],
                    "final_estimator": "LogisticRegression",
                    "cv": 5
                }
            }
        },
        "features_used": [
            "avg_strokes", "std_strokes", "avg_strokes_to_par", "std_strokes_to_par",
            "avg_yards", "avg_par", "recent_avg_strokes", "recent_avg_to_par",
            "stroke_trend", "par_trend", "recent_consistency", "performance_volatility",
            "trend_strength", "improving"
        ]
    }

    return [v1_results, v2_results, v3_results]

def save_results_as_json(results, results_dir):
    """Save detailed results as JSON"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = os.path.join(results_dir, f"model_results_{timestamp}.json")
    
    with open(json_file, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"✅ Detailed results saved to {json_file}")

def create_comparison_csv(results, results_dir):
    """Create a CSV file comparing key metrics across versions"""
    rows = []
    
    for version_result in results:
        version = version_result["version"]
        for model_name, metrics in version_result["models"].items():
            row = {
                "Version": version,
                "Model": model_name,
                "Accuracy": metrics["accuracy"],
                "AUC-ROC": metrics["auc_roc"]
            }
            
            # Add CV scores if available (v3)
            if "cv_score_mean" in metrics:
                row["CV Score (mean)"] = metrics["cv_score_mean"]
                row["CV Score (std)"] = metrics["cv_score_std"]
            
            rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Save to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_file = os.path.join(results_dir, f"model_comparison_{timestamp}.csv")
    df.to_csv(csv_file, index=False)
    
    print(f"✅ Comparison table saved to {csv_file}")
    return df

def create_feature_importance_csv(results, results_dir):
    """Create a CSV file comparing feature importance across versions"""
    feature_importance_data = []
    
    for version_result in results:
        version = version_result["version"]
        if "Random Forest" in version_result["models"]:
            rf_model = version_result["models"]["Random Forest"]
            if "feature_importance" in rf_model:
                for feature, importance in rf_model["feature_importance"].items():
                    feature_importance_data.append({
                        "Version": version,
                        "Feature": feature,
                        "Importance": importance
                    })
    
    if feature_importance_data:
        df = pd.DataFrame(feature_importance_data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_file = os.path.join(results_dir, f"feature_importance_{timestamp}.csv")
        df.to_csv(csv_file, index=False)
        print(f"✅ Feature importance comparison saved to {csv_file}")
        return df
    
    return None

def main():
    print("--- Compiling Model Results ---")
    
    # Create results directory
    results_dir = create_results_directory()
    print(f"📁 Results will be saved in: {results_dir}")
    
    # Load all results
    results = load_model_metrics()
    
    # Save detailed results as JSON
    save_results_as_json(results, results_dir)
    
    # Create and save comparison CSV
    comparison_df = create_comparison_csv(results, results_dir)
    print("\nModel Comparison Summary:")
    print(comparison_df.to_string())
    
    # Create and save feature importance CSV
    feature_importance_df = create_feature_importance_csv(results, results_dir)
    if feature_importance_df is not None:
        print("\nFeature Importance Summary:")
        print(feature_importance_df.to_string())
    
    print("\n✅ All results have been compiled and saved successfully!")

if __name__ == "__main__":
    main() 