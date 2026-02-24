
import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime
import os

# Set page config
st.set_page_config(
    page_title="Golf Tournament Prediction Analysis",
    page_icon="⛳",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stPlotlyChart {
        background-color: #ffffff;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    h1, h2, h3 {
        color: #1f77b4;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    .explanation-box {
        background-color: #e1f5fe;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
        border-left: 5px solid #03a9f4;
    }
    </style>
""", unsafe_allow_html=True)

def plot_confusion_matrix(conf_matrix, title):
    """Create a styled confusion matrix plot"""
    fig = go.Figure(data=go.Heatmap(
        z=conf_matrix,
        x=['Predicted 0', 'Predicted 1'],
        y=['Actual 0', 'Actual 1'],
        colorscale='Blues',
        showscale=True
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        width=400,
        height=400
    )
    
    return fig

def plot_model_evolution_timeline():
    """Create a timeline visualization of model evolution"""
    fig = go.Figure()
    
    versions = ['v1', 'v2', 'v3']
    improvements = [
        ['Basic Models', 'Simple Features', 'No Class Balance'],
        ['Enhanced Features', 'Class Balancing', 'AUC-ROC Focus'],
        ['Ensemble Methods', 'Missing Value Handling', 'Cross-validation']
    ]
    
    for i, (version, impr) in enumerate(zip(versions, improvements)):
        fig.add_trace(go.Scatter(
            x=[i, i+0.5],
            y=[0, 0],
            mode='lines+markers+text',
            name=version,
            text=[version, '<br>'.join(impr)],
            textposition="top center",
            line=dict(width=2),
            marker=dict(size=10)
        ))
    
    fig.update_layout(
        title="Model Evolution Timeline",
        showlegend=False,
        height=300,
        xaxis=dict(showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False, showgrid=False)
    )
    
    return fig

def plot_model_metrics():
    """Create a visualization of model metrics"""
    metrics = {
        'Random Forest': {
            'accuracy': 0.9930,
            'auc_roc': 0.6006,
            'cv_auc': 0.6406,
            'cv_std': 0.1196
        },
        'XGBoost': {
            'accuracy': 0.9925,
            'auc_roc': 0.6305,
            'cv_auc': 0.6581,
            'cv_std': 0.1718
        },
        'Logistic Regression': {
            'accuracy': 0.6011,
            'auc_roc': 0.3691,
            'cv_auc': 0.5437,
            'cv_std': 0.1616
        },
        'Voting Ensemble': {
            'accuracy': 0.9930,
            'auc_roc': 0.4003,
            'cv_auc': 0.5812,
            'cv_std': 0.1757
        },
        'Stacking Ensemble': {
            'accuracy': 0.8877,
            'auc_roc': 0.6252,
            'cv_auc': 0.6527,
            'cv_std': 0.1622
        }
    }
    
    fig = make_subplots(rows=1, cols=2, 
                       subplot_titles=('Model Accuracy vs AUC-ROC', 'Cross-validation AUC Scores'))
    
    models = list(metrics.keys())
    
    # Accuracy and AUC-ROC comparison
    fig.add_trace(
        go.Bar(name='Accuracy', x=models, y=[m['accuracy'] for m in metrics.values()]),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(name='AUC-ROC', x=models, y=[m['auc_roc'] for m in metrics.values()]),
        row=1, col=1
    )
    
    # Cross-validation scores with error bars
    fig.add_trace(
        go.Bar(
            name='CV AUC',
            x=models,
            y=[m['cv_auc'] for m in metrics.values()],
            error_y=dict(
                type='data',
                array=[m['cv_std'] * 2 for m in metrics.values()],
                visible=True
            )
        ),
        row=1, col=2
    )
    
    fig.update_layout(height=500, barmode='group')
    fig.update_xaxes(tickangle=45)
    
    return fig

def main():
    # Title and Introduction
    st.title("⛳ Golf Tournament Winner Prediction Analysis")
    st.markdown("""
        This dashboard presents a comprehensive analysis of our golf tournament winner prediction models,
        showing the evolution from basic implementation to advanced ensemble methods with missing value handling.
    """)
    
    with st.expander("🎯 What is this project about?"):
        st.markdown("""
            This project aims to predict winners of golf tournaments using machine learning. We:
            1. **Process** historical golf tournament data (2018-2022)
            2. **Engineer** advanced features including performance trends
            3. **Handle** missing values using imputation
            4. **Train** various models including ensembles
            5. **Evaluate** using cross-validation
            
            The goal is to create a reliable system that can predict tournament winners based on past performance and course statistics.
        """)
    
    # Data Overview
    st.header("1. Data Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
            ### Dataset Statistics
            - 392,238 records
            - 56 tournaments
            - 644 players
            - 2018-2022 coverage
        """)
    with col2:
        st.markdown("""
            ### Features
            - Basic: strokes, par, yards
            - Trends: rolling averages
            - Consistency: volatility
            - Performance: improvements
        """)
    with col3:
        st.markdown("""
            ### Class Distribution
            - Winners: 15 samples
            - Non-winners: 2,131 samples
            - Imbalance ratio: ~142:1
        """)
    
    # Model Evolution
    st.header("2. Model Evolution")
    st.plotly_chart(plot_model_evolution_timeline(), use_container_width=True)
    
    # Model Performance
    st.header("3. Model Performance")
    st.plotly_chart(plot_model_metrics(), use_container_width=True)
    
    # Best Model Analysis
    st.header("4. Best Model Analysis")
    st.markdown("""
        ### XGBoost (Best Overall Performance)
        - **Cross-val AUC:** 0.6581 (±0.1718)
        - **AUC-ROC:** 0.6305
        - **Accuracy:** 0.9925
        
        ### Stacking Ensemble (Most Balanced)
        - **Cross-val AUC:** 0.6527 (±0.1622)
        - **AUC-ROC:** 0.6252
        - **Accuracy:** 0.8877
        
        ### Key Improvements in v3:
        1. **Missing Value Handling**
           - Implemented imputation for missing data
           - Improved model robustness
        
        2. **Enhanced Features**
           - Added performance volatility
           - Trend strength indicators
           - Improvement tracking
        
        3. **Better Evaluation**
           - Cross-validation scores
           - Multiple metrics tracking
           - Probability calibration
    """)
    
    # Future Improvements
    st.header("5. Future Improvements")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
            ### Model Enhancements
            - Neural networks for sequence modeling
            - Bayesian optimization for hyperparameters
            - More sophisticated ensemble techniques
            - Probability calibration improvements
        """)
    with col2:
        st.markdown("""
            ### Data Improvements
            - Additional historical data
            - Weather and course conditions
            - Player rankings and statistics
            - Tournament importance factors
        """)

if __name__ == "__main__":
    main()