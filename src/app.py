import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
from io import StringIO

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from load_data import load_from_path, load_from_upload, validate_dataset
from clean_data import clean_dataset, get_data_quality_report
from eda import (
    correlation_heatmap, plot_distribution, boxplot_by_target, 
    encode_target_if_needed, create_pairplot, create_feature_importance_plot,
    create_confusion_matrix_plot, plot_target_distribution
)
from model import train_random_forest, create_model_performance_report
import matplotlib.pyplot as plt

# Configure Streamlit page
st.set_page_config(
    page_title="🔬 Biomarker Health Explorer", 
    layout='wide',
    initial_sidebar_state='expanded'
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.25rem;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main title and description
st.markdown('<h1 class="main-header">🔬 Biomarker Analysis & Health Group Explorer</h1>', unsafe_allow_html=True)
st.write("""
Upload a biomarkers CSV file (features + last column = health group) or use the sample dataset to perform comprehensive analysis,
visualization, and machine learning classification.
""")

# Initialize session state variables
if 'df' not in st.session_state:
    st.session_state.df = None
if 'cleaned_df' not in st.session_state:
    st.session_state.cleaned_df = None
if 'model_results' not in st.session_state:
    st.session_state.model_results = None
if 'label_encoder' not in st.session_state:
    st.session_state.label_encoder = None

# Sidebar for data loading and settings
st.sidebar.header("📂 Data Management")
st.sidebar.markdown("---")

# Data source selection
use_sample = st.sidebar.checkbox("📊 Use sample dataset", value=True, help="Load biomarkers.csv from data folder")
uploaded_file = st.sidebar.file_uploader("📁 Upload your CSV file", type=["csv"], help="Upload your own biomarker dataset")

# Load button
load_button = st.sidebar.button("🚀 Load Data", type="primary")

# Data loading logic
if load_button:
    try:
        if uploaded_file is not None:
            with st.spinner("Loading uploaded dataset..."):
                df = load_from_upload(uploaded_file)
                validate_dataset(df)
                st.session_state.df = df
                st.session_state.cleaned_df = None  # Reset cleaned data
                st.session_state.model_results = None  # Reset model results
                st.success(f"✅ Successfully loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
                
        elif use_sample and os.path.exists(config.DATA_PATH):
            with st.spinner("Loading sample dataset..."):
                df = load_from_path(config.DATA_PATH)
                validate_dataset(df)
                st.session_state.df = df
                st.session_state.cleaned_df = None
                st.session_state.model_results = None
                st.success(f"✅ Successfully loaded sample dataset: {df.shape[0]} rows, {df.shape[1]} columns")
                
        else:
            st.error("❌ No data source available. Please upload a CSV file or ensure a sample CSV exists in the data folder.")
            
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")

# Main content area
if st.session_state.df is not None:
    df = st.session_state.df.copy()
    
    # Dataset Overview Section
    st.markdown('<h2 class="section-header">📋 Dataset Overview</h2>', unsafe_allow_html=True)
    
    # Basic metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Rows", df.shape[0])
    with col2:
        st.metric("📈 Columns", df.shape[1])
    with col3:
        st.metric("🔢 Numeric Features", len(df.select_dtypes(include=['number']).columns))
    with col4:
        st.metric("🏷️ Target Classes", df[df.columns[-1]].nunique())
    
    # Data preview
    st.subheader("📄 Data Preview")
    preview_size = st.selectbox("Preview size", [5, 10, 20, 50], index=1)
    st.dataframe(df.head(preview_size), use_container_width=True)
    
    # Column information
    with st.expander("📋 Column Details"):
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes.values,
            'Non-Null Count': df.count().values,
            'Null Count': df.isnull().sum().values,
            'Unique Values': df.nunique().values
        })
        st.dataframe(col_info, use_container_width=True)
    
    # Data Cleaning Section
    st.markdown('<h2 class="section-header">🧹 Data Cleaning</h2>', unsafe_allow_html=True)
    
    if st.button("🔧 Run Cleaning Pipeline", type="secondary"):
        with st.spinner("Cleaning data..."):
            cleaned_df = clean_dataset(df)
            st.session_state.cleaned_df = cleaned_df
            st.session_state.model_results = None  # Reset model results
            
        st.success("✅ Data cleaning completed!")
        
        # Show cleaning summary
        quality_report = get_data_quality_report(cleaned_df)
        st.subheader("📊 Data Quality Report")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("📏 Final Shape", f"{cleaned_df.shape[0]} × {cleaned_df.shape[1]}")
            st.metric("🗑️ Duplicates Removed", df.duplicated().sum())
            st.metric("❌ Missing Values", cleaned_df.isnull().sum().sum())
        
        with col2:
            st.metric("💾 Memory Usage", f"{quality_report['memory_usage'] / 1024:.1f} KB")
            if cleaned_df.select_dtypes(include=['number']).shape[1] > 0:
                st.metric("📊 Numeric Columns", len(cleaned_df.select_dtypes(include=['number']).columns))
        
        st.dataframe(cleaned_df.head(10), use_container_width=True)
    
    # Use cleaned data if available, otherwise use original
    current_df = st.session_state.cleaned_df if st.session_state.cleaned_df is not None else df
    
    # Exploratory Data Analysis Section
    st.markdown('<h2 class="section-header">📊 Exploratory Data Analysis</h2>', unsafe_allow_html=True)
    
    # Target encoding for modeling
    target = current_df.columns[-1]
    df_encoded, label_encoder = encode_target_if_needed(current_df)
    st.session_state.label_encoder = label_encoder
    
    st.info(f"🎯 Detected target column: **{target}**")
    class_counts = df_encoded[target].value_counts()
    if (class_counts.min() < 5):
        st.warning(f"Low per-class samples detected: {class_counts.to_dict()}. CV folds will be reduced and stratification may be disabled.")
    
    # EDA Controls
    eda_col1, eda_col2, eda_col3 = st.columns(3)
    
    with eda_col1:
        if st.button("🔥 Correlation Heatmap"):
            with st.spinner("Generating correlation heatmap..."):
                plt = correlation_heatmap(df_encoded.select_dtypes(include=['number']))
                st.pyplot(plt, use_container_width=True)
                plt.close()
    
    with eda_col2:
        if st.button("📊 Target Distribution"):
            with st.spinner("Generating target distribution..."):
                plt = plot_target_distribution(df_encoded)
                st.pyplot(plt, use_container_width=True)
                plt.close()
    
    with eda_col3:
        numeric_cols = current_df.select_dtypes(include=['number']).columns.tolist()
        if len(numeric_cols) > 1:
            if st.button("🔗 Feature Pairplot"):
                with st.spinner("Generating pairplot..."):
                    pairplot = create_pairplot(df_encoded)
                    st.pyplot(pairplot.fig, use_container_width=True)
                    plt.close()
    
    # Individual feature analysis
    st.subheader("🔍 Individual Feature Analysis")
    
    numeric_cols = current_df.select_dtypes(include=['number']).columns.tolist()
    if numeric_cols:
        selected_feature = st.selectbox("Select feature to analyze:", numeric_cols, index=0)
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            if st.button(f"📈 {selected_feature} Distribution"):
                with st.spinner("Generating distribution plot..."):
                    plt = plot_distribution(current_df, selected_feature)
                    st.pyplot(plt, use_container_width=True)
                    plt.close()
        
        with viz_col2:
            if st.button(f"📊 {selected_feature} by Target"):
                with st.spinner("Generating boxplot..."):
                    plt = boxplot_by_target(current_df, selected_feature)
                    st.pyplot(plt, use_container_width=True)
                    plt.close()
    
    # Machine Learning Section
    st.markdown('<h2 class="section-header">🤖 Machine Learning Model</h2>', unsafe_allow_html=True)
    
    # Model options
    model_col1, model_col2 = st.columns(2)
    
    with model_col1:
        hyperparameter_tuning = st.checkbox("🔍 Enable Hyperparameter Tuning", 
                                          value=False, 
                                          help="Perform grid search for optimal parameters (slower)")
    
    with model_col2:
        st.info("💡 Model: Random Forest Classifier")
    
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training Random Forest model..."):
            results = train_random_forest(df_encoded, config.OUTPUT_PATH, hyperparameter_tuning)
            st.session_state.model_results = results
        
        # Display results
        st.success(f"🎉 Model trained successfully!")
        
        # Performance metrics
        st.subheader("📈 Model Performance")
        
        perf_col1, perf_col2, perf_col3, perf_col4 = st.columns(4)
        with perf_col1:
            st.metric("🎯 Test Accuracy", f"{results['accuracy']*100:.2f}%")
        with perf_col2:
            cv_val = results['cv_accuracy_mean']
            st.metric("🔄 CV Accuracy", f"{cv_val*100:.2f}%" if not np.isnan(cv_val) else "N/A")
        with perf_col3:
            cv_std = results['cv_accuracy_std']
            st.metric("📊 CV Std Dev", f"±{cv_std*100:.2f}%" if not np.isnan(cv_std) else "N/A")
        with perf_col4:
            if results['additional_metrics']:
                for metric, value in results['additional_metrics'].items():
                    st.metric(metric.upper(), f"{value:.4f}")
        
        # Classification report
        st.subheader("📋 Classification Report")
        report_df = pd.DataFrame(results['classification_report']).transpose()
        st.dataframe(report_df.style.format("{:.3f}"), use_container_width=True)
        
        # Feature importance
        st.subheader("🔝 Feature Importance")
        
        # Plot
        plt = create_feature_importance_plot(results['feature_importance'])
        st.pyplot(plt, use_container_width=True)
        plt.close()
        
        # Table
        st.dataframe(results['feature_importance'].head(15), use_container_width=True)
        
        # Confusion matrix
        st.subheader("🎯 Confusion Matrix")
        class_names = [str(cls) for cls in results['model'].classes_]
        plt = create_confusion_matrix_plot(results['confusion_matrix'], class_names)
        st.pyplot(plt, use_container_width=True)
        plt.close()
        
        # Download options
        st.subheader("💾 Download Results")
        
        # Generate comprehensive report
        report_text = create_model_performance_report(results)
        
        download_col1, download_col2, download_col3 = st.columns(3)
        
        with download_col1:
            st.download_button(
                "📄 Download Report",
                data=report_text,
                file_name="model_report.txt",
                mime="text/plain"
            )
        
        with download_col2:
            csv_data = results['feature_importance'].to_csv(index=False)
            st.download_button(
                "📊 Download Feature Importance",
                data=csv_data,
                file_name="feature_importance.csv",
                mime="text/csv"
            )
        
        with download_col3:
            # Provide model info for download
            model_info = f"Model saved at: {results['model_path']}"
            st.info(f"💾 Model saved: `{results['model_path']}`")
        st.subheader("🧪 Inference on New Samples")
        new_samples_file = st.file_uploader("Upload new samples CSV (same features as training)", type=["csv"], key="infer_upload")
        if new_samples_file is not None:
            if st.button("Run Inference on New Samples"):
                try:
                    ns = pd.read_csv(new_samples_file)
                    train_cols = results['feature_names']
                    ns_processed = pd.get_dummies(ns, drop_first=False)
                    ns_processed = ns_processed.reindex(columns=train_cols, fill_value=0)
                    preds = predict_with_model(results['model_path'], ns_processed)
                    pred_vals = preds['predictions']
                    if st.session_state.label_encoder is not None:
                        pred_vals = st.session_state.label_encoder.inverse_transform(pred_vals)
                    out_df = ns.copy()
                    out_df['prediction'] = pred_vals
                    if preds['probabilities'] is not None:
                        prob_df = pd.DataFrame(preds['probabilities'], columns=[f"prob_{c}" for c in preds['classes']])
                        out_df = pd.concat([out_df, prob_df], axis=1)
                    st.dataframe(out_df.head(20), use_container_width=True)
                    st.download_button("Download Predictions", data=out_df.to_csv(index=False), file_name="predictions.csv", mime="text/csv")
                except Exception as e:
                    st.error(f"Inference failed: {e}")
    
    # Show previous model results if available
    elif st.session_state.model_results is not None:
        st.info("ℹ️ Model already trained. Scroll down to see results or retrain with different settings.")
        
        # Quick summary of previous results
        results = st.session_state.model_results
        st.subheader("📊 Previous Model Results")
        
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        with summary_col1:
            st.metric("🎯 Accuracy", f"{results['accuracy']*100:.2f}%")
        with summary_col2:
            cv_val = results['cv_accuracy_mean']
            st.metric("🔄 CV Accuracy", f"{cv_val*100:.2f}%" if not np.isnan(cv_val) else "N/A")
        with summary_col3:
            st.metric("🔝 Top Feature", results['feature_importance'].iloc[0]['feature'])

else:
    # Initial welcome message
    st.markdown("""
    <div class="warning-box">
        <h3>👋 Welcome to Biomarker Health Explorer!</h3>
        <p>To get started:</p>
        <ol>
            <li>Upload your CSV file using the sidebar, or</li>
            <li>Enable "Use sample dataset" and add your biomarkers.csv to the data folder</li>
            <li>Click "Load Data" to begin analysis</li>
        </ol>
        <p><strong>Expected format:</strong> CSV file with biomarker features and the last column as the health group/target.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Sample data structure info
    st.markdown("---")
    st.subheader("📋 Expected Data Structure")
    
    sample_data = pd.DataFrame({
        'Biomarker1': [12.5, 15.2, 8.7, 11.3, 14.8],
        'Biomarker2': [0.85, 0.92, 0.78, 0.88, 0.95],
        'Biomarker3': [120, 135, 95, 110, 128],
        'HealthGroup': ['A', 'B', 'A', 'C', 'B']
    })
    
    st.write("Your CSV should look like this:")
    st.dataframe(sample_data, use_container_width=True)
    
    st.info("💡 **Tip**: The last column is automatically detected as the target variable for classification.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; margin-top: 2rem;'>
    <p>🔬 Biomarker Health Explorer | Built with Streamlit | 🤖 Machine Learning Powered</p>
</div>
""", unsafe_allow_html=True)
