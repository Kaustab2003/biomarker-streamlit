# 🔬 Biomarker Analysis & Health Group — Streamlit Web App

An interactive Streamlit web application for comprehensive biomarker data analysis, visualization, and machine learning classification. Upload your biomarker dataset or use the sample data to explore patterns, train models, and generate detailed reports.
link - https://biomarker-app-8knmzigethcrkjnd9ybd97.streamlit.app/

## ✨ Features

### 📊 **Data Management**
- **Upload Support**: Drag & drop your CSV files directly
- **Sample Dataset**: Built-in sample data for quick testing
- **Data Validation**: Automatic validation of dataset structure
- **Flexible Target Detection**: Automatically identifies the target column (last column)

### 🧹 **Advanced Data Cleaning**
- **Duplicate Removal**: Automatic detection and removal of duplicate rows
- **Missing Value Handling**: Smart imputation using median for numeric, mode for categorical
- **Outlier Detection**: Conservative outlier capping using IQR method
- **Quality Reporting**: Detailed data quality metrics and summaries

### 📈 **Comprehensive EDA**
- **Correlation Heatmap**: Interactive correlation analysis with annotations
- **Distribution Plots**: Enhanced histograms with KDE and statistics
- **Boxplots**: Grouped boxplots by target categories
- **Pair Plots**: Multi-feature relationship visualization
- **Target Distribution**: Class balance analysis

### 🤖 **Machine Learning**
- **Random Forest Classifier**: Industry-standard classification algorithm
- **Hyperparameter Tuning**: Optional grid search for optimal parameters
- **Cross-Validation**: Robust 5-fold cross-validation
- **Performance Metrics**: Accuracy, precision, recall, F1-score, ROC-AUC
- **Feature Importance**: Detailed importance ranking with visualizations
- **Model Persistence**: Automatic model saving with joblib

### 📋 **Reporting & Export**
- **Classification Reports**: Detailed performance metrics per class
- **Confusion Matrix**: Visual confusion matrix analysis
- **Feature Rankings**: CSV export of feature importance
- **Text Reports**: Comprehensive analysis summaries
- **Download Options**: One-click download of all results

## 📁 Project Structure

```
biomarker-streamlit/
├── data/
│   └── patient_lab_results.csv  # Sample dataset (optional)
├── output/                     # Generated plots & model files
├── src/
│   ├── config.py               # Configuration and paths
│   ├── load_data.py            # Data loading with validation
│   ├── clean_data.py           # Advanced data cleaning
│   ├── eda.py                  # Enhanced visualizations
│   ├── model.py                # ML training and evaluation
│   └── app.py                  # Streamlit web application
├── requirements.txt            # Python dependencies
└── README.md                  # This file
```

## 🚀 Quick Start

### 1. **Clone/Download the Project**
```bash
# If using git
git clone <repository-url>
cd biomarker-streamlit

# Or download and extract the ZIP file
```

### 2. **Create Virtual Environment**
```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Mac/Linux)
source .venv/bin/activate
```

### 3. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 4. **Run the Streamlit App**
```bash
streamlit run src/app.py
```

### 5. **Open in Browser**
Navigate to `http://localhost:8501` (or the URL shown in terminal)

## 📊 Data Format Requirements

### Expected CSV Structure
```csv
Biomarker1,Biomarker2,Biomarker3,HealthGroup
12.5,0.85,120,Group_A
15.2,0.92,135,Group_B
8.7,0.78,95,Group_A
...
```

### Requirements
- **Format**: CSV file
- **Target Column**: Must be the **last column** in the dataset
- **Features**: At least 1 feature column
- **Classes**: At least 2 unique target values for classification
- **Data Types**: Numeric features, categorical/numeric target

## 🎯 How to Use

### **Step 1: Load Data**
1. **Upload**: Click "Upload your CSV file" in the sidebar
2. **Or Use Sample**: Enable "Use sample dataset" (uses `data/patient_lab_results.csv`)
3. **Click**: "Load Data" button

### **Step 2: Explore Data**
- **Overview**: View basic metrics and data preview
- **Column Details**: Examine data types and missing values
- **Cleaning**: Run the automated cleaning pipeline

### **Step 3: Visualize**
- **Correlation**: Generate correlation heatmap
- **Distributions**: View feature distributions
- **Boxplots**: Compare features across health groups
- **Pair Plots**: Explore feature relationships

### **Step 4: Train Model**
1. **Configure**: Enable hyperparameter tuning (optional)
2. **Train**: Click "Train Model"
3. **Evaluate**: Review performance metrics and visualizations
4. **Download**: Export reports and results

## 🔧 Advanced Features

### **Hyperparameter Tuning**
- **Grid Search**: Automatically finds optimal parameters
- **Parameters Tuned**: n_estimators, max_depth, min_samples_split, min_samples_leaf
- **Cross-Validation**: 5-fold CV for robust evaluation

### **Model Persistence**
- **Auto-Save**: Models saved to `output/rf_model.joblib`
- **Feature Importance**: Saved as `output/feature_importance.csv`
- **Summary Report**: JSON summary with all metrics

### **Data Quality Metrics**
- **Missing Values**: Before/after cleaning comparison
- **Duplicates**: Automatic detection and removal
- **Outliers**: Conservative capping using IQR method
- **Memory Usage**: Dataset memory footprint analysis

## 📈 Output Files Generated

### **Visualizations**
- `correlation_heatmap.png` - Feature correlation matrix
- `distribution_*.png` - Individual feature distributions
- `boxplot_*.png` - Feature comparisons by target
- `pairplot.png` - Multi-feature relationships
- `target_distribution.png` - Class balance analysis
- `feature_importance.png` - Feature importance visualization
- `confusion_matrix.png` - Model performance visualization

### **Model Files**
- `rf_model.joblib` - Trained Random Forest model
- `feature_importance.csv` - Feature importance rankings
- `model_summary.json` - Complete model metrics summary

### **Reports**
- `model_report.txt` - Comprehensive analysis report
- Classification report with precision, recall, F1-score
- Cross-validation results and confidence intervals

## 🛠️ Technical Details

### **Dependencies**
- **Streamlit**: Web application framework
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Machine learning algorithms
- **Matplotlib/Seaborn**: Data visualization
- **Joblib**: Model serialization
- **Plotly**: Interactive visualizations

### **Algorithm Details**
- **Random Forest**: Ensemble learning with 200 trees (default)
- **Validation**: Stratified 5-fold cross-validation
- **Metrics**: Accuracy, precision, recall, F1-score, ROC-AUC (binary)
- **Feature Selection**: Based on importance scores

### **Performance Optimizations**
- **Memory Efficient**: Streaming data processing
- **Fast Training**: Parallel processing with n_jobs=-1
- **Smart Caching**: Session state management
- **Responsive UI**: Async operations with spinners

## 🎨 UI Features

### **Interactive Elements**
- **Drag & Drop**: File upload interface
- **Progress Indicators**: Real-time operation feedback
- **Expandable Sections**: Collapsible content areas
- **Responsive Layout**: Wide-screen optimization
- **Custom Styling**: Professional CSS styling

### **Data Display**
- **Metrics Cards**: Key performance indicators
- **Data Tables**: Sortable, scrollable dataframes
- **Visual Charts**: High-quality matplotlib plots
- **Color Coding**: Intuitive category visualization

## 🔍 Troubleshooting

### **Common Issues**

#### **Data Loading Errors**
- **Check Format**: Ensure CSV format with proper headers
- **Target Column**: Verify target is the last column
- **File Path**: For sample data, ensure `data/biomarkers.csv` exists

#### **Memory Issues**
- **Large Datasets**: Consider sampling for initial exploration
- **Virtual Memory**: Ensure sufficient RAM available
- **Browser Cache**: Clear cache if UI becomes slow

#### **Model Training Issues**
- **Class Imbalance**: Check target distribution
- **Insufficient Data**: Minimum 10 samples per class recommended
- **Feature Quality**: Remove constant or near-constant features

### **Performance Tips**
- **Sample First**: Test with subset of data
- **Disable Tuning**: Use default parameters for faster training
- **Clear Cache**: Restart app if memory issues occur

## 🚀 Future Enhancements

### **Planned Features**
- **Model Selection**: Support for multiple algorithms (SVM, XGBoost, Neural Networks)
- **Advanced Tuning**: Bayesian optimization for hyperparameters
- **PDF Reports**: Automated PDF report generation
- **User Authentication**: Multi-user support with saved projects
- **API Integration**: REST API for programmatic access
- **Docker Support**: Containerized deployment
- **Cloud Deployment**: One-click cloud hosting

### **Advanced Analytics**
- **Time Series**: Temporal biomarker analysis
- **Clustering**: Unsupervised pattern discovery
- **Anomaly Detection**: Outlier identification algorithms
- **Feature Engineering**: Automated feature creation
- **Model Explainability**: SHAP values for model interpretation

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request or open an issue for:

- **Bug Reports**: Issues with functionality
- **Feature Requests**: New capabilities
- **Documentation**: Improvements to README or code comments
- **Performance**: Optimization suggestions

## 📞 Support

For questions, issues, or feature requests:

1. **Check Issues**: Look for existing GitHub issues
2. **Documentation**: Review this README thoroughly
3. **Examples**: Try with the sample dataset first
4. **Community**: Post questions in discussions

---

## 🎉 Ready to Explore!

**Your enhanced biomarker analysis web app is ready!**

1. **Install**: `pip install -r requirements.txt`
2. **Run**: `streamlit run src/app.py`
3. **Analyze**: Upload your data and start exploring!

**Built with ❤️ using Streamlit, Scikit-learn, and modern data science tools.**
