import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def correlation_heatmap(df, figsize=(12, 10)):
    """Enhanced correlation heatmap with better styling."""
    plt.figure(figsize=figsize)
    
    # Calculate correlation matrix
    numeric_df = df.select_dtypes(include=['number'])
    corr_matrix = numeric_df.corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    # Create heatmap
    sns.heatmap(corr_matrix, 
                annot=True, 
                fmt=".2f", 
                cmap='RdBu_r',
                center=0,
                square=True,
                mask=mask,
                cbar_kws={"shrink": 0.8})
    
    plt.title("Feature Correlation Heatmap", fontsize=16, pad=20)
    plt.tight_layout()
    return plt


def plot_distribution(df, column, figsize=(10, 6)):
    """Enhanced distribution plot with KDE and statistics."""
    plt.figure(figsize=figsize)
    
    # Create subplot for better layout
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, gridspec_kw={'height_ratios': [3, 1]})
    
    # Main distribution plot
    sns.histplot(data=df, x=column, kde=True, ax=ax1, alpha=0.7)
    ax1.set_title(f"Distribution of {column}", fontsize=14)
    ax1.set_xlabel(column, fontsize=12)
    ax1.set_ylabel("Count", fontsize=12)
    
    # Add statistics text box
    stats_text = f"Mean: {df[column].mean():.2f}\n"
    stats_text += f"Std: {df[column].std():.2f}\n"
    stats_text += f"Min: {df[column].min():.2f}\n"
    stats_text += f"Max: {df[column].max():.2f}\n"
    stats_text += f"Median: {df[column].median():.2f}"
    
    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Box plot below
    sns.boxplot(x=df[column], ax=ax2, color='lightblue')
    ax2.set_xlabel(column, fontsize=12)
    ax2.set_title(f"Box Plot of {column}", fontsize=12)
    
    plt.tight_layout()
    return plt


def boxplot_by_target(df, column, figsize=(10, 6)):
    """Enhanced boxplot with target grouping and statistical annotations."""
    plt.figure(figsize=figsize)
    
    target = df.columns[-1]
    
    # Create boxplot
    ax = sns.boxplot(x=target, y=column, data=df, palette='Set2')
    
    # Add swarmplot for actual data points (if not too many)
    if len(df) <= 1000:
        sns.swarmplot(x=target, y=column, data=df, color='black', alpha=0.3, size=3)
    
    plt.title(f"{column} by {target}", fontsize=14)
    plt.xlabel(target, fontsize=12)
    plt.ylabel(column, fontsize=12)
    
    # Rotate x-axis labels if needed
    if df[target].nunique() > 5:
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    return plt


def create_pairplot(df, max_features=6):
    """Create pairplot for top correlated features."""
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    target = df.columns[-1]
    
    # Remove target from features for pairplot
    if target in numeric_cols:
        numeric_cols.remove(target)
    
    # Select top features based on correlation with target
    if len(numeric_cols) > max_features:
        correlations = df[numeric_cols].corrwith(df[target]).abs().sort_values(ascending=False)
        top_features = correlations.head(max_features).index.tolist()
    else:
        top_features = numeric_cols
    
    # Add target back
    plot_cols = top_features + [target]
    
    # Create pairplot
    g = sns.pairplot(df[plot_cols], hue=target, diag_kind='hist', palette='Set2')
    g.fig.suptitle("Pair Plot of Top Features", y=1.02)
    
    return g


def encode_target_if_needed(df):
    """Convert non-numeric target to numeric labels for modeling."""
    df_encoded = df.copy()
    target = df.columns[-1]
    
    if df[target].dtype == 'object' or df[target].dtype.name == 'category':
        le = LabelEncoder()
        df_encoded[target] = le.fit_transform(df[target])
        print(f"Encoded target '{target}' with labels: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        return df_encoded, le
    else:
        print(f"Target '{target}' is already numeric")
        return df_encoded, None


def create_feature_importance_plot(feature_importance_df, top_n=15, figsize=(12, 8)):
    """Create enhanced feature importance plot."""
    plt.figure(figsize=figsize)
    
    # Get top features
    top_features = feature_importance_df.head(top_n)
    
    # Create horizontal bar plot
    bars = plt.barh(range(len(top_features)), top_features['importance'], 
                    color=plt.cm.viridis(np.linspace(0, 1, len(top_features))))
    
    # Customize plot
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance Score', fontsize=12)
    plt.title(f'Top {top_n} Feature Importance', fontsize=14)
    plt.gca().invert_yaxis()  # Highest importance at top
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    return plt


def create_confusion_matrix_plot(cm, class_names=None, figsize=(8, 6)):
    """Create enhanced confusion matrix visualization."""
    plt.figure(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                square=True, cbar_kws={'shrink': 0.8})
    
    plt.title('Confusion Matrix', fontsize=14)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    
    # Add summary statistics
    accuracy = np.trace(cm) / np.sum(cm)
    plt.text(0.5, -0.15, f'Accuracy: {accuracy:.3f}', 
             ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
    
    plt.tight_layout()
    return plt


def plot_target_distribution(df, figsize=(10, 6)):
    """Create target class distribution plot."""
    plt.figure(figsize=figsize)
    
    target = df.columns[-1]
    target_counts = df[target].value_counts().sort_index()
    
    # Create bar plot
    bars = plt.bar(range(len(target_counts)), target_counts.values, 
                   color=plt.cm.Set3(np.linspace(0, 1, len(target_counts))))
    
    # Customize plot
    plt.xlabel('Target Class', fontsize=12)
    plt.ylabel('Count', fontsize=12)
    plt.title('Target Class Distribution', fontsize=14)
    plt.xticks(range(len(target_counts)), [str(x) for x in target_counts.index])
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height + 0.01*max(target_counts.values),
                f'{height}', ha='center', va='bottom', fontsize=10)
    
    # Add percentage labels
    total = len(df)
    for bar in bars:
        height = bar.get_height()
        percentage = (height / total) * 100
        plt.text(bar.get_x() + bar.get_width()/2, height/2,
                 f'{percentage:.1f}%', ha='center', va='center', fontsize=9, color='white')
    
    plt.tight_layout()
    return plt
