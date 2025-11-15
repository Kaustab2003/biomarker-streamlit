import pandas as pd
import numpy as np


def clean_dataset(df):
    """Enhanced data cleaning with comprehensive logging."""
    print("🧹 Starting data cleaning pipeline...")
    
    # Create a copy to avoid modifying original
    df = df.copy()
    initial_shape = df.shape
    
    # 1. Remove exact duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    
    print(f"Removed {duplicates_removed} duplicate rows")
    
    # 2. Handle missing values in numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns
    missing_before = df[numeric_cols].isnull().sum().sum()
    
    # Fill numeric missing values with median (more robust than mean)
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Filled {df[col].isnull().sum()} missing values in {col} with median ({median_val:.2f})")
    
    missing_after = df[numeric_cols].isnull().sum().sum()
    print(f"Filled {missing_before - missing_after} missing numeric values")
    
    # 3. Handle categorical missing values (if any)
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(mode_val)
            print(f"Filled missing values in {col} with mode: {mode_val}")
    
    # 4. Handle target column specifically
    target = df.columns[-1]
    target_missing = df[target].isnull().sum()
    if target_missing > 0:
        print(f"Warning: Removing {target_missing} rows with missing target values")
        df = df.dropna(subset=[target])
    
    # 5. Remove outliers using IQR method for numeric columns (optional, conservative)
    outlier_counts = {}
    for col in numeric_cols:
        if col != target:  # Don't remove outliers from target
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            if outliers > 0:
                outlier_counts[col] = outliers
                # Cap outliers instead of removing (winsorization)
                df[col] = df[col].clip(lower_bound, upper_bound)
    
    if outlier_counts:
        print(f"Capped outliers in {len(outlier_counts)} columns: {outlier_counts}")
    
    # 6. Final validation
    final_shape = df.shape
    
    print("✅ Data cleaning completed!")
    print(f"Initial shape: {initial_shape}")
    print(f"Final shape: {final_shape}")
    print(f"Net change: {final_shape[0] - initial_shape[0]} rows")
    print(f"Missing values remaining: {df.isnull().sum().sum()}")
    
    # Data quality report
    print("\n📊 Data Quality Summary:")
    print(f"- Numeric columns: {len(numeric_cols)}")
    print(f"- Categorical columns: {len(categorical_cols)}")
    print(f"- Target column: {target}")
    print(f"- Target classes: {df[target].nunique()}")
    print(f"- Target distribution: {df[target].value_counts().to_dict()}")
    
    return df


def get_data_quality_report(df):
    """Generate a detailed data quality report."""
    report = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().to_dict(),
        'data_types': df.dtypes.to_dict(),
        'duplicates': df.duplicated().sum(),
        'memory_usage': df.memory_usage(deep=True).sum(),
        'numeric_summary': df.describe().to_dict() if len(df.select_dtypes(include=['number']).columns) > 0 else {}
    }
    
    return report
