import pandas as pd
from io import StringIO


def load_from_path(path):
    """Load dataset from file path with error handling."""
    try:
        df = pd.read_csv(path)
        print(f"Successfully loaded dataset from {path}")
        print(f"Shape: {df.shape}")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {path}")
    except Exception as e:
        raise Exception(f"Error loading dataset: {e}")


def load_from_upload(uploaded_file):
    """Load dataset from Streamlit uploaded file."""
    try:
        stringio = StringIO(uploaded_file.getvalue().decode("utf-8"))
        df = pd.read_csv(stringio)
        print(f"Successfully loaded uploaded dataset")
        print(f"Shape: {df.shape}")
        return df
    except Exception as e:
        raise Exception(f"Error reading uploaded file: {e}")


def validate_dataset(df):
    """Validate that dataset has required structure."""
    if df.empty:
        raise ValueError("Dataset is empty")
    
    if len(df.columns) < 2:
        raise ValueError("Dataset must have at least 2 columns (features + target)")
    
    # Check if last column has sufficient variation for classification
    target = df.columns[-1]
    unique_targets = df[target].nunique()
    
    if unique_targets < 2:
        raise ValueError(f"Target column '{target}' must have at least 2 unique values for classification")
    
    print(f"Dataset validation passed:")
    print(f"- Features: {len(df.columns) - 1}")
    print(f"- Target classes: {unique_targets}")
    print(f"- Samples: {len(df)}")
    
    return True
