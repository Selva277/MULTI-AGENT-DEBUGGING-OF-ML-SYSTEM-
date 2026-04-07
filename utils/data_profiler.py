"""
Data profiler for generating statistical summaries.
Used for Mode B (pre-computed metadata upload).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
from pathlib import Path
import json


class DataProfiler:
    """Generate comprehensive data profiles for large datasets."""
    
    def __init__(self, sample_size: int = None):
        """
        Initialize data profiler.
        
        Args:
            sample_size: Number of rows to sample (None = use all data)
        """
        self.sample_size = sample_size
    
    def profile_dataset(self, df: pd.DataFrame, target_column: str = None) -> Dict[str, Any]:
        """
        Generate comprehensive profile of dataset.
        
        Args:
            df: Pandas DataFrame
            target_column: Name of target column (optional)
        
        Returns:
            Dictionary containing all statistics and metadata
        """
        profile = {
            'row_count': len(df),
            'column_count': len(df.columns),
            'column_names': df.columns.tolist(),
            'column_types': df.dtypes.astype(str).to_dict(),
            'target_column': target_column,
            'sample_size': len(df),
            'was_sampled': False
        }
        
        # Sample if needed
        if self.sample_size and len(df) > self.sample_size:
            df = df.sample(n=self.sample_size, random_state=42)
            profile['sample_size'] = self.sample_size
            profile['was_sampled'] = True
        
        # Missing value counts
        profile['missing_counts'] = df.isnull().sum().to_dict()
        profile['missing_percentages'] = (df.isnull().sum() / len(df)).to_dict()
        
        # Unique value counts
        profile['unique_counts'] = df.nunique().to_dict()
        
        # Identify column types
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        
        profile['numeric_columns'] = numeric_cols
        profile['categorical_columns'] = categorical_cols
        profile['datetime_columns'] = datetime_cols
        
        # Numeric column statistics
        profile['numeric_statistics'] = {}
        for col in numeric_cols:
            profile['numeric_statistics'][col] = {
                'mean': float(df[col].mean()),
                'std': float(df[col].std()),
                'min': float(df[col].min()),
                'max': float(df[col].max()),
                'median': float(df[col].median()),
                'q25': float(df[col].quantile(0.25)),
                'q75': float(df[col].quantile(0.75)),
                'iqr': float(df[col].quantile(0.75) - df[col].quantile(0.25)),
                'skew': float(df[col].skew()),
                'kurtosis': float(df[col].kurtosis())
            }
        
        # Categorical column statistics
        profile['categorical_statistics'] = {}
        for col in categorical_cols:
            value_counts = df[col].value_counts()
            profile['categorical_statistics'][col] = {
                'unique_count': int(df[col].nunique()),
                'most_common': value_counts.head(10).to_dict(),
                'least_common': value_counts.tail(10).to_dict()
            }
        
        # Duplicate rows
        profile['duplicate_rows'] = int(df.duplicated().sum())
        profile['duplicate_percentage'] = float(df.duplicated().sum() / len(df))
        
        # Target column statistics (if provided)
        if target_column and target_column in df.columns:
            profile['target_statistics'] = self._profile_target(df[target_column])
        
        # Correlation matrix for numeric columns (if target is numeric)
        if target_column and target_column in numeric_cols and len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            profile['correlation_with_target'] = corr_matrix[target_column].to_dict()
        
        # Feature columns (all except target)
        if target_column:
            profile['feature_columns'] = [col for col in df.columns if col != target_column]
        else:
            profile['feature_columns'] = df.columns.tolist()
        
        return profile
    
    def _profile_target(self, target_series: pd.Series) -> Dict[str, Any]:
        """
        Profile target column specifically.
        
        Args:
            target_series: Pandas Series of target column
        
        Returns:
            Dictionary of target statistics
        """
        stats = {
            'dtype': str(target_series.dtype),
            'unique_count': int(target_series.nunique()),
            'missing_count': int(target_series.isnull().sum()),
            'missing_percentage': float(target_series.isnull().sum() / len(target_series))
        }
        
        # Check if classification or regression
        if target_series.dtype in ['object', 'category'] or target_series.nunique() < 20:
            # Classification
            stats['task_type'] = 'classification'
            value_counts = target_series.value_counts()
            stats['class_distribution'] = value_counts.to_dict()
            stats['class_percentages'] = (value_counts / len(target_series)).to_dict()
            
            # Check for imbalance
            min_class_pct = (value_counts.min() / len(target_series))
            stats['is_imbalanced'] = min_class_pct < 0.1
            stats['min_class_percentage'] = float(min_class_pct)
            
        else:
            # Regression
            stats['task_type'] = 'regression'
            stats['mean'] = float(target_series.mean())
            stats['std'] = float(target_series.std())
            stats['min'] = float(target_series.min())
            stats['max'] = float(target_series.max())
        
        return stats
    
    def save_profile(self, profile: Dict[str, Any], output_path: Path):
        """
        Save profile to JSON file.
        
        Args:
            profile: Profile dictionary
            output_path: Path to save JSON file
        """
        with open(output_path, 'w') as f:
            json.dump(profile, f, indent=2, default=str)
    
    def load_profile(self, profile_path: Path) -> Dict[str, Any]:
        """
        Load profile from JSON file.
        
        Args:
            profile_path: Path to JSON file
        
        Returns:
            Profile dictionary
        """
        with open(profile_path, 'r') as f:
            return json.load(f)
