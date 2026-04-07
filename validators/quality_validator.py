"""
Data quality validator.
Detects missing values, outliers, class imbalance, duplicates using rule-based methods.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
import json
from pathlib import Path
import time

from schemas.validation_result import ValidationIssue, ValidationResult, SeverityLevel, IssueCategory
from config.settings import (
    PROJECT_ROOT,
    MISSING_VALUE_THRESHOLD,
    CLASS_IMBALANCE_RATIO,
    OUTLIER_IQR_MULTIPLIER,
    HIGH_CARDINALITY_THRESHOLD
)


class QualityValidator:
    """Validate data quality using rule-based checks."""
    
    def __init__(self):
        """Initialize quality validator with rules from config."""
        rules_path = PROJECT_ROOT / "config" / "validation_rules.json"
        with open(rules_path, 'r') as f:
            self.rules = json.load(f)['data_quality_rules']
    
    def validate(self, df: pd.DataFrame, target_column: str = None, 
                 metadata: Dict[str, Any] = None) -> ValidationResult:
        """
        Validate data quality.
        
        Args:
            df: Pandas DataFrame
            target_column: Name of target column (if classification)
            metadata: Optional metadata dict
        
        Returns:
            ValidationResult with detected issues
        """
        start_time = time.time()
        issues = []
        
        # Check missing values
        issues.extend(self._check_missing_values(df))
        
        # Check duplicate rows
        issues.extend(self._check_duplicates(df))
        
        # Check for constant columns
        issues.extend(self._check_constant_columns(df))
        
        # Check high cardinality
        issues.extend(self._check_high_cardinality(df))
        
        # Check outliers in numeric columns
        issues.extend(self._check_outliers(df))
        
        # Check class imbalance (if target provided)
        if target_column and target_column in df.columns:
            issues.extend(self._check_class_imbalance(df, target_column))
        
        execution_time = (time.time() - start_time) * 1000
        
        # Determine overall status
        status = "pass"
        if any(issue.severity >= 80 for issue in issues):
            status = "fail"
        elif any(issue.severity >= 40 for issue in issues):
            status = "warning"
        
        return ValidationResult(
            validator_name="QualityValidator",
            status=status,
            issues=issues,
            metadata=metadata or {},
            execution_time_ms=execution_time
        )
    
    def _check_missing_values(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """Check for missing values exceeding threshold."""
        issues = []
        threshold = self.rules['missing_values']['threshold']
        
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = missing_count / len(df)
            
            if missing_pct > threshold:
                # Calculate severity
                severity = min(int(missing_pct * 100), 100)
                
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=severity,
                    message=f"Column '{col}' has {missing_pct:.1%} missing values",
                    affected_component=col,
                    rule_violated="missing_values_threshold",
                    detected_value=f"{missing_pct:.1%}",
                    expected_value=f"<{threshold:.1%}",
                    recommendation=f"Impute missing values or remove column if >50% missing"
                ))
        
        return issues
    
    def _check_duplicates(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """Check for duplicate rows."""
        issues = []
        
        duplicate_count = df.duplicated().sum()
        duplicate_pct = duplicate_count / len(df)
        
        if duplicate_pct > self.rules['duplicate_rows']['threshold']:
            severity = min(int(duplicate_pct * 80), 100)
            
            issues.append(self._create_issue(
                category=IssueCategory.DATA_QUALITY,
                severity=severity,
                message=f"Dataset contains {duplicate_count} duplicate rows ({duplicate_pct:.1%})",
                affected_component="dataset",
                rule_violated="duplicate_rows_threshold",
                detected_value=f"{duplicate_count} rows",
                recommendation="Remove duplicate rows before training"
            ))
        
        return issues
    
    def _check_constant_columns(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """Check for columns with only one unique value."""
        issues = []
        severity = self.rules['constant_columns']['severity']
        
        for col in df.columns:
            if df[col].nunique() == 1:
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=severity,
                    message=f"Column '{col}' has only one unique value",
                    affected_component=col,
                    rule_violated="constant_columns",
                    detected_value="1 unique value",
                    recommendation="Remove this column as it provides no information"
                ))
        
        return issues
    
    def _check_high_cardinality(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """Check for categorical columns with high cardinality."""
        issues = []
        threshold = self.rules['high_cardinality']['threshold']
        severity = self.rules['high_cardinality']['severity']
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            unique_count = df[col].nunique()
            
            if unique_count > threshold:
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=severity,
                    message=f"Column '{col}' has {unique_count} unique values (high cardinality)",
                    affected_component=col,
                    rule_violated="high_cardinality_threshold",
                    detected_value=f"{unique_count} unique values",
                    expected_value=f"<{threshold}",
                    recommendation="Consider feature hashing, embeddings, or grouping rare categories"
                ))
        
        return issues
    
    def _check_outliers(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """Detect outliers using IQR method."""
        issues = []
        iqr_multiplier = self.rules['outliers']['iqr_multiplier']
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - iqr_multiplier * IQR
            upper_bound = Q3 + iqr_multiplier * IQR
            
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            outlier_pct = outliers / len(df)
            
            if outlier_pct > 0.05:  # Flag if >5% outliers
                severity = min(int(outlier_pct * 200), 70)
                
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=severity,
                    message=f"Column '{col}' has {outliers} outliers ({outlier_pct:.1%})",
                    affected_component=col,
                    rule_violated="outlier_detection_iqr",
                    detected_value=f"{outliers} outliers",
                    recommendation="Consider outlier treatment (capping, transformation, or removal)"
                ))
        
        return issues
    
    def _check_class_imbalance(self, df: pd.DataFrame, target_column: str) -> List[ValidationIssue]:
        """Check for class imbalance in target column."""
        issues = []
        min_ratio = self.rules['class_imbalance']['min_ratio']
        
        value_counts = df[target_column].value_counts()
        min_class_pct = value_counts.min() / len(df)
        
        if min_class_pct < min_ratio:
            # Calculate severity
            severity = min(int((min_ratio - min_class_pct) * 800), 100)
            
            issues.append(self._create_issue(
                category=IssueCategory.DATA_QUALITY,
                severity=severity,
                message=f"Severe class imbalance detected. Minority class: {min_class_pct:.1%}",
                affected_component=target_column,
                rule_violated="class_imbalance_threshold",
                detected_value=f"{min_class_pct:.1%}",
                expected_value=f">={min_ratio:.1%}",
                recommendation="Use class weights, SMOTE, or other balancing techniques"
            ))
        
        return issues
    
    def _create_issue(
        self,
        category: IssueCategory,
        severity: int,
        message: str,
        affected_component: str,
        rule_violated: str,
        detected_value: Any = None,
        expected_value: Any = None,
        recommendation: str = None
    ) -> ValidationIssue:
        """Create a ValidationIssue object."""
        import uuid
        
        severity_level = self._get_severity_level(severity)
        
        return ValidationIssue(
            issue_id=str(uuid.uuid4())[:8],
            category=category,
            severity=severity,
            severity_level=severity_level,
            message=message,
            affected_component=affected_component,
            rule_violated=rule_violated,
            detected_value=detected_value,
            expected_value=expected_value,
            recommendation=recommendation
        )
    
    def _get_severity_level(self, severity: int) -> SeverityLevel:
        """Convert numeric severity to SeverityLevel enum."""
        if severity >= 80:
            return SeverityLevel.CRITICAL
        elif severity >= 60:
            return SeverityLevel.HIGH
        elif severity >= 40:
            return SeverityLevel.MEDIUM
        elif severity >= 20:
            return SeverityLevel.LOW
        else:
            return SeverityLevel.INFO
