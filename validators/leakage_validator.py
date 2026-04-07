"""
Feature leakage validator.
Implements 4 rule-based checks for detecting feature leakage.
"""

import pandas as pd
import numpy as np
import re
from typing import List, Dict, Any
import json
from pathlib import Path
import time

from schemas.validation_result import ValidationIssue, ValidationResult, SeverityLevel, IssueCategory
from config.settings import PROJECT_ROOT, CORRELATION_THRESHOLD, LEAKAGE_PATTERNS


class LeakageValidator:
    """Detect feature leakage using rule-based methods."""
    
    def __init__(self):
        """Initialize leakage validator with rules from config."""
        rules_path = PROJECT_ROOT / "config" / "validation_rules.json"
        with open(rules_path, 'r') as f:
            self.rules = json.load(f)['feature_leakage_rules']
        
        self.leakage_patterns = LEAKAGE_PATTERNS
    
    def validate(self, df: pd.DataFrame, target_column: str = None,
                 feature_columns: List[str] = None, metadata: Dict[str, Any] = None) -> ValidationResult:
        """
        Detect feature leakage using 4 rule-based checks.
        
        Args:
            df: Pandas DataFrame
            target_column: Name of target column
            feature_columns: List of feature column names
            metadata: Optional metadata dict
        
        Returns:
            ValidationResult with detected leakage issues
        """
        start_time = time.time()
        issues = []
        
        if target_column is None or target_column not in df.columns:
            return ValidationResult(
                validator_name="LeakageValidator",
                status="skipped",
                issues=[],
                metadata={"reason": "No target column specified"},
                execution_time_ms=0
            )
        
        if feature_columns is None:
            feature_columns = [col for col in df.columns if col != target_column]
        
        # CHECK 1: Target column in features (exact name match)
        issues.extend(self._check_target_in_features(target_column, feature_columns))
        
        # CHECK 2: High correlation with target
        issues.extend(self._check_high_correlation(df, target_column, feature_columns))
        
        # CHECK 3: ID columns present
        issues.extend(self._check_id_columns(feature_columns))
        
        # CHECK 4: Time leakage (future timestamps)
        issues.extend(self._check_time_leakage(df, feature_columns))
        
        execution_time = (time.time() - start_time) * 1000
        
        # Determine overall status
        status = "pass"
        if any(issue.severity >= 80 for issue in issues):
            status = "fail"
        elif any(issue.severity >= 40 for issue in issues):
            status = "warning"
        
        return ValidationResult(
            validator_name="LeakageValidator",
            status=status,
            issues=issues,
            metadata=metadata or {},
            execution_time_ms=execution_time
        )
    
    def _check_target_in_features(self, target_column: str, feature_columns: List[str]) -> List[ValidationIssue]:
        """CHECK 1: Exact name match of target in features."""
        issues = []
        
        if target_column in feature_columns:
            issues.append(self._create_issue(
                category=IssueCategory.FEATURE_LEAKAGE,
                severity=100,  # CRITICAL
                message=f"CRITICAL: Target column '{target_column}' found in feature set",
                affected_component=target_column,
                rule_violated="target_in_features",
                detected_value="present",
                expected_value="absent",
                recommendation="Remove target column from feature set immediately"
            ))
        
        return issues
    
    def _check_high_correlation(self, df: pd.DataFrame, target_column: str, 
                               feature_columns: List[str]) -> List[ValidationIssue]:
        """CHECK 2: High correlation with target (Pearson r > 0.95)."""
        issues = []
        threshold = self.rules['high_correlation']['threshold']
        
        # Only check numeric columns
        numeric_features = [col for col in feature_columns 
                           if col in df.select_dtypes(include=[np.number]).columns]
        
        if target_column not in df.select_dtypes(include=[np.number]).columns:
            return issues  # Can't compute correlation for non-numeric target
        
        for feature in numeric_features:
            try:
                correlation = df[[feature, target_column]].corr().iloc[0, 1]
                abs_corr = abs(correlation)
                
                if abs_corr > threshold:
                    severity = min(int(abs_corr * 100), 100)
                    
                    issues.append(self._create_issue(
                        category=IssueCategory.FEATURE_LEAKAGE,
                        severity=severity,
                        message=f"Feature '{feature}' has high correlation ({correlation:.3f}) with target",
                        affected_component=feature,
                        rule_violated="high_correlation_with_target",
                        detected_value=f"{abs_corr:.3f}",
                        expected_value=f"<{threshold}",
                        recommendation=f"Investigate why correlation is so high - may indicate leakage"
                    ))
            except:
                continue  # Skip if correlation can't be computed
        
        return issues
    
    def _check_id_columns(self, feature_columns: List[str]) -> List[ValidationIssue]:
        """CHECK 3: ID columns present (pattern matching)."""
        issues = []
        
        id_patterns = self.leakage_patterns['id_columns']
        customer_patterns = self.leakage_patterns['customer_patterns']
        transaction_patterns = self.leakage_patterns['transaction_patterns']
        
        all_patterns = id_patterns + customer_patterns + transaction_patterns
        
        for feature in feature_columns:
            feature_lower = feature.lower()
            
            # Check ID patterns
            for pattern in id_patterns:
                if pattern in feature_lower:
                    issues.append(self._create_issue(
                        category=IssueCategory.FEATURE_LEAKAGE,
                        severity=85,
                        message=f"Potential ID column detected: '{feature}'",
                        affected_component=feature,
                        rule_violated="id_column_pattern",
                        detected_value=f"matches pattern '{pattern}'",
                        recommendation="Remove ID columns - they don't generalize to new data"
                    ))
                    break
            
            # Check customer patterns
            for pattern in customer_patterns:
                if pattern in feature_lower:
                    issues.append(self._create_issue(
                        category=IssueCategory.FEATURE_LEAKAGE,
                        severity=80,
                        message=f"Customer identifier column detected: '{feature}'",
                        affected_component=feature,
                        rule_violated="customer_identifier_pattern",
                        detected_value=f"matches pattern '{pattern}'",
                        recommendation="Remove customer identifiers to prevent overfitting"
                    ))
                    break
            
            # Check transaction patterns
            for pattern in transaction_patterns:
                if pattern in feature_lower:
                    issues.append(self._create_issue(
                        category=IssueCategory.FEATURE_LEAKAGE,
                        severity=80,
                        message=f"Transaction identifier column detected: '{feature}'",
                        affected_component=feature,
                        rule_violated="transaction_identifier_pattern",
                        detected_value=f"matches pattern '{pattern}'",
                        recommendation="Remove transaction identifiers to prevent data leakage"
                    ))
                    break
        
        return issues
    
    def _check_time_leakage(self, df: pd.DataFrame, feature_columns: List[str]) -> List[ValidationIssue]:
        """CHECK 4: Time leakage (future timestamps)."""
        issues = []
        
        # Check datetime columns
        datetime_cols = df.select_dtypes(include=['datetime64']).columns
        
        for col in datetime_cols:
            if col not in feature_columns:
                continue
            
            # Check if any timestamps are in the future
            now = pd.Timestamp.now()
            future_count = (df[col] > now).sum()
            
            if future_count > 0:
                future_pct = future_count / len(df)
                
                issues.append(self._create_issue(
                    category=IssueCategory.FEATURE_LEAKAGE,
                    severity=95,
                    message=f"Future timestamps detected in column '{col}' ({future_count} rows, {future_pct:.1%})",
                    affected_component=col,
                    rule_violated="future_timestamps",
                    detected_value=f"{future_count} future dates",
                    expected_value="all dates <= current date",
                    recommendation="Remove future timestamps - they represent time leakage"
                ))
        
        # Check for time-related patterns in column names
        time_patterns = self.leakage_patterns['time_patterns']
        
        for feature in feature_columns:
            feature_lower = feature.lower()
            for pattern in time_patterns:
                if pattern in feature_lower:
                    # This is informational - timestamp features themselves aren't necessarily leakage
                    issues.append(self._create_issue(
                        category=IssueCategory.FEATURE_LEAKAGE,
                        severity=50,
                        message=f"Time-related column '{feature}' may cause temporal leakage",
                        affected_component=feature,
                        rule_violated="time_related_feature",
                        detected_value=f"matches pattern '{pattern}'",
                        recommendation="Verify this timestamp doesn't contain future information"
                    ))
                    break
        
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
