"""
Schema validator for data type and column name validation.
Pure rule-based checking - no ML involved.
"""

import pandas as pd
import re
from typing import List, Dict, Any
import json
from pathlib import Path
import time

from schemas.validation_result import ValidationIssue, ValidationResult, SeverityLevel, IssueCategory
from config.settings import PROJECT_ROOT


class SchemaValidator:
    """Validate dataset schema (column names, data types)."""
    
    def __init__(self):
        """Initialize schema validator with rules from config."""
        rules_path = PROJECT_ROOT / "config" / "validation_rules.json"
        with open(rules_path, 'r') as f:
            self.rules = json.load(f)['schema_rules']
    
    def validate(self, df: pd.DataFrame, metadata: Dict[str, Any] = None) -> ValidationResult:
        """
        Validate dataset schema.
        
        Args:
            df: Pandas DataFrame
            metadata: Optional metadata dict
        
        Returns:
            ValidationResult with detected issues
        """
        start_time = time.time()
        issues = []
        
        # Validate column names
        issues.extend(self._validate_column_names(df))
        
        # Validate data type consistency
        issues.extend(self._validate_data_types(df))
        
        # Check for empty columns
        issues.extend(self._check_empty_columns(df))
        
        execution_time = (time.time() - start_time) * 1000
        
        # Determine overall status
        status = "pass"
        if any(issue.severity >= 80 for issue in issues):
            status = "fail"
        elif any(issue.severity >= 40 for issue in issues):
            status = "warning"
        
        return ValidationResult(
            validator_name="SchemaValidator",
            status=status,
            issues=issues,
            metadata=metadata or {},
            execution_time_ms=execution_time
        )
    
    def _validate_column_names(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """
        Validate column names against naming conventions.
        
        Args:
            df: DataFrame
        
        Returns:
            List of issues found
        """
        issues = []
        patterns = self.rules['column_name_validation']['patterns']
        severity = self.rules['column_name_validation']['severity']
        
        for col in df.columns:
            # Check for spaces
            if not re.match(patterns['no_spaces'], col):
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=severity,
                    message=f"Column name contains spaces: '{col}'",
                    affected_component=col,
                    rule_violated="no_spaces_in_column_names"
                ))
            
            # Check for special characters
            if not re.match(patterns['no_special_chars'], col):
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=severity,
                    message=f"Column name contains special characters: '{col}'",
                    affected_component=col,
                    rule_violated="no_special_chars_in_column_names"
                ))
            
            # Check for empty names
            if not re.match(patterns['not_empty'], col):
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=severity,
                    message=f"Empty column name detected",
                    affected_component=col,
                    rule_violated="non_empty_column_names"
                ))
        
        return issues
    
    def _validate_data_types(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """
        Validate data type consistency.
        
        Args:
            df: DataFrame
        
        Returns:
            List of issues found
        """
        issues = []
        
        for col in df.columns:
            dtype = str(df[col].dtype)
            
            # Check for mixed types (object dtype but could be numeric)
            if dtype == 'object':
                # Try to detect if column should be numeric
                try:
                    pd.to_numeric(df[col].dropna())
                    issues.append(self._create_issue(
                        category=IssueCategory.DATA_QUALITY,
                        severity=45,
                        message=f"Column '{col}' has object dtype but appears to be numeric",
                        affected_component=col,
                        rule_violated="data_type_consistency",
                        detected_value="object",
                        expected_value="numeric",
                        recommendation="Convert to numeric type for better performance"
                    ))
                except:
                    pass
        
        return issues
    
    def _check_empty_columns(self, df: pd.DataFrame) -> List[ValidationIssue]:
        """
        Check for completely empty columns.
        
        Args:
            df: DataFrame
        
        Returns:
            List of issues found
        """
        issues = []
        
        for col in df.columns:
            if df[col].isnull().all():
                issues.append(self._create_issue(
                    category=IssueCategory.DATA_QUALITY,
                    severity=70,
                    message=f"Column '{col}' is completely empty",
                    affected_component=col,
                    rule_violated="no_empty_columns",
                    detected_value="all_null",
                    recommendation="Remove this column or populate with data"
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
