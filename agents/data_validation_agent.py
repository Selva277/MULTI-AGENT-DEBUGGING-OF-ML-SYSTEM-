"""
Data Validation Agent.
Runs data quality checks using rule-based validators.
"""

import time
import pandas as pd
from typing import Dict, Any

from agents.base_agent import BaseAgent
from schemas.agent_output import DataValidationOutput
from schemas.validation_result import ValidationIssue
from validators.schema_validator import SchemaValidator
from validators.quality_validator import QualityValidator


class DataValidationAgent(BaseAgent):
    """Agent for data quality validation."""
    
    def __init__(self):
        """Initialize data validation agent."""
        super().__init__(
            name="DataValidationAgent",
            role="Data Quality Inspector",
            goal="Detect data quality issues using rule-based validation",
            backstory="Meticulous data quality checker using statistical rules"
        )
        self.schema_validator = SchemaValidator()
        self.quality_validator = QualityValidator()
    
    def execute(self, context: Dict[str, Any]) -> DataValidationOutput:
        """
        Validate dataset quality.
        
        Args:
            context: Dictionary containing:
                - dataset_metadata: DatasetMetadata from parsing agent
                - dataset_path: Path to dataset (if Mode A)
        
        Returns:
            DataValidationOutput with detected issues
        """
        start_time = time.time()
        
        try:
            dataset_metadata = context.get('dataset_metadata')
            
            if not dataset_metadata:
                raise ValueError("No dataset metadata provided")
            
            all_issues = []
            
            # Load dataset if in Mode A
            df = None
            if 'dataset_path' in context and context['dataset_path']:
                df = pd.read_csv(context['dataset_path'])
            
            # Run validators
            if df is not None:
                # Schema validation
                schema_result = self.schema_validator.validate(df)
                all_issues.extend(schema_result.issues)
                
                # Quality validation
                quality_result = self.quality_validator.validate(
                    df,
                    target_column=dataset_metadata.target_column
                )
                all_issues.extend(quality_result.issues)
                
                total_checks = 2
                checks_passed = sum(1 for r in [schema_result, quality_result] if r.status == 'pass')
                checks_failed = total_checks - checks_passed
            else:
                # Mode B: Limited validation based on metadata only
                total_checks = 1
                checks_passed = 1
                checks_failed = 0
            
            # Calculate data quality score
            data_quality_score = self._calculate_quality_score(all_issues)
            
            execution_time = (time.time() - start_time) * 1000
            
            return DataValidationOutput(
                agent_name=self.name,
                status='success',
                execution_time_ms=execution_time,
                issues=all_issues,
                data_quality_score=data_quality_score,
                total_checks_performed=total_checks,
                checks_passed=checks_passed,
                checks_failed=checks_failed
            )
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return DataValidationOutput(
                agent_name=self.name,
                status='failed',
                execution_time_ms=execution_time,
                error_message=str(e),
                issues=[],
                data_quality_score=0.0,
                total_checks_performed=0,
                checks_passed=0,
                checks_failed=0
            )
    
    def _calculate_quality_score(self, issues: list) -> float:
        """Calculate quality score based on issues."""
        if not issues:
            return 100.0
        
        # Calculate penalty based on severity
        total_penalty = sum(issue.severity for issue in issues) / len(issues)
        
        # Score is inverse of average penalty
        score = max(0, 100 - total_penalty)
        
        return round(score, 2)