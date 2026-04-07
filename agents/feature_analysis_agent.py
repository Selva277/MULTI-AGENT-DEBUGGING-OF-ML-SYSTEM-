"""
Feature Analysis Agent.
Detects feature leakage using 4 rule-based checks.
"""

import time
import pandas as pd
from typing import Dict, Any

from agents.base_agent import BaseAgent
from schemas.agent_output import FeatureAnalysisOutput
from validators.leakage_validator import LeakageValidator


class FeatureAnalysisAgent(BaseAgent):
    """Agent for feature leakage detection."""
    
    def __init__(self):
        """Initialize feature analysis agent."""
        super().__init__(
            name="FeatureAnalysisAgent",
            role="Feature Leakage Detector",
            goal="Identify feature leakage using rule-based checks",
            backstory="Specialized in detecting feature leakage patterns"
        )
        self.leakage_validator = LeakageValidator()
    
    def execute(self, context: Dict[str, Any]) -> FeatureAnalysisOutput:
        """
        Analyze features for leakage.
        
        Args:
            context: Dictionary containing:
                - dataset_metadata: DatasetMetadata
                - dataset_path: Path to dataset (if Mode A)
        
        Returns:
            FeatureAnalysisOutput with detected leakage issues
        """
        start_time = time.time()
        
        try:
            dataset_metadata = context.get('dataset_metadata')
            
            if not dataset_metadata:
                raise ValueError("No dataset metadata provided")
            
            # Load dataset if available
            df = None
            if 'dataset_path' in context and context['dataset_path']:
                df = pd.read_csv(context['dataset_path'])
            
            # Run leakage detection
            if df is not None and dataset_metadata.target_column:
                leakage_result = self.leakage_validator.validate(
                    df,
                    target_column=dataset_metadata.target_column,
                    feature_columns=dataset_metadata.feature_columns
                )
                
                issues = leakage_result.issues
                leakage_detected = any(issue.severity >= 80 for issue in issues)
                suspicious_features = [
                    issue.affected_component
                    for issue in issues
                    if issue.severity >= 60
                ]
            else:
                issues = []
                leakage_detected = False
                suspicious_features = []
            
            # Calculate feature quality score
            feature_quality_score = self._calculate_feature_score(issues)
            
            execution_time = (time.time() - start_time) * 1000
            
            return FeatureAnalysisOutput(
                agent_name=self.name,
                status='success',
                execution_time_ms=execution_time,
                issues=issues,
                leakage_detected=leakage_detected,
                feature_quality_score=feature_quality_score,
                correlation_matrix=None,  # Could be added for detailed analysis
                suspicious_features=suspicious_features
            )
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return FeatureAnalysisOutput(
                agent_name=self.name,
                status='failed',
                execution_time_ms=execution_time,
                error_message=str(e),
                issues=[],
                leakage_detected=False,
                feature_quality_score=0.0,
                suspicious_features=[]
            )
    
    def _calculate_feature_score(self, issues: list) -> float:
        """Calculate feature quality score."""
        if not issues:
            return 100.0
        
        # Penalize heavily for critical leakage
        critical_penalty = sum(issue.severity for issue in issues if issue.severity >= 80)
        other_penalty = sum(issue.severity for issue in issues if issue.severity < 80)
        
        total_penalty = (critical_penalty * 1.5 + other_penalty) / max(len(issues), 1)
        
        score = max(0, 100 - total_penalty)
        
        return round(score, 2)