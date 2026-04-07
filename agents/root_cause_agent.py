"""
Root Cause & Recommendation Agent.
Aggregates findings, identifies root causes, and generates recommendations.
"""

import time
from typing import Dict, Any, List
from collections import Counter

from agents.base_agent import BaseAgent
from schemas.agent_output import RootCauseOutput
from schemas.validation_result import ValidationIssue
from utils.scoring_engine import ScoringEngine


class RootCauseAgent(BaseAgent):
    """Agent for root cause analysis and recommendation generation."""
    
    def __init__(self):
        """Initialize root cause agent."""
        super().__init__(
            name="RootCauseAgent",
            role="Root Cause Analyzer & Recommendation Generator",
            goal="Aggregate findings, identify root causes, and provide actionable recommendations",
            backstory="Final decision maker who combines insights from all agents"
        )
        self.scoring_engine = ScoringEngine()
    
    def execute(self, context: Dict[str, Any]) -> RootCauseOutput:
        """
        Analyze all findings and generate recommendations.
        
        Args:
            context: Dictionary containing outputs from all previous agents:
                - data_validation_output: DataValidationOutput
                - feature_analysis_output: FeatureAnalysisOutput
                - model_config_output: ModelConfigOutput
                - pipeline_config: PipelineConfig (optional)
        
        Returns:
            RootCauseOutput with consolidated findings and recommendations
        """
        start_time = time.time()
        
        try:
            # Collect all issues
            all_issues = []
            
            data_output = context.get('data_validation_output')
            if data_output:
                all_issues.extend(data_output.issues)
            
            feature_output = context.get('feature_analysis_output')
            if feature_output:
                all_issues.extend(feature_output.issues)
            
            model_output = context.get('model_config_output')
            if model_output:
                all_issues.extend(model_output.issues)
            
            # Rank issues by priority
            ranked_issues = self.scoring_engine.rank_issues_by_priority(all_issues)
            
            # Calculate pipeline health score
            has_config = context.get('pipeline_config') is not None
            
            health_score = self.scoring_engine.calculate_pipeline_health_score(
                data_issues=data_output.issues if data_output else [],
                model_issues=model_output.issues if model_output else [],
                feature_issues=feature_output.issues if feature_output else [],
                has_training_config=has_config
            )
            
            # Identify root causes
            root_causes = self._identify_root_causes(ranked_issues)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(ranked_issues, health_score)
            
            # Count issues by severity and category
            issues_by_severity = Counter(issue.severity_level.value for issue in all_issues)
            issues_by_category = Counter(issue.category.value for issue in all_issues)
            
            # Determine deployment readiness
            critical_issues = [issue for issue in all_issues if issue.severity >= 80]
            deployment_decision = self.scoring_engine.get_deployment_recommendation(
                health_score['total_score'],
                critical_issues
            )
            
            execution_time = (time.time() - start_time) * 1000
            
            return RootCauseOutput(
                agent_name=self.name,
                status='success',
                execution_time_ms=execution_time,
                all_issues=ranked_issues,
                root_causes=root_causes,
                recommendations=recommendations,
                pipeline_health_score=health_score['total_score'],
                deployment_ready=deployment_decision['deploy'],
                blocking_issues_count=len(critical_issues),
                issues_by_severity=dict(issues_by_severity),
                issues_by_category=dict(issues_by_category),
                score_breakdown=health_score['component_scores']
            )
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return RootCauseOutput(
                agent_name=self.name,
                status='failed',
                execution_time_ms=execution_time,
                error_message=str(e),
                all_issues=[],
                root_causes=[],
                recommendations=[],
                pipeline_health_score=0.0,
                deployment_ready=False,
                blocking_issues_count=0,
                issues_by_severity={},
                issues_by_category={},
                score_breakdown={}
            )
    
    def _identify_root_causes(self, issues: List[ValidationIssue]) -> List[Dict[str, Any]]:
        """
        Identify root causes from issues.
        
        Args:
            issues: List of all issues
        
        Returns:
            List of root cause dictionaries
        """
        root_causes = []
        
        # Group issues by category
        category_groups = {}
        for issue in issues:
            category = issue.category.value
            if category not in category_groups:
                category_groups[category] = []
            category_groups[category].append(issue)
        
        # Identify patterns
        for category, cat_issues in category_groups.items():
            if not cat_issues:
                continue
            
            # Find most severe issue in category
            most_severe = max(cat_issues, key=lambda x: x.severity)
            
            # Count related issues
            related_count = len(cat_issues)
            
            root_cause = {
                'category': category,
                'severity': most_severe.severity,
                'primary_issue': most_severe.message,
                'related_issues_count': related_count,
                'affected_components': list(set(issue.affected_component for issue in cat_issues))
            }
            
            root_causes.append(root_cause)
        
        # Sort by severity
        root_causes.sort(key=lambda x: x['severity'], reverse=True)
        
        return root_causes
    
    def _generate_recommendations(
        self,
        issues: List[ValidationIssue],
        health_score: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Generate actionable recommendations.
        
        Args:
            issues: List of all issues
            health_score: Health score breakdown
        
        Returns:
            List of recommendation dictionaries
        """
        recommendations = []
        
        # Critical issues first
        critical_issues = [issue for issue in issues if issue.severity >= 80]
        for issue in critical_issues[:5]:  # Top 5 critical
            recommendations.append({
                'priority': 'CRITICAL',
                'action': issue.recommendation or f"Address {issue.message}",
                'affected_component': issue.affected_component,
                'estimated_impact': '+10-20 points to health score',
                'category': issue.category.value
            })
        
        # High priority issues
        high_issues = [issue for issue in issues if 60 <= issue.severity < 80]
        for issue in high_issues[:3]:  # Top 3 high priority
            recommendations.append({
                'priority': 'HIGH',
                'action': issue.recommendation or f"Address {issue.message}",
                'affected_component': issue.affected_component,
                'estimated_impact': '+5-10 points to health score',
                'category': issue.category.value
            })
        
        # General recommendations based on score
        if health_score['total_score'] < 70:
            recommendations.append({
                'priority': 'GENERAL',
                'action': 'Overall pipeline quality below deployment threshold',
                'affected_component': 'entire_pipeline',
                'estimated_impact': 'Must reach 70+ for production deployment',
                'category': 'general'
            })
        
        # Component-specific recommendations
        for component, score in health_score['component_scores'].items():
            if score < 40:  # Poor component score
                recommendations.append({
                    'priority': 'MEDIUM',
                    'action': f"Improve {component.replace('_', ' ')} (currently {score}/100)",
                    'affected_component': component,
                    'estimated_impact': f'+{int((40-score)/2)} points potential improvement',
                    'category': component
                })
        
        return recommendations