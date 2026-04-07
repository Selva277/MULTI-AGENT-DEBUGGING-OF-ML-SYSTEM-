"""
Pipeline health scoring engine.
Calculates overall health score (0-100) based on weighted components.
"""

from typing import List, Dict, Any
from schemas.validation_result import ValidationIssue
from config.settings import SCORING_WEIGHTS


class ScoringEngine:
    """
    Calculate pipeline health score based on detected issues.
    
    Scoring breakdown:
    - Data Quality: 50 points
    - Model Architecture: 30 points
    - Feature Engineering: 20 points
    - Training Config: +10 bonus points (if provided)
    
    Passing score: 70/100
    """
    
    def __init__(self):
        """Initialize scoring engine with weights from config."""
        self.weights = SCORING_WEIGHTS
    
    def calculate_pipeline_health_score(
        self,
        data_issues: List[ValidationIssue],
        model_issues: List[ValidationIssue],
        feature_issues: List[ValidationIssue],
        has_training_config: bool = False
    ) -> Dict[str, Any]:
        """
        Calculate overall pipeline health score.
        
        Args:
            data_issues: List of data quality issues
            model_issues: List of model architecture issues
            feature_issues: List of feature leakage issues
            has_training_config: Whether training config was provided
        
        Returns:
            Dictionary with score breakdown and details
        """
        # Calculate component scores
        data_score = self._calculate_component_score(
            data_issues,
            self.weights['data_quality']
        )
        
        model_score = self._calculate_component_score(
            model_issues,
            self.weights['model_architecture']
        )
        
        feature_score = self._calculate_component_score(
            feature_issues,
            self.weights['feature_engineering']
        )
        
        # Base score (out of 100)
        base_score = data_score + model_score + feature_score
        
        # Bonus points for training config
        bonus_score = 0
        if has_training_config:
            bonus_score = self.weights['training_config_bonus']
        
        # Total score (capped at 100)
        total_score = min(base_score + bonus_score, 100)
        
        return {
            'total_score': round(total_score, 2),
            'base_score': round(base_score, 2),
            'bonus_score': round(bonus_score, 2),
            'component_scores': {
                'data_quality': round(data_score, 2),
                'model_architecture': round(model_score, 2),
                'feature_engineering': round(feature_score, 2)
            },
            'passing': total_score >= 70,
            'grade': self._get_grade(total_score)
        }
    
    def _calculate_component_score(
        self,
        issues: List[ValidationIssue],
        max_points: float
    ) -> float:
        """
        Calculate score for a single component.
        
        Args:
            issues: List of issues for this component
            max_points: Maximum points for this component
        
        Returns:
            Component score (0 to max_points)
        """
        if not issues:
            return max_points
        
        # Calculate total severity penalty
        total_severity = sum(issue.severity for issue in issues)
        
        # Average severity per issue
        avg_severity = total_severity / len(issues)
        
        # Convert severity (0-100) to penalty factor (0-1)
        # Higher severity = more penalty
        penalty_factor = avg_severity / 100
        
        # Also penalize for number of issues
        issue_count_penalty = min(len(issues) * 0.05, 0.5)  # Max 50% penalty for count
        
        # Combined penalty
        total_penalty = min(penalty_factor + issue_count_penalty, 1.0)
        
        # Calculate score
        score = max_points * (1 - total_penalty)
        
        return max(score, 0)  # Ensure non-negative
    
    def _get_grade(self, score: float) -> str:
        """
        Assign letter grade to score.
        
        Args:
            score: Pipeline health score
        
        Returns:
            Letter grade (A+ to F)
        """
        if score >= 95:
            return "A+"
        elif score >= 90:
            return "A"
        elif score >= 85:
            return "B+"
        elif score >= 80:
            return "B"
        elif score >= 75:
            return "C+"
        elif score >= 70:
            return "C"
        elif score >= 65:
            return "D+"
        elif score >= 60:
            return "D"
        else:
            return "F"
    
    def rank_issues_by_priority(self, all_issues: List[ValidationIssue]) -> List[ValidationIssue]:
        """
        Rank issues by priority (severity + category importance).
        
        Args:
            all_issues: List of all issues
        
        Returns:
            Sorted list of issues (highest priority first)
        """
        # Category priority weights
        category_weights = {
            'feature_leakage': 1.2,  # Highest priority
            'model_architecture': 1.1,
            'data_quality': 1.0,
            'training_config': 0.9,
            'pipeline_config': 0.8
        }
        
        # Calculate priority score for each issue
        def priority_score(issue: ValidationIssue) -> float:
            base_severity = issue.severity
            category_weight = category_weights.get(issue.category.value, 1.0)
            return base_severity * category_weight
        
        # Sort by priority (descending)
        sorted_issues = sorted(
            all_issues,
            key=priority_score,
            reverse=True
        )
        
        return sorted_issues
    
    def get_deployment_recommendation(
        self,
        health_score: float,
        critical_issues: List[ValidationIssue]
    ) -> Dict[str, Any]:
        """
        Generate deployment recommendation.
        
        Args:
            health_score: Overall pipeline health score
            critical_issues: List of critical issues (severity >= 80)
        
        Returns:
            Deployment recommendation dictionary
        """
        # Block deployment if critical issues exist
        if critical_issues:
            return {
                'deploy': False,
                'reason': 'critical_issues',
                'message': f"Deployment BLOCKED: {len(critical_issues)} critical issue(s) must be resolved first.",
                'action_required': 'Fix all critical issues before deploying'
            }
        
        # Block deployment if score < 70
        if health_score < 70:
            return {
                'deploy': False,
                'reason': 'low_score',
                'message': f"Deployment NOT RECOMMENDED: Health score ({health_score}/100) below passing threshold (70).",
                'action_required': 'Address issues to improve score above 70'
            }
        
        # Conditional approval (70-85)
        if 70 <= health_score < 85:
            return {
                'deploy': True,
                'reason': 'conditional',
                'message': f"Deployment APPROVED with caution: Health score ({health_score}/100) meets minimum threshold.",
                'action_required': 'Consider addressing remaining issues for better production reliability'
            }
        
        # Full approval (85+)
        return {
            'deploy': True,
            'reason': 'approved',
            'message': f"Deployment APPROVED: Health score ({health_score}/100) indicates production-ready pipeline.",
            'action_required': 'None - pipeline meets quality standards'
        }
