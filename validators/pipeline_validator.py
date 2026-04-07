"""
Pipeline configuration validator.
Validates hyperparameters, preprocessing steps, and training config.
"""

import json
from typing import List, Dict, Any
from pathlib import Path
import time

from schemas.validation_result import ValidationIssue, ValidationResult, SeverityLevel, IssueCategory
from schemas.pipeline_config_schema import PipelineConfigSchema
from config.settings import PROJECT_ROOT


class PipelineValidator:
    """Validate pipeline configuration and hyperparameters."""
    
    def __init__(self):
        """Initialize pipeline validator with rules from config."""
        rules_path = PROJECT_ROOT / "config" / "validation_rules.json"
        with open(rules_path, 'r') as f:
            all_rules = json.load(f)
            self.training_rules = all_rules['training_config_rules']
            self.pipeline_rules = all_rules['pipeline_config_rules']
    
    def validate(self, pipeline_config: Dict[str, Any], 
                 dataset_metadata: Dict[str, Any] = None) -> ValidationResult:
        """
        Validate pipeline configuration.
        
        Args:
            pipeline_config: Pipeline configuration dictionary
            dataset_metadata: Optional dataset metadata
        
        Returns:
            ValidationResult with detected issues
        """
        start_time = time.time()
        issues = []
        
        # Validate schema first
        try:
            PipelineConfigSchema(**pipeline_config)
        except Exception as e:
            issues.append(self._create_issue(
                category=IssueCategory.PIPELINE_CONFIG,
                severity=70,
                message=f"Invalid pipeline config schema: {str(e)}",
                affected_component="config_schema",
                rule_violated="schema_validation",
                recommendation="Fix configuration file format"
            ))
        
        # Check hyperparameters
        if 'hyperparameters' in pipeline_config:
            issues.extend(self._validate_hyperparameters(pipeline_config['hyperparameters']))
        else:
            issues.append(self._create_issue(
                category=IssueCategory.PIPELINE_CONFIG,
                severity=self.pipeline_rules['missing_hyperparameters']['severity'],
                message=self.pipeline_rules['missing_hyperparameters']['message'],
                affected_component="hyperparameters",
                rule_violated="missing_hyperparameters",
                recommendation="Add hyperparameters section to config"
            ))
        
        # Check preprocessing steps
        if 'preprocessing' in pipeline_config:
            issues.extend(self._validate_preprocessing(
                pipeline_config['preprocessing'],
                dataset_metadata
            ))
        else:
            issues.append(self._create_issue(
                category=IssueCategory.PIPELINE_CONFIG,
                severity=self.pipeline_rules['missing_preprocessing']['severity'],
                message=self.pipeline_rules['missing_preprocessing']['message'],
                affected_component="preprocessing",
                rule_violated="missing_preprocessing",
                recommendation="Define preprocessing steps in config"
            ))
        
        execution_time = (time.time() - start_time) * 1000
        
        # Determine overall status
        status = "pass"
        if any(issue.severity >= 80 for issue in issues):
            status = "fail"
        elif any(issue.severity >= 40 for issue in issues):
            status = "warning"
        
        return ValidationResult(
            validator_name="PipelineValidator",
            status=status,
            issues=issues,
            metadata={"config_provided": True},
            execution_time_ms=execution_time
        )
    
    def _validate_hyperparameters(self, hyperparams: Dict[str, Any]) -> List[ValidationIssue]:
        """Validate training hyperparameters."""
        issues = []
        
        # Check epochs
        if 'epochs' in hyperparams:
            epochs = hyperparams['epochs']
            min_epochs = self.training_rules['epochs']['min']
            max_epochs = self.training_rules['epochs']['max']
            recommended = self.training_rules['epochs']['recommended']
            
            if epochs < min_epochs or epochs > max_epochs:
                issues.append(self._create_issue(
                    category=IssueCategory.TRAINING_CONFIG,
                    severity=self.training_rules['epochs']['severity'],
                    message=f"Epochs value {epochs} is outside recommended range",
                    affected_component="epochs",
                    rule_violated="epochs_range",
                    detected_value=epochs,
                    expected_value=f"{recommended[0]}-{recommended[1]}",
                    recommendation=f"Use epochs between {recommended[0]} and {recommended[1]}"
                ))
        
        # Check batch size
        if 'batch_size' in hyperparams:
            batch_size = hyperparams['batch_size']
            min_batch = self.training_rules['batch_size']['min']
            max_batch = self.training_rules['batch_size']['max']
            recommended = self.training_rules['batch_size']['recommended']
            
            if batch_size < min_batch or batch_size > max_batch:
                issues.append(self._create_issue(
                    category=IssueCategory.TRAINING_CONFIG,
                    severity=self.training_rules['batch_size']['severity'],
                    message=f"Batch size {batch_size} is unusual",
                    affected_component="batch_size",
                    rule_violated="batch_size_range",
                    detected_value=batch_size,
                    expected_value=f"{recommended[0]}-{recommended[1]}",
                    recommendation=f"Use batch size between {recommended[0]} and {recommended[1]}"
                ))
        
        # Check learning rate
        if 'learning_rate' in hyperparams:
            lr = hyperparams['learning_rate']
            min_lr = self.training_rules['learning_rate']['min']
            max_lr = self.training_rules['learning_rate']['max']
            recommended = self.training_rules['learning_rate']['recommended']
            
            if lr < min_lr or lr > max_lr:
                issues.append(self._create_issue(
                    category=IssueCategory.TRAINING_CONFIG,
                    severity=self.training_rules['learning_rate']['severity'],
                    message=f"Learning rate {lr} is outside typical range",
                    affected_component="learning_rate",
                    rule_violated="learning_rate_range",
                    detected_value=lr,
                    expected_value=f"{recommended[0]}-{recommended[1]}",
                    recommendation=f"Use learning rate between {recommended[0]} and {recommended[1]}"
                ))
        
        # Check for missing optimizer
        if 'optimizer' not in hyperparams:
            issues.append(self._create_issue(
                category=IssueCategory.TRAINING_CONFIG,
                severity=self.training_rules['missing_optimizer']['severity'],
                message=self.training_rules['missing_optimizer']['message'],
                affected_component="optimizer",
                rule_violated="missing_optimizer",
                recommendation="Specify optimizer (e.g., 'adam', 'sgd', 'rmsprop')"
            ))
        
        # Check for missing loss
        if 'loss' not in hyperparams:
            issues.append(self._create_issue(
                category=IssueCategory.TRAINING_CONFIG,
                severity=self.training_rules['missing_loss']['severity'],
                message=self.training_rules['missing_loss']['message'],
                affected_component="loss",
                rule_violated="missing_loss",
                recommendation="Specify loss function appropriate for your task"
            ))
        
        return issues
    
    def _validate_preprocessing(self, preprocessing_steps: List[str],
                               dataset_metadata: Dict[str, Any] = None) -> List[ValidationIssue]:
        """Validate preprocessing steps."""
        issues = []
        
        if not preprocessing_steps:
            return issues
        
        # Check if scaling is applied
        has_scaling = any(
            step.lower() in ['scaling', 'standardization', 'normalization', 'minmax', 'standard_scaler']
            for step in preprocessing_steps
        )
        
        if not has_scaling:
            issues.append(self._create_issue(
                category=IssueCategory.PIPELINE_CONFIG,
                severity=self.pipeline_rules['scaling_not_applied']['severity'],
                message=self.pipeline_rules['scaling_not_applied']['message'],
                affected_component="preprocessing",
                rule_violated="scaling_not_applied",
                recommendation="Add feature scaling (StandardScaler or MinMaxScaler) for neural networks"
            ))
        
        # Check if encoding is applied when categorical columns exist
        if dataset_metadata:
            categorical_cols = dataset_metadata.get('categorical_columns', [])
            
            if categorical_cols:
                has_encoding = any(
                    step.lower() in ['encoding', 'onehot', 'label', 'categorical', 'one_hot_encoding']
                    for step in preprocessing_steps
                )
                
                if not has_encoding:
                    issues.append(self._create_issue(
                        category=IssueCategory.PIPELINE_CONFIG,
                        severity=self.pipeline_rules['encoding_missing']['severity'],
                        message=f"Categorical encoding not specified but {len(categorical_cols)} categorical columns detected",
                        affected_component="preprocessing",
                        rule_violated="encoding_missing",
                        detected_value=f"{len(categorical_cols)} categorical columns",
                        recommendation="Add categorical encoding (OneHotEncoder or LabelEncoder)"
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