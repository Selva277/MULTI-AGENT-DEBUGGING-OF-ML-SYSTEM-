"""
Model validator for TensorFlow architecture validation.
Checks input/output shapes, loss functions, layer configurations.
"""

import tensorflow as tf
from typing import List, Dict, Any, Optional
import json
from pathlib import Path
import time

from schemas.validation_result import ValidationIssue, ValidationResult, SeverityLevel, IssueCategory
from config.settings import PROJECT_ROOT


class ModelValidator:
    """Validate TensorFlow model architecture and configuration."""
    
    def __init__(self):
        """Initialize model validator with rules from config."""
        rules_path = PROJECT_ROOT / "config" / "validation_rules.json"
        with open(rules_path, 'r') as f:
            self.rules = json.load(f)['model_architecture_rules']
    
    def validate(self, model: tf.keras.Model, model_metadata: Dict[str, Any],
                 dataset_metadata: Dict[str, Any] = None) -> ValidationResult:
        """
        Validate TensorFlow model architecture.
        
        Args:
            model: Loaded Keras model
            model_metadata: Model metadata from model_loader
            dataset_metadata: Optional dataset metadata for shape matching
        
        Returns:
            ValidationResult with detected issues
        """
        start_time = time.time()
        issues = []
        
        # Check layer count
        issues.extend(self._check_layer_count(model_metadata))
        
        # Check input/output shape matching with data
        if dataset_metadata:
            issues.extend(self._check_shape_matching(model_metadata, dataset_metadata))
        
        # Check final layer activation
        issues.extend(self._check_final_activation(model))
        
        # Check loss function appropriateness
        if model_metadata.get('loss_function'):
            issues.extend(self._check_loss_function(model_metadata, dataset_metadata))
        
        # Check for missing optimizer
        if not model_metadata.get('optimizer'):
            issues.append(self._create_issue(
                category=IssueCategory.MODEL_ARCHITECTURE,
                severity=50,
                message="Model has no optimizer configured",
                affected_component="optimizer",
                rule_violated="missing_optimizer",
                recommendation="Compile model with an optimizer before training"
            ))
        
        execution_time = (time.time() - start_time) * 1000
        
        # Determine overall status
        status = "pass"
        if any(issue.severity >= 80 for issue in issues):
            status = "fail"
        elif any(issue.severity >= 40 for issue in issues):
            status = "warning"
        
        return ValidationResult(
            validator_name="ModelValidator",
            status=status,
            issues=issues,
            metadata={"model_layers": model_metadata.get('total_layers', 0)},
            execution_time_ms=execution_time
        )
    
    def _check_layer_count(self, model_metadata: Dict[str, Any]) -> List[ValidationIssue]:
        """Check if layer count is within acceptable range."""
        issues = []
        layer_count = model_metadata.get('total_layers', 0)
        
        min_layers = self.rules['layer_count']['min']
        max_layers = self.rules['layer_count']['max']
        
        if layer_count < min_layers:
            issues.append(self._create_issue(
                category=IssueCategory.MODEL_ARCHITECTURE,
                severity=70,
                message=f"Model has only {layer_count} layer(s) - may be too simple",
                affected_component="model_architecture",
                rule_violated="min_layer_count",
                detected_value=layer_count,
                expected_value=f">={min_layers}",
                recommendation="Consider adding more layers for better representation learning"
            ))
        elif layer_count > max_layers:
            issues.append(self._create_issue(
                category=IssueCategory.MODEL_ARCHITECTURE,
                severity=60,
                message=f"Model has {layer_count} layers - unusually deep",
                affected_component="model_architecture",
                rule_violated="max_layer_count",
                detected_value=layer_count,
                expected_value=f"<={max_layers}",
                recommendation="Verify architecture complexity is intentional"
            ))
        
        return issues
    
    def _check_shape_matching(self, model_metadata: Dict[str, Any], 
                             dataset_metadata: Dict[str, Any]) -> List[ValidationIssue]:
        """Check if model input/output shapes match dataset."""
        issues = []
        
        # Check input shape
        model_input_shape = model_metadata.get('input_shape')
        if model_input_shape and isinstance(model_input_shape, list):
            # Get expected input features count from dataset
            feature_count = len(dataset_metadata.get('feature_columns', []))
            
            # Extract feature dimension from input shape (usually last dimension)
            if len(model_input_shape) >= 2:
                model_feature_dim = model_input_shape[-1]
                
                if model_feature_dim != feature_count and model_feature_dim is not None:
                    issues.append(self._create_issue(
                        category=IssueCategory.MODEL_ARCHITECTURE,
                        severity=100,  # CRITICAL
                        message=f"Model input shape {model_input_shape} doesn't match data features ({feature_count})",
                        affected_component="input_layer",
                        rule_violated="input_shape_mismatch",
                        detected_value=f"expects {model_feature_dim} features",
                        expected_value=f"{feature_count} features",
                        recommendation="Rebuild model with correct input shape or adjust feature set"
                    ))
        
        # Check output shape for classification
        model_output_shape = model_metadata.get('output_shape')
        if model_output_shape and isinstance(model_output_shape, list):
            target_col = dataset_metadata.get('target_column')
            
            if target_col:
                # Get number of unique classes from dataset
                unique_count = dataset_metadata.get('unique_counts', {}).get(target_col, 0)
                
                # Extract output dimension
                if len(model_output_shape) >= 2:
                    model_output_dim = model_output_shape[-1]
                    
                    # For classification, output dim should match number of classes
                    if unique_count > 1 and model_output_dim is not None:
                        if model_output_dim != unique_count and model_output_dim != 1:
                            issues.append(self._create_issue(
                                category=IssueCategory.MODEL_ARCHITECTURE,
                                severity=95,
                                message=f"Model output shape {model_output_shape} doesn't match target classes ({unique_count})",
                                affected_component="output_layer",
                                rule_violated="output_shape_mismatch",
                                detected_value=f"{model_output_dim} outputs",
                                expected_value=f"{unique_count} classes",
                                recommendation="Adjust final layer units to match number of classes"
                            ))
        
        return issues
    
    def _check_final_activation(self, model: tf.keras.Model) -> List[ValidationIssue]:
        """Check if final layer has appropriate activation function."""
        issues = []
        
        if len(model.layers) == 0:
            return issues
        
        final_layer = model.layers[-1]
        
        # Check if final layer has activation
        if hasattr(final_layer, 'activation'):
            activation = final_layer.activation
            
            if activation is None or activation.__name__ == 'linear':
                # Linear activation on final layer might be intentional for regression
                # but flag it as informational
                issues.append(self._create_issue(
                    category=IssueCategory.MODEL_ARCHITECTURE,
                    severity=30,
                    message=f"Final layer '{final_layer.name}' has no activation function",
                    affected_component=final_layer.name,
                    rule_violated="no_activation_final_layer",
                    detected_value="linear/none",
                    recommendation="Ensure this is intentional (OK for regression, not for classification)"
                ))
        
        return issues
    
    def _check_loss_function(self, model_metadata: Dict[str, Any],
                            dataset_metadata: Dict[str, Any] = None) -> List[ValidationIssue]:
        """Check if loss function is appropriate for the task."""
        issues = []
        
        loss_function = model_metadata.get('loss_function', '').lower()
        
        if not loss_function:
            return issues
        
        # Try to infer task type from dataset or model output
        task_type = self._infer_task_type(model_metadata, dataset_metadata)
        
        if task_type == 'binary_classification':
            appropriate_losses = self.rules['inappropriate_loss']['binary_classification']
            if not any(loss in loss_function for loss in appropriate_losses):
                issues.append(self._create_issue(
                    category=IssueCategory.MODEL_ARCHITECTURE,
                    severity=85,
                    message=f"Loss function '{loss_function}' may not be appropriate for binary classification",
                    affected_component="loss_function",
                    rule_violated="inappropriate_loss_function",
                    detected_value=loss_function,
                    expected_value="binary_crossentropy or similar",
                    recommendation="Use 'binary_crossentropy' for binary classification"
                ))
        
        elif task_type == 'multiclass_classification':
            appropriate_losses = self.rules['inappropriate_loss']['multiclass_classification']
            if not any(loss in loss_function for loss in appropriate_losses):
                issues.append(self._create_issue(
                    category=IssueCategory.MODEL_ARCHITECTURE,
                    severity=85,
                    message=f"Loss function '{loss_function}' may not be appropriate for multiclass classification",
                    affected_component="loss_function",
                    rule_violated="inappropriate_loss_function",
                    detected_value=loss_function,
                    expected_value="categorical_crossentropy or sparse_categorical_crossentropy",
                    recommendation="Use appropriate categorical loss for multiclass problems"
                ))
        
        elif task_type == 'regression':
            appropriate_losses = self.rules['inappropriate_loss']['regression']
            if not any(loss in loss_function for loss in appropriate_losses):
                issues.append(self._create_issue(
                    category=IssueCategory.MODEL_ARCHITECTURE,
                    severity=75,
                    message=f"Loss function '{loss_function}' may not be appropriate for regression",
                    affected_component="loss_function",
                    rule_violated="inappropriate_loss_function",
                    detected_value=loss_function,
                    expected_value="mse, mae, or huber",
                    recommendation="Use MSE, MAE, or Huber loss for regression tasks"
                ))
        
        return issues
    
    def _infer_task_type(self, model_metadata: Dict[str, Any],
                        dataset_metadata: Dict[str, Any] = None) -> str:
        """Infer task type from model output and dataset."""
        # Check model output shape
        output_shape = model_metadata.get('output_shape', [])
        if isinstance(output_shape, list) and len(output_shape) >= 2:
            output_dim = output_shape[-1]
            
            if output_dim == 1:
                # Could be binary classification or regression
                # Check dataset if available
                if dataset_metadata:
                    target_col = dataset_metadata.get('target_column')
                    if target_col:
                        unique_count = dataset_metadata.get('unique_counts', {}).get(target_col, 0)
                        if unique_count == 2:
                            return 'binary_classification'
                
                # Default to regression for single output
                return 'regression'
            
            elif output_dim > 1:
                return 'multiclass_classification'
        
        return 'unknown'
    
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