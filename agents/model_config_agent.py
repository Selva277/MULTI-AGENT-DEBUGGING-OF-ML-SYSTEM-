"""
Model Configuration Agent.
Inspects TensorFlow model architecture and training configuration.
"""

import time
from pathlib import Path
from typing import Dict, Any

from agents.base_agent import BaseAgent
from schemas.agent_output import ModelConfigOutput
from validators.model_validator import ModelValidator
from validators.pipeline_validator import PipelineValidator
from utils.model_loader import ModelLoader


class ModelConfigAgent(BaseAgent):
    """Agent for model architecture and config validation."""
    
    def __init__(self):
        """Initialize model config agent."""
        super().__init__(
            name="ModelConfigAgent",
            role="Model Architecture Validator",
            goal="Inspect TensorFlow model architecture and training configuration",
            backstory="Expert in TensorFlow model inspection and hyperparameter validation"
        )
        self.model_validator = ModelValidator()
        self.pipeline_validator = PipelineValidator()
        self.model_loader = ModelLoader()
    
    def execute(self, context: Dict[str, Any]) -> ModelConfigOutput:
        """
        Validate model and pipeline configuration.
        
        Args:
            context: Dictionary containing:
                - model_metadata: ModelMetadata from parsing agent
                - model_path: Path to model file
                - pipeline_config: PipelineConfig (optional)
                - dataset_metadata: DatasetMetadata (optional)
        
        Returns:
            ModelConfigOutput with detected issues
        """
        start_time = time.time()
        
        try:
            all_issues = []
            
            # Validate model if provided
            model_metadata = context.get('model_metadata')
            if model_metadata and 'model_path' in context:
                model = self.model_loader.load_model(Path(context['model_path']))
                
                model_result = self.model_validator.validate(
                    model,
                    model_metadata.dict(),
                    context.get('dataset_metadata').dict() if context.get('dataset_metadata') else None
                )
                all_issues.extend(model_result.issues)
            
            # Validate pipeline config if provided
            pipeline_config = context.get('pipeline_config')
            if pipeline_config:
                pipeline_result = self.pipeline_validator.validate(
                    pipeline_config.dict(),
                    context.get('dataset_metadata').dict() if context.get('dataset_metadata') else None
                )
                all_issues.extend(pipeline_result.issues)
            
            # Calculate model quality score
            model_quality_score = self._calculate_model_score(all_issues)
            
            # Check architecture validity
            architecture_valid = not any(issue.severity >= 90 for issue in all_issues)
            
            # Check I/O compatibility
            input_output_compatible = not any(
                issue.rule_violated in ['input_shape_mismatch', 'output_shape_mismatch']
                for issue in all_issues
            )
            
            execution_time = (time.time() - start_time) * 1000
            
            return ModelConfigOutput(
                agent_name=self.name,
                status='success',
                execution_time_ms=execution_time,
                issues=all_issues,
                model_quality_score=model_quality_score,
                architecture_valid=architecture_valid,
                input_output_compatible=input_output_compatible
            )
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return ModelConfigOutput(
                agent_name=self.name,
                status='failed',
                execution_time_ms=execution_time,
                error_message=str(e),
                issues=[],
                model_quality_score=0.0,
                architecture_valid=False,
                input_output_compatible=False
            )
    
    def _calculate_model_score(self, issues: list) -> float:
        """Calculate model architecture quality score."""
        if not issues:
            return 100.0
        
        # Weight critical issues more heavily
        weighted_penalty = 0
        for issue in issues:
            if issue.severity >= 80:
                weighted_penalty += issue.severity * 1.5
            else:
                weighted_penalty += issue.severity
        
        avg_penalty = weighted_penalty / max(len(issues), 1)
        score = max(0, 100 - avg_penalty)
        
        return round(score, 2)