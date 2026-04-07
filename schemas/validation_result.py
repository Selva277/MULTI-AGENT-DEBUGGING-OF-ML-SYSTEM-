"""
Pydantic models for structured validation output.
Ensures consistent format across all validators and agents.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from enum import Enum


class SeverityLevel(str, Enum):
    """Issue severity levels."""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class IssueCategory(str, Enum):
    """Categories of detected issues."""
    DATA_QUALITY = "data_quality"
    FEATURE_LEAKAGE = "feature_leakage"
    MODEL_ARCHITECTURE = "model_architecture"
    TRAINING_CONFIG = "training_config"
    PIPELINE_CONFIG = "pipeline_config"


class ValidationIssue(BaseModel):
    """Single validation issue detected by a validator."""
    
    issue_id: str = Field(..., description="Unique identifier for this issue")
    category: IssueCategory = Field(..., description="Issue category")
    severity: int = Field(..., ge=0, le=100, description="Severity score (0-100)")
    severity_level: SeverityLevel = Field(..., description="Severity classification")
    message: str = Field(..., description="Human-readable issue description")
    affected_component: str = Field(..., description="Component affected (e.g., column name, layer)")
    rule_violated: str = Field(..., description="Which validation rule was violated")
    detected_value: Any = Field(None, description="The problematic value detected")
    expected_value: Any = Field(None, description="What was expected")
    recommendation: Optional[str] = Field(None, description="Suggested fix")
    
    class Config:
        use_enum_values = True


class ValidationResult(BaseModel):
    """Result from a validator containing multiple issues."""
    
    validator_name: str = Field(..., description="Name of the validator")
    status: str = Field(..., description="Overall status: pass/warning/fail")
    issues: List[ValidationIssue] = Field(default_factory=list, description="List of detected issues")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional context")
    execution_time_ms: float = Field(..., description="Validator execution time")
    
    @property
    def has_critical_issues(self) -> bool:
        """Check if any critical issues were found."""
        return any(issue.severity >= 80 for issue in self.issues)
    
    @property
    def issue_count(self) -> int:
        """Total number of issues."""
        return len(self.issues)
    
    @property
    def max_severity(self) -> int:
        """Maximum severity score across all issues."""
        return max((issue.severity for issue in self.issues), default=0)


class DatasetMetadata(BaseModel):
    """Metadata extracted from uploaded dataset."""
    
    row_count: int
    column_count: int
    column_names: List[str]
    column_types: Dict[str, str]
    missing_counts: Dict[str, int]
    unique_counts: Dict[str, int]
    numeric_columns: List[str]
    categorical_columns: List[str]
    datetime_columns: List[str]
    target_column: Optional[str] = None
    feature_columns: List[str] = Field(default_factory=list)
    sample_size: int = Field(..., description="Actual rows analyzed")
    was_sampled: bool = Field(False, description="Whether data was auto-sampled")


class ModelMetadata(BaseModel):
    """Metadata extracted from TensorFlow model."""
    
    model_format: str  # "h5", "keras", "saved_model"
    total_layers: int
    layer_names: List[str]
    layer_types: List[str]
    input_shape: List[int]
    output_shape: List[int]
    total_parameters: int
    trainable_parameters: int
    optimizer: Optional[str] = None
    loss_function: Optional[str] = None
    metrics: List[str] = Field(default_factory=list)
    activation_functions: Dict[str, str] = Field(default_factory=dict)


class PipelineConfig(BaseModel):
    """Pipeline/training configuration."""
    
    preprocessing_steps: List[str] = Field(default_factory=list)
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)
    feature_engineering: List[str] = Field(default_factory=list)
    validation_strategy: Optional[str] = None
    
    @property
    def has_scaling(self) -> bool:
        """Check if scaling is configured."""
        scaling_keywords = ["scaling", "standardization", "normalization", "minmax"]
        return any(kw in step.lower() for step in self.preprocessing_steps for kw in scaling_keywords)
    
    @property
    def has_encoding(self) -> bool:
        """Check if categorical encoding is configured."""
        encoding_keywords = ["encoding", "onehot", "label", "categorical"]
        return any(kw in step.lower() for step in self.preprocessing_steps for kw in encoding_keywords)
