#agent_output.py
"""
Pydantic models for agent communication and outputs.
Defines the structure of data passed between agents.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from schemas.validation_result import ValidationIssue, DatasetMetadata, ModelMetadata, PipelineConfig


class AgentOutput(BaseModel):
    """Base output structure for all agents."""
    
    agent_name: str = Field(..., description="Name of the agent")
    status: str = Field(..., description="Execution status: success/failed")
    execution_time_ms: float = Field(..., description="Agent execution time")
    error_message: Optional[str] = Field(None, description="Error message if failed")


class ArtifactParsingOutput(AgentOutput):
    """Output from Artifact Parsing Agent."""
    
    dataset_metadata: Optional[DatasetMetadata] = None
    model_metadata: Optional[ModelMetadata] = None
    pipeline_config: Optional[PipelineConfig] = None
    upload_mode: str = Field(..., description="'raw_data' or 'metadata_only'")
    artifacts_parsed: List[str] = Field(default_factory=list)


class DataValidationOutput(AgentOutput):
    """Output from Data Validation Agent."""
    
    issues: List[ValidationIssue] = Field(default_factory=list)
    data_quality_score: float = Field(..., ge=0, le=100, description="Data quality score (0-100)")
    total_checks_performed: int
    checks_passed: int
    checks_failed: int


class FeatureAnalysisOutput(AgentOutput):
    """Output from Feature Analysis Agent."""
    
    issues: List[ValidationIssue] = Field(default_factory=list)
    leakage_detected: bool
    feature_quality_score: float = Field(..., ge=0, le=100, description="Feature quality score (0-100)")
    correlation_matrix: Optional[Dict[str, Dict[str, float]]] = None
    suspicious_features: List[str] = Field(default_factory=list)


class ModelConfigOutput(AgentOutput):
    """Output from Model Configuration Agent."""
    
    issues: List[ValidationIssue] = Field(default_factory=list)
    model_quality_score: float = Field(..., ge=0, le=100, description="Model architecture score (0-100)")
    architecture_valid: bool
    input_output_compatible: bool


class RootCauseOutput(AgentOutput):
    """Output from Root Cause & Recommendation Agent."""
    
    all_issues: List[ValidationIssue] = Field(default_factory=list)
    root_causes: List[Dict[str, Any]] = Field(default_factory=list)
    recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    pipeline_health_score: float = Field(..., ge=0, le=100, description="Overall health score")
    deployment_ready: bool
    blocking_issues_count: int
    
    issues_by_severity: Dict[str, int] = Field(default_factory=dict)
    issues_by_category: Dict[str, int] = Field(default_factory=dict)
    
    score_breakdown: Dict[str, float] = Field(
        default_factory=dict,
        description="Detailed score breakdown by component"
    )


class InspectionReport(BaseModel):
    """Final comprehensive inspection report."""
    
    report_id: str
    timestamp: str
    
    # Artifacts analyzed
    artifacts_uploaded: Dict[str, bool]
    upload_mode: str
    
    # Agent outputs
    parsing_output: ArtifactParsingOutput
    data_validation_output: Optional[DataValidationOutput] = None
    feature_analysis_output: Optional[FeatureAnalysisOutput] = None
    model_config_output: Optional[ModelConfigOutput] = None
    root_cause_output: RootCauseOutput
    
    # Summary
    pipeline_health_score: float
    deployment_ready: bool
    total_issues: int
    critical_issues: int
    
    # Execution metadata
    total_execution_time_ms: float
    agents_executed: List[str]
