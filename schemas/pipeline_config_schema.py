"""
Expected schema for pipeline configuration files.
Validates user-uploaded config JSON files.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, validator


class PipelineConfigSchema(BaseModel):
    """
    Expected structure for pipeline configuration JSON.
    
    Example:
    {
      "preprocessing": ["scaling", "encoding", "normalization"],
      "hyperparameters": {
        "epochs": 50,
        "batch_size": 32,
        "optimizer": "adam",
        "learning_rate": 0.001,
        "loss": "categorical_crossentropy"
      },
      "feature_engineering": ["pca", "polynomial_features"],
      "validation_strategy": "k_fold"
    }
    """
    
    preprocessing: List[str] = Field(
        default_factory=list,
        description="List of preprocessing steps"
    )
    
    hyperparameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Training hyperparameters"
    )
    
    feature_engineering: Optional[List[str]] = Field(
        default=None,
        description="Feature engineering steps"
    )
    
    validation_strategy: Optional[str] = Field(
        default=None,
        description="Validation strategy (e.g., 'train_test_split', 'k_fold')"
    )
    
    @validator('preprocessing')
    def validate_preprocessing(cls, v):
        """Ensure preprocessing steps are non-empty strings."""
        if v:
            for step in v:
                if not isinstance(step, str) or not step.strip():
                    raise ValueError("All preprocessing steps must be non-empty strings")
        return v
    
    @validator('hyperparameters')
    def validate_hyperparameters(cls, v):
        """Validate common hyperparameters."""
        if 'epochs' in v:
            if not isinstance(v['epochs'], int) or v['epochs'] <= 0:
                raise ValueError("epochs must be a positive integer")
        
        if 'batch_size' in v:
            if not isinstance(v['batch_size'], int) or v['batch_size'] <= 0:
                raise ValueError("batch_size must be a positive integer")
        
        if 'learning_rate' in v:
            lr = v['learning_rate']
            if not isinstance(lr, (int, float)) or lr <= 0:
                raise ValueError("learning_rate must be a positive number")
        
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "preprocessing": ["scaling", "encoding", "normalization"],
                "hyperparameters": {
                    "epochs": 50,
                    "batch_size": 32,
                    "optimizer": "adam",
                    "learning_rate": 0.001,
                    "loss": "categorical_crossentropy"
                },
                "feature_engineering": ["pca"],
                "validation_strategy": "train_test_split"
            }
        }
