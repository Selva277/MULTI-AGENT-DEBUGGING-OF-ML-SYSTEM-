"""
Artifact Parsing Agent.
Parses and normalizes uploaded ML artifacts into standardized format.
"""

import time
import pandas as pd
from pathlib import Path
from typing import Dict, Any

from agents.base_agent import BaseAgent
from schemas.agent_output import ArtifactParsingOutput
from schemas.validation_result import DatasetMetadata, ModelMetadata, PipelineConfig
from utils.data_profiler import DataProfiler
from utils.model_loader import ModelLoader
import json


class ArtifactParsingAgent(BaseAgent):
    """Agent for parsing and normalizing uploaded artifacts."""
    
    def __init__(self):
        """Initialize artifact parsing agent."""
        super().__init__(
            name="ArtifactParsingAgent",
            role="ML Artifact Parser",
            goal="Parse and normalize uploaded ML artifacts into standardized format",
            backstory="Expert at handling various ML artifact formats and extracting metadata"
        )
        self.data_profiler = DataProfiler()
        self.model_loader = ModelLoader()
    
    def execute(self, context: Dict[str, Any]) -> ArtifactParsingOutput:
        """
        Parse uploaded artifacts.
        
        Args:
            context: Dictionary containing:
                - dataset_path: Path to dataset file (optional)
                - metadata_path: Path to metadata JSON (optional)
                - model_path: Path to model file (optional)
                - config_path: Path to config JSON (optional)
                - target_column: Target column name (optional)
        
        Returns:
            ArtifactParsingOutput with parsed metadata
        """
        start_time = time.time()
        
        try:
            artifacts_parsed = []
            dataset_metadata = None
            model_metadata = None
            pipeline_config = None
            upload_mode = None
            
            # Parse dataset (Mode A: raw data or Mode B: metadata)
            if 'metadata_path' in context and context['metadata_path']:
                # Mode B: Load pre-computed metadata
                upload_mode = 'metadata_only'
                dataset_metadata = self._load_metadata(context['metadata_path'])
                artifacts_parsed.append('dataset_metadata')
            
            elif 'dataset_path' in context and context['dataset_path']:
                # Mode A: Load and profile raw data
                upload_mode = 'raw_data'
                dataset_metadata = self._parse_dataset(
                    context['dataset_path'],
                    context.get('target_column')
                )
                artifacts_parsed.append('dataset')
            
            # Parse model
            if 'model_path' in context and context['model_path']:
                model_metadata = self._parse_model(context['model_path'])
                artifacts_parsed.append('model')
            
            # Parse pipeline config
            if 'config_path' in context and context['config_path']:
                pipeline_config = self._parse_config(context['config_path'])
                artifacts_parsed.append('pipeline_config')
            
            execution_time = (time.time() - start_time) * 1000
            
            return ArtifactParsingOutput(
                agent_name=self.name,
                status='success',
                execution_time_ms=execution_time,
                dataset_metadata=dataset_metadata,
                model_metadata=model_metadata,
                pipeline_config=pipeline_config,
                upload_mode=upload_mode or 'none',
                artifacts_parsed=artifacts_parsed
            )
        
        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return ArtifactParsingOutput(
                agent_name=self.name,
                status='failed',
                execution_time_ms=execution_time,
                error_message=str(e),
                upload_mode='none',
                artifacts_parsed=[]
            )
    
    def _parse_dataset(self, dataset_path: Path, target_column: str = None) -> DatasetMetadata:
        """
        Parse and profile dataset.
        
        Args:
            dataset_path: Path to CSV file
            target_column: Target column name
        
        Returns:
            DatasetMetadata object
        """
        # Load dataset
        df = pd.read_csv(dataset_path)
        
        # Profile the dataset
        profile = self.data_profiler.profile_dataset(df, target_column)
        
        # Convert to DatasetMetadata
        return DatasetMetadata(
            row_count=profile['row_count'],
            column_count=profile['column_count'],
            column_names=profile['column_names'],
            column_types=profile['column_types'],
            missing_counts=profile['missing_counts'],
            unique_counts=profile['unique_counts'],
            numeric_columns=profile['numeric_columns'],
            categorical_columns=profile['categorical_columns'],
            datetime_columns=profile['datetime_columns'],
            target_column=profile.get('target_column'),
            feature_columns=profile.get('feature_columns', []),
            sample_size=profile['sample_size'],
            was_sampled=profile['was_sampled']
        )
    
    def _load_metadata(self, metadata_path: Path) -> DatasetMetadata:
        """
        Load pre-computed metadata.
        
        Args:
            metadata_path: Path to metadata JSON file
        
        Returns:
            DatasetMetadata object
        """
        metadata = self.data_profiler.load_profile(metadata_path)
        
        return DatasetMetadata(
            row_count=metadata['row_count'],
            column_count=metadata['column_count'],
            column_names=metadata['column_names'],
            column_types=metadata['column_types'],
            missing_counts=metadata['missing_counts'],
            unique_counts=metadata['unique_counts'],
            numeric_columns=metadata['numeric_columns'],
            categorical_columns=metadata['categorical_columns'],
            datetime_columns=metadata['datetime_columns'],
            target_column=metadata.get('target_column'),
            feature_columns=metadata.get('feature_columns', []),
            sample_size=metadata['sample_size'],
            was_sampled=metadata['was_sampled']
        )
    
    def _parse_model(self, model_path: Path) -> ModelMetadata:
        """
        Parse TensorFlow model.
        
        Args:
            model_path: Path to model file/directory
        
        Returns:
            ModelMetadata object
        """
        # Load model
        model = self.model_loader.load_model(model_path)
        
        # Extract metadata
        metadata = self.model_loader.extract_model_metadata(model, model_path)
        
        return ModelMetadata(
            model_format=metadata['model_format'],
            total_layers=metadata['total_layers'],
            layer_names=metadata['layer_names'],
            layer_types=metadata['layer_types'],
            input_shape=metadata['input_shape'],
            output_shape=metadata['output_shape'],
            total_parameters=metadata['total_parameters'],
            trainable_parameters=metadata['trainable_parameters'],
            optimizer=metadata.get('optimizer'),
            loss_function=metadata.get('loss_function'),
            metrics=metadata.get('metrics', []),
            activation_functions=metadata.get('activation_functions', {})
        )
    
    def _parse_config(self, config_path: Path) -> PipelineConfig:
        """
        Parse pipeline configuration.
        
        Args:
            config_path: Path to config JSON file
        
        Returns:
            PipelineConfig object
        """
        with open(config_path, 'r') as f:
            config_data = json.load(f)
        
        return PipelineConfig(
            preprocessing_steps=config_data.get('preprocessing', []),
            hyperparameters=config_data.get('hyperparameters', {}),
            feature_engineering=config_data.get('feature_engineering', []),
            validation_strategy=config_data.get('validation_strategy')
        )