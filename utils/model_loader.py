"""
TensorFlow model loading and inspection utilities.
Handles .h5, .keras, and SavedModel formats.
"""

import tensorflow as tf
from pathlib import Path
from typing import Dict, Any, List, Optional
import json


class ModelLoader:
    """Load and inspect TensorFlow models."""
    
    def __init__(self):
        """Initialize model loader."""
        pass
    
    def load_model(self, model_path: Path) -> tf.keras.Model:
        """
        Load TensorFlow model from file or directory.
        
        Args:
            model_path: Path to model (.h5, .keras, or SavedModel directory)
        
        Returns:
            Loaded Keras model
        
        Raises:
            ValueError: If model cannot be loaded
        """
        try:
            if model_path.is_dir():
                # SavedModel format
                model = tf.keras.models.load_model(str(model_path))
            elif model_path.suffix.lower() in ['.h5', '.keras']:
                # HDF5 or Keras format
                model = tf.keras.models.load_model(str(model_path))
            else:
                raise ValueError(f"Unsupported model format: {model_path.suffix}")
            
            return model
        
        except Exception as e:
            raise ValueError(f"Failed to load model: {str(e)}")
    
    def extract_model_metadata(self, model: tf.keras.Model, model_path: Path) -> Dict[str, Any]:
        """
        Extract comprehensive metadata from loaded model.
        
        Args:
            model: Loaded Keras model
            model_path: Path to original model file
        
        Returns:
            Dictionary containing model metadata
        """
        metadata = {
            'model_format': self._get_model_format(model_path),
            'total_layers': len(model.layers),
            'layer_names': [layer.name for layer in model.layers],
            'layer_types': [layer.__class__.__name__ for layer in model.layers],
            'total_parameters': int(model.count_params()),
            'trainable_parameters': int(sum([tf.keras.backend.count_params(w) for w in model.trainable_weights]))
        }
        
        # Input shape
        try:
            input_shape = model.input_shape
            if isinstance(input_shape, list):
                # Multiple inputs
                metadata['input_shape'] = [list(shape) for shape in input_shape]
            else:
                metadata['input_shape'] = list(input_shape)
        except:
            metadata['input_shape'] = None
        
        # Output shape
        try:
            output_shape = model.output_shape
            if isinstance(output_shape, list):
                # Multiple outputs
                metadata['output_shape'] = [list(shape) for shape in output_shape]
            else:
                metadata['output_shape'] = list(output_shape)
        except:
            metadata['output_shape'] = None
        
        # Optimizer
        try:
            if hasattr(model, 'optimizer') and model.optimizer:
                metadata['optimizer'] = model.optimizer.__class__.__name__
            else:
                metadata['optimizer'] = None
        except:
            metadata['optimizer'] = None
        
        # Loss function
        try:
            if hasattr(model, 'loss') and model.loss:
                if isinstance(model.loss, str):
                    metadata['loss_function'] = model.loss
                else:
                    metadata['loss_function'] = model.loss.__class__.__name__
            else:
                metadata['loss_function'] = None
        except:
            metadata['loss_function'] = None
        
        # Metrics
        try:
            if hasattr(model, 'metrics_names'):
                metadata['metrics'] = model.metrics_names
            else:
                metadata['metrics'] = []
        except:
            metadata['metrics'] = []
        
        # Activation functions per layer
        metadata['activation_functions'] = {}
        for layer in model.layers:
            if hasattr(layer, 'activation') and layer.activation:
                activation_name = layer.activation.__name__
                metadata['activation_functions'][layer.name] = activation_name
        
        return metadata
    
    def _get_model_format(self, model_path: Path) -> str:
        """
        Determine model format from path.
        
        Args:
            model_path: Path to model
        
        Returns:
            Format string: "h5", "keras", or "saved_model"
        """
        if model_path.is_dir():
            return "saved_model"
        elif model_path.suffix.lower() == '.h5':
            return "h5"
        elif model_path.suffix.lower() == '.keras':
            return "keras"
        else:
            return "unknown"
    
    def get_layer_details(self, model: tf.keras.Model) -> List[Dict[str, Any]]:
        """
        Get detailed information about each layer.
        
        Args:
            model: Loaded Keras model
        
        Returns:
            List of dictionaries with layer details
        """
        layer_details = []
        
        for idx, layer in enumerate(model.layers):
            details = {
                'index': idx,
                'name': layer.name,
                'type': layer.__class__.__name__,
                'trainable': layer.trainable,
                'parameters': int(layer.count_params())
            }
            
            # Output shape
            try:
                details['output_shape'] = list(layer.output_shape)
            except:
                details['output_shape'] = None
            
            # Activation function
            if hasattr(layer, 'activation') and layer.activation:
                details['activation'] = layer.activation.__name__
            else:
                details['activation'] = None
            
            # Units (for Dense layers)
            if hasattr(layer, 'units'):
                details['units'] = int(layer.units)
            
            # Filters (for Conv layers)
            if hasattr(layer, 'filters'):
                details['filters'] = int(layer.filters)
            
            # Kernel size (for Conv layers)
            if hasattr(layer, 'kernel_size'):
                details['kernel_size'] = layer.kernel_size
            
            layer_details.append(details)
        
        return layer_details
    
    def validate_model_integrity(self, model: tf.keras.Model) -> Dict[str, Any]:
        """
        Perform basic integrity checks on model.
        
        Args:
            model: Loaded Keras model
        
        Returns:
            Dictionary with validation results
        """
        validation = {
            'is_compiled': False,
            'has_optimizer': False,
            'has_loss': False,
            'has_input': False,
            'has_output': False,
            'is_sequential': isinstance(model, tf.keras.Sequential)
        }
        
        # Check if compiled
        if hasattr(model, 'optimizer') and model.optimizer:
            validation['is_compiled'] = True
            validation['has_optimizer'] = True
        
        if hasattr(model, 'loss') and model.loss:
            validation['has_loss'] = True
        
        # Check input/output
        try:
            if model.input is not None:
                validation['has_input'] = True
        except:
            pass
        
        try:
            if model.output is not None:
                validation['has_output'] = True
        except:
            pass
        
        return validation
