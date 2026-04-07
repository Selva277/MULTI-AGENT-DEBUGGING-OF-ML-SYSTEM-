"""
File upload and validation utilities.
Handles file size checks, format validation, and safe file operations.
"""

import os
import hashlib
from pathlib import Path
from typing import Optional, Tuple
import pandas as pd
import json

from config.settings import (
    MAX_DATASET_SIZE_MB,
    MAX_MODEL_SIZE_MB,
    MAX_CONFIG_SIZE_MB,
    UPLOAD_DIR,
    SUPPORTED_TF_FORMATS
)


class FileHandler:
    """Handles file upload validation and processing."""
    
    def __init__(self):
        """Initialize file handler and create upload directory."""
        self.upload_dir = Path(UPLOAD_DIR)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
    
    def validate_file_size(self, file_path: Path, max_size_mb: float) -> Tuple[bool, Optional[str]]:
        """
        Validate file size against maximum limit.
        
        Args:
            file_path: Path to file
            max_size_mb: Maximum allowed size in MB
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not file_path.exists():
            return False, f"File not found: {file_path}"
        
        file_size_mb = file_path.stat().st_size / (1024 * 1024)
        
        if file_size_mb > max_size_mb:
            return False, f"File size ({file_size_mb:.2f}MB) exceeds limit ({max_size_mb}MB)"
        
        return True, None
    
    def validate_dataset_file(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Validate dataset file (CSV format and size).
        
        Args:
            file_path: Path to dataset file
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check file extension
        if file_path.suffix.lower() not in ['.csv', '.tsv']:
            return False, "Dataset must be CSV or TSV format"
        
        # Check file size
        is_valid, error = self.validate_file_size(file_path, MAX_DATASET_SIZE_MB)
        if not is_valid:
            return False, error
        
        # Try to read first few rows
        try:
            pd.read_csv(file_path, nrows=5)
        except Exception as e:
            return False, f"Invalid CSV file: {str(e)}"
        
        return True, None
    
    def validate_metadata_file(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Validate metadata JSON file.
        
        Args:
            file_path: Path to metadata file
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if file_path.suffix.lower() != '.json':
            return False, "Metadata must be JSON format"
        
        # Check file size
        is_valid, error = self.validate_file_size(file_path, MAX_CONFIG_SIZE_MB)
        if not is_valid:
            return False, error
        
        # Try to parse JSON
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Check required fields
            required_fields = ['row_count', 'column_count', 'column_names', 'column_types']
            for field in required_fields:
                if field not in data:
                    return False, f"Missing required field in metadata: {field}"
        
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON: {str(e)}"
        except Exception as e:
            return False, f"Error reading metadata: {str(e)}"
        
        return True, None
    
    def validate_model_file(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Validate TensorFlow model file/directory.
        
        Args:
            file_path: Path to model file or directory
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check if it's a SavedModel directory
        if file_path.is_dir():
            saved_model_pb = file_path / "saved_model.pb"
            if not saved_model_pb.exists():
                return False, "Invalid SavedModel directory (missing saved_model.pb)"
            return True, None
        
        # Check file extension for .h5 or .keras
        if file_path.suffix.lower() not in ['.h5', '.keras']:
            return False, "Model must be .h5, .keras, or SavedModel directory"
        
        # Check file size
        is_valid, error = self.validate_file_size(file_path, MAX_MODEL_SIZE_MB)
        if not is_valid:
            return False, error
        
        return True, None
    
    def validate_config_file(self, file_path: Path) -> Tuple[bool, Optional[str]]:
        """
        Validate pipeline configuration JSON file.
        
        Args:
            file_path: Path to config file
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        if file_path.suffix.lower() != '.json':
            return False, "Config must be JSON format"
        
        # Check file size
        is_valid, error = self.validate_file_size(file_path, MAX_CONFIG_SIZE_MB)
        if not is_valid:
            return False, error
        
        # Try to parse JSON
        try:
            with open(file_path, 'r') as f:
                json.load(f)
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON: {str(e)}"
        except Exception as e:
            return False, f"Error reading config: {str(e)}"
        
        return True, None
    
    def compute_file_hash(self, file_path: Path) -> str:
        """
        Compute SHA256 hash of file for deduplication.
        
        Args:
            file_path: Path to file
        
        Returns:
            Hex digest of file hash
        """
        sha256_hash = hashlib.sha256()
        
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        
        return sha256_hash.hexdigest()
    
    def save_uploaded_file(self, uploaded_file, filename: str) -> Path:
        """
        Save uploaded file from Streamlit to upload directory.
        
        Args:
            uploaded_file: Streamlit UploadedFile object
            filename: Desired filename
        
        Returns:
            Path to saved file
        """
        file_path = self.upload_dir / filename
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        return file_path
    
    def cleanup_uploads(self):
        """Remove all files from upload directory."""
        if self.upload_dir.exists():
            for file_path in self.upload_dir.glob("*"):
                if file_path.is_file():
                    file_path.unlink()
