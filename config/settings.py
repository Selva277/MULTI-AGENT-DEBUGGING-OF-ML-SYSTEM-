"""
Global configuration settings for ML Artifact Inspector.
All thresholds and limits are defined here for easy modification.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
UPLOAD_DIR = PROJECT_ROOT / "uploads"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
ASSETS_DIR = PROJECT_ROOT / "assets"

# File size limits (in MB)
MAX_DATASET_SIZE_MB = 100
MAX_MODEL_SIZE_MB = 500
MAX_CONFIG_SIZE_MB = 1

# Data sampling settings
AUTO_SAMPLE_THRESHOLD = 1_000_000  # Auto-sample if rows > 1M
SAMPLE_SIZE = 100_000  # Number of rows to sample

# Validation thresholds
MISSING_VALUE_THRESHOLD = 0.3  # Flag if >30% missing
CLASS_IMBALANCE_RATIO = 0.1  # Flag if minority class <10%
CORRELATION_THRESHOLD = 0.95  # Feature-target correlation for leakage
OUTLIER_IQR_MULTIPLIER = 3.0  # IQR multiplier for outlier detection
HIGH_CARDINALITY_THRESHOLD = 50  # Flag if categorical has >50 unique values

# Feature leakage detection patterns
LEAKAGE_PATTERNS = {
    "id_columns": ["id", "_id", "uuid", "key", "index"],
    "customer_patterns": ["customer_id", "user_id", "account_id", "client_id"],
    "transaction_patterns": ["transaction_id", "order_id", "payment_id", "invoice_id"],
    "time_patterns": ["created_at", "updated_at", "timestamp", "date_created"]
}

# Model validation settings
SUPPORTED_TF_FORMATS = [".h5", ".keras", "saved_model"]
MIN_LAYERS = 1
MAX_LAYERS = 1000
RECOMMENDED_EPOCHS_MIN = 10
RECOMMENDED_EPOCHS_MAX = 500

# Pipeline health scoring weights
SCORING_WEIGHTS = {
    "data_quality": 50,
    "model_architecture": 30,
    "feature_engineering": 20,
    "training_config_bonus": 10  # Bonus points if config provided
}

# Severity scoring thresholds
SEVERITY_CRITICAL = 80  # Block deployment
SEVERITY_HIGH = 60
SEVERITY_MEDIUM = 40
SEVERITY_LOW = 20

# Deployment criteria
PIPELINE_HEALTH_PASSING_SCORE = 70

# Gemini API settings
GEMINI_MODEL = "gemini-pro"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_TEMPERATURE = 0.3  # Low temperature for consistent explanations
GEMINI_MAX_TOKENS = 1024

# CrewAI settings
AGENT_VERBOSE = True
AGENT_MEMORY = False  # Disabled for deterministic behavior

# Export settings
EXPORT_FORMATS = ["pdf", "html", "json"]
REPORT_TEMPLATE_PATH = PROJECT_ROOT / "templates" / "report_template.html"

# Logging
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
