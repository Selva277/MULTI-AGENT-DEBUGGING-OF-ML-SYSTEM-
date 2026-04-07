#!/usr/bin/env python3
"""
Sample Config Generator
Creates example pipeline configuration files.

Usage:
    python sample_config_generator.py --output sample_config.json
"""

import argparse
import json
from pathlib import Path

def generate_sample_config():
    """Generate sample pipeline configuration."""
    return {
        "preprocessing": [
            "scaling",
            "encoding",
            "normalization"
        ],
        "hyperparameters": {
            "epochs": 50,
            "batch_size": 32,
            "optimizer": "adam",
            "learning_rate": 0.001,
            "loss": "categorical_crossentropy"
        },
        "feature_engineering": [
            "pca"
        ],
        "validation_strategy": "train_test_split"
    }

def main():
    parser = argparse.ArgumentParser(
        description="Generate sample pipeline configuration"
    )
    parser.add_argument(
        '--output',
        type=str,
        default='sample_config.json',
        help="Output file path (default: sample_config.json)"
    )
    
    args = parser.parse_args()
    
    config = generate_sample_config()
    
    output_path = Path(args.output)
    with open(output_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"✅ Sample config generated: {output_path}")
    print("\nContents:")
    print(json.dumps(config, indent=2))

if __name__ == '__main__':
    main()