#!/usr/bin/env python3
"""
Generate Data Profile Script
Creates pre-computed metadata for large datasets (Mode B).

Usage:
    python generate_data_profile.py --input large_dataset.csv --output metadata.json --target target_column
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.data_profiler import DataProfiler
import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Generate metadata profile for large datasets"
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help="Path to input CSV file"
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help="Path to output metadata JSON file"
    )
    parser.add_argument(
        '--target',
        type=str,
        default=None,
        help="Name of target column (optional)"
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=100000,
        help="Sample size for large datasets (default: 100000)"
    )
    
    args = parser.parse_args()
    
    # Validate input file
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Error: Input file not found: {input_path}")
        sys.exit(1)
    
    print(f"\n📊 Generating data profile for: {input_path}")
    print(f"Target column: {args.target or 'None'}")
    print(f"Sample size: {args.sample_size}\n")
    
    try:
        # Load dataset
        print("Loading dataset...")
        df = pd.read_csv(input_path)
        print(f"✓ Loaded {len(df)} rows, {len(df.columns)} columns")
        
        # Create profiler
        profiler = DataProfiler(sample_size=args.sample_size)
        
        # Generate profile
        print("\nGenerating profile...")
        profile = profiler.profile_dataset(df, target_column=args.target)
        print(f"✓ Profile generated")
        
        # Save profile
        output_path = Path(args.output)
        profiler.save_profile(profile, output_path)
        print(f"✓ Profile saved to: {output_path}")
        
        # Show summary
        print(f"\n📈 Profile Summary:")
        print(f"  - Rows: {profile['row_count']:,}")
        print(f"  - Columns: {profile['column_count']}")
        print(f"  - Numeric columns: {len(profile['numeric_columns'])}")
        print(f"  - Categorical columns: {len(profile['categorical_columns'])}")
        print(f"  - Was sampled: {profile['was_sampled']}")
        if profile['was_sampled']:
            print(f"  - Sample size: {profile['sample_size']:,}")
        
        print(f"\n✅ Success! Upload {output_path} in Mode B")
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        sys.exit(1)


if __name__ == '__main__':
    main()