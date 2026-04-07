"""
Tab 1: Dataset Upload (Hybrid Mode A + B)
Supports both raw CSV upload and pre-computed metadata.
"""

import streamlit as st
from pathlib import Path
from utils.file_handler import FileHandler

file_handler = FileHandler()


def render():
    """Render dataset upload tab."""
    st.header("📁 Dataset Upload")
    
    st.markdown("""
    Upload your dataset for analysis. Choose between two modes:
    - **Mode A (Raw Data)**: Upload CSV file directly (max 100MB)
    - **Mode B (Metadata)**: Upload pre-computed metadata JSON (for large datasets >100MB)
    """)
    
    # Mode selection
    upload_mode = st.radio(
        "Upload Mode:",
        ["Mode A: Raw CSV File", "Mode B: Pre-computed Metadata"],
        horizontal=True
    )
    
    if upload_mode == "Mode A: Raw CSV File":
        _render_mode_a()
    else:
        _render_mode_b()


def _render_mode_a():
    """Render Mode A: Raw CSV upload."""
    st.subheader("Mode A: Raw CSV Upload")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload CSV file (max 100MB)",
            type=['csv', 'tsv'],
            help="Upload your training dataset in CSV or TSV format"
        )
    
    with col2:
        target_column = st.text_input(
            "Target Column Name",
            help="Name of the target/label column for prediction",
            placeholder="e.g., 'target', 'label', 'price'"
        )
    
    if uploaded_file:
        # Save file
        file_path = file_handler.save_uploaded_file(uploaded_file, uploaded_file.name)
        
        # Validate
        is_valid, error = file_handler.validate_dataset_file(file_path)
        
        if is_valid:
            st.success(f"✅ File uploaded: {uploaded_file.name} ({uploaded_file.size / 1024 / 1024:.2f} MB)")
            
            # Store in session state
            st.session_state.uploaded_files['dataset_path'] = file_path
            st.session_state.uploaded_files['target_column'] = target_column
            st.session_state.uploaded_files['upload_mode'] = 'mode_a'
            
            # Show preview
            with st.expander("📋 Preview Data"):
                import pandas as pd
                df = pd.read_csv(file_path, nrows=10)
                st.dataframe(df)
                
                st.markdown(f"""
                **Dataset Info:**
                - Rows: {len(pd.read_csv(file_path))}
                - Columns: {len(df.columns)}
                - Columns: {', '.join(df.columns.tolist())}
                """)
        else:
            st.error(f"❌ Invalid file: {error}")
    else:
        st.info("👆 Upload a CSV file to get started")


def _render_mode_b():
    """Render Mode B: Metadata upload."""
    st.subheader("Mode B: Pre-computed Metadata Upload")
    
    st.info("""
    💡 **For large datasets (>100MB)**, generate metadata first using:
    ```bash
    python scripts/generate_data_profile.py --input large_dataset.csv --output metadata.json
    ```
    """)
    
    uploaded_file = st.file_uploader(
        "Upload Metadata JSON",
        type=['json'],
        help="Upload pre-computed metadata JSON file"
    )
    
    if uploaded_file:
        # Save file
        file_path = file_handler.save_uploaded_file(uploaded_file, uploaded_file.name)
        
        # Validate
        is_valid, error = file_handler.validate_metadata_file(file_path)
        
        if is_valid:
            st.success(f"✅ Metadata uploaded: {uploaded_file.name}")
            
            # Store in session state
            st.session_state.uploaded_files['metadata_path'] = file_path
            st.session_state.uploaded_files['upload_mode'] = 'mode_b'
            
            # Show preview
            with st.expander("📋 Preview Metadata"):
                import json
                with open(file_path, 'r') as f:
                    metadata = json.load(f)
                
                st.json(metadata)
        else:
            st.error(f"❌ Invalid metadata file: {error}")
    else:
        st.info("👆 Upload a metadata JSON file")