"""Tab 3: Pipeline Configuration Upload"""

import streamlit as st
import json
from utils.file_handler import FileHandler

file_handler = FileHandler()

def render():
    st.header("⚙️ Pipeline Configuration")
    
    st.markdown("""
    Upload your pipeline configuration JSON file containing:
    - Preprocessing steps
    - Hyperparameters
    - Feature engineering steps
    """)
    
    # Show example
    with st.expander("📄 Example Config"):
        example = {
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
        st.json(example)
        
        if st.button("📥 Download Example"):
            st.download_button(
                "Download",
                json.dumps(example, indent=2),
                "example_config.json",
                "application/json"
            )
    
    # Upload
    uploaded_file = st.file_uploader(
        "Upload Config JSON",
        type=['json'],
        help="Upload pipeline configuration file"
    )
    
    if uploaded_file:
        file_path = file_handler.save_uploaded_file(uploaded_file, uploaded_file.name)
        is_valid, error = file_handler.validate_config_file(file_path)
        
        if is_valid:
            st.success(f"✅ Config uploaded: {uploaded_file.name}")
            st.session_state.uploaded_files['config_path'] = file_path
            
            with st.expander("📋 Preview Config"):
                with open(file_path, 'r') as f:
                    config = json.load(f)
                st.json(config)
        else:
            st.error(f"❌ Invalid config: {error}")
    else:
        st.info("👆 Upload a config JSON file (optional)")