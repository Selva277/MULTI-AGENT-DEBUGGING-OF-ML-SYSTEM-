"""
Tab 2: Model Upload
Supports .h5, .keras, and SavedModel formats.
"""


import streamlit as st
from pathlib import Path
from utils.file_handler import FileHandler
import zipfile
import tempfile
import shutil

file_handler = FileHandler()


def render():
    """Render model upload tab."""
    st.header("🤖 Model Upload")
    
    st.markdown("""
    Upload your trained TensorFlow model for architecture inspection.
    
    **Supported Formats:**
    - `.h5` files (Keras HDF5 format)
    - `.keras` files (Keras native format)
    - `SavedModel` directory (as ZIP file)
    """)
    
    # File format selection
    model_format = st.radio(
        "Model Format:",
        [".h5 / .keras File", "SavedModel (ZIP)"],
        horizontal=True
    )
    
    if model_format == ".h5 / .keras File":
        _render_file_upload()
    else:
        _render_savedmodel_upload()


def _render_file_upload():
    """Render .h5/.keras file upload."""
    uploaded_file = st.file_uploader(
        "Upload Model File",
        type=['h5', 'keras'],
        help="Upload your Keras model file (max 500MB)"
    )
    
    if uploaded_file:
        # Save file
        file_path = file_handler.save_uploaded_file(uploaded_file, uploaded_file.name)
        
        # Validate
        is_valid, error = file_handler.validate_model_file(file_path)
        
        if is_valid:
            st.success(f"✅ Model uploaded: {uploaded_file.name} ({uploaded_file.size / 1024 / 1024:.2f} MB)")
            
            # Store in session state
            st.session_state.uploaded_files['model_path'] = file_path
            
            # Try to load and show info
            with st.expander("📋 Model Info"):
                try:
                    from utils.model_loader import ModelLoader
                    loader = ModelLoader()
                    model = loader.load_model(file_path)
                    metadata = loader.extract_model_metadata(model, file_path)
                    
                    st.markdown(f"""
                    **Model Architecture:**
                    - Format: {metadata['model_format']}
                    - Total Layers: {metadata['total_layers']}
                    - Total Parameters: {metadata['total_parameters']:,}
                    - Trainable Parameters: {metadata['trainable_parameters']:,}
                    - Input Shape: {metadata['input_shape']}
                    - Output Shape: {metadata['output_shape']}
                    """)
                    
                    if metadata.get('optimizer'):
                        st.markdown(f"- Optimizer: {metadata['optimizer']}")
                    if metadata.get('loss_function'):
                        st.markdown(f"- Loss Function: {metadata['loss_function']}")
                    
                except Exception as e:
                    st.warning(f"Could not load model details: {str(e)}")
        else:
            st.error(f"❌ Invalid model file: {error}")
    else:
        st.info("👆 Upload a model file to get started")


def _render_savedmodel_upload():
    """Render SavedModel directory upload (as ZIP)."""
    st.info("📦 SavedModel directories should be zipped before upload")
    
    uploaded_file = st.file_uploader(
        "Upload SavedModel ZIP",
        type=['zip'],
        help="Upload your SavedModel directory as a ZIP file"
    )
    
    if uploaded_file:
        # Create temp directory for extraction
        temp_dir = Path(tempfile.mkdtemp())
        zip_path = temp_dir / uploaded_file.name
        
        # Save ZIP
        with open(zip_path, 'wb') as f:
            f.write(uploaded_file.getbuffer())
        
        # Extract
        extract_dir = temp_dir / "model"
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        
        # Find SavedModel directory (should contain saved_model.pb)
        model_dir = None
        for root, dirs, files in extract_dir.walk():
            if 'saved_model.pb' in files:
                model_dir = Path(root)
                break
        
        if model_dir:
            # Copy to uploads directory
            final_model_dir = file_handler.upload_dir / "saved_model"
            if final_model_dir.exists():
                shutil.rmtree(final_model_dir)
            shutil.copytree(model_dir, final_model_dir)
            
            st.success(f"✅ SavedModel uploaded and extracted")
            
            # Store in session state
            st.session_state.uploaded_files['model_path'] = final_model_dir
            
            # Show info
            with st.expander("📋 Model Info"):
                try:
                    from utils.model_loader import ModelLoader
                    loader = ModelLoader()
                    model = loader.load_model(final_model_dir)
                    metadata = loader.extract_model_metadata(model, final_model_dir)
                    
                    st.markdown(f"""
                    **Model Architecture:**
                    - Format: SavedModel
                    - Total Layers: {metadata['total_layers']}
                    - Total Parameters: {metadata['total_parameters']:,}
                    - Input Shape: {metadata['input_shape']}
                    - Output Shape: {metadata['output_shape']}
                    """)
                except Exception as e:
                    st.warning(f"Could not load model details: {str(e)}")
        else:
            st.error("❌ Invalid SavedModel ZIP: could not find saved_model.pb")
    else:
        st.info("👆 Upload a SavedModel ZIP file")