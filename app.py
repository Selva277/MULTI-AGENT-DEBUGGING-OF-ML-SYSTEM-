"""
Main Streamlit application for ML Artifact Inspector.
Entry point for the web interface.
"""

import streamlit as st
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import UI tabs
from ui import tab1_dataset, tab2_model, tab3_pipeline, tab4_logs, tab5_results

# Page configuration
st.set_page_config(
    page_title="ML Artifact Inspector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        border-bottom: 3px solid #1f77b4;
        margin-bottom: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem;
    }
    .success-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
    }
    .warning-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        color: #856404;
    }
    .error-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        color: #721c24;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'inspection_report' not in st.session_state:
    st.session_state.inspection_report = None
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = {}
if 'crew' not in st.session_state:
    st.session_state.crew = None

# Header
st.markdown('<div class="main-header">🔍 ML Artifact Inspector</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("ℹ️ About")
    st.markdown("""
    **ML Artifact Inspector** is a rule-based multi-agent system that inspects ML artifacts without retraining models.
    
    **Features:**
    - ✅ Data Quality Validation
    - ✅ Feature Leakage Detection  
    - ✅ Model Architecture Inspection
    - ✅ Pipeline Configuration Check
    - ✅ Health Score (0-100)
    - ✅ Deployment Recommendations
    
    **Powered by:**
    - 🤖 CrewAI (Multi-agent orchestration)
    - 🧠 Gemini (Explanations only)
    - 🎯 Rule-based validators
    """)
    
    st.divider()
    
    st.title("📊 Quick Stats")
    if st.session_state.inspection_report:
        report = st.session_state.inspection_report
        st.metric("Health Score", f"{report.pipeline_health_score:.0f}/100")
        st.metric("Total Issues", report.total_issues)
        st.metric("Critical Issues", report.critical_issues)
        st.metric("Deployment Ready", "✅ Yes" if report.deployment_ready else "❌ No")
    else:
        st.info("Upload artifacts and run inspection to see stats")
    
    st.divider()
    
    # Reset button
    if st.button("🔄 Reset All", use_container_width=True):
        st.session_state.inspection_report = None
        st.session_state.uploaded_files = {}
        st.session_state.crew = None
        st.rerun()

# Main tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📁 Dataset",
    "🤖 Model",
    "⚙️ Pipeline Config",
    "📝 Logs (Optional)",
    "📊 Results & Chat"
])

with tab1:
    tab1_dataset.render()

with tab2:
    tab2_model.render()

with tab3:
    tab3_pipeline.render()

with tab4:
    tab4_logs.render()

with tab5:
    tab5_results.render()

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <small>ML Artifact Inspector v1.0 | Built with Streamlit, CrewAI & Gemini | 
    <a href='https://github.com/yourusername/ml-artifact-inspector' target='_blank'>Documentation</a>
    </small>
</div>
""", unsafe_allow_html=True)