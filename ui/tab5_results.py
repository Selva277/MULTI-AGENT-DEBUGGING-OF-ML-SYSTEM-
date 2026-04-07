"""
Tab 5: Results & Gemini Chat
Displays inspection results and provides Gemini-powered explanations.
"""

import streamlit as st
from pathlib import Path
from crew.inspector_crew import InspectorCrew
from utils.gemini_client import GeminiClient
from utils.export_utils import ExportUtils
import json


def render():
    """Render results and chat tab."""
    st.header("📊 Inspection Results & AI Chat")
    
    # Run inspection button
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        run_button = st.button(
            "🚀 Run Complete Inspection",
            use_container_width=True,
            type="primary"
        )
    
    with col2:
        if st.session_state.inspection_report:
            export_format = st.selectbox("Export", ["JSON", "HTML"])
    
    with col3:
        if st.session_state.inspection_report and export_format:
            if st.button("📥 Export Report", use_container_width=True):
                _export_report(export_format)
    
    # Run inspection
    if run_button:
        _run_inspection()
    
    # Display results
    if st.session_state.inspection_report:
        _display_results()
        _display_gemini_chat()
    else:
        st.info("👆 Upload artifacts in previous tabs, then click 'Run Complete Inspection'")


def _run_inspection():
    """Run the inspection crew."""
    # Check if any artifacts uploaded
    if not st.session_state.uploaded_files:
        st.error("❌ No artifacts uploaded! Please upload at least a dataset in Tab 1.")
        return
    
    # Prepare artifacts dictionary
    artifacts = st.session_state.uploaded_files.copy()
    
    # Run inspection
    with st.spinner("🔄 Running inspection... This may take a few moments."):
        try:
            # Initialize crew if needed
            if not st.session_state.crew:
                st.session_state.crew = InspectorCrew()
            
            # Run inspection
            report = st.session_state.crew.inspect(artifacts)
            st.session_state.inspection_report = report
            
            st.success("✅ Inspection complete!")
            st.rerun()
            
        except Exception as e:
            st.error(f"❌ Inspection failed: {str(e)}")
            st.exception(e)


def _display_results():
    """Display inspection results."""
    report = st.session_state.inspection_report
    
    # Health Score Card
    st.markdown("### 🎯 Pipeline Health Score")
    
    score = report.pipeline_health_score
    score_color = "green" if score >= 70 else "orange" if score >= 50 else "red"
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Overall Health",
            f"{score:.0f}/100",
            delta=f"{'PASS' if report.deployment_ready else 'FAIL'}",
            delta_color="normal" if report.deployment_ready else "inverse"
        )
    
    with col2:
        st.metric("Total Issues", report.total_issues)
    
    with col3:
        st.metric(
            "Critical Issues",
            report.critical_issues,
            delta="BLOCKING" if report.critical_issues > 0 else "OK",
            delta_color="inverse" if report.critical_issues > 0 else "normal"
        )
    
    with col4:
        st.metric("Execution Time", f"{report.total_execution_time_ms:.0f}ms")
    
    # Score Breakdown
    st.markdown("### 📈 Score Breakdown")
    
    scores = report.root_cause_output.score_breakdown
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Data Quality", f"{scores.get('data_quality', 0):.1f}/50")
    with col2:
        st.metric("Model Architecture", f"{scores.get('model_architecture', 0):.1f}/30")
    with col3:
        st.metric("Feature Engineering", f"{scores.get('feature_engineering', 0):.1f}/20")
    
    st.divider()
    
    # Issues List
    st.markdown("### 🔍 Detected Issues")
    
    issues = report.root_cause_output.all_issues
    
    if not issues:
        st.success("✅ No issues detected! Your pipeline looks great.")
    else:
        # Filter by severity
        severity_filter = st.multiselect(
            "Filter by Severity:",
            ["critical", "high", "medium", "low", "info"],
            default=["critical", "high"]
        )
        
        filtered_issues = [
            issue for issue in issues
            if issue.severity_level.value in severity_filter
        ]
        
        for issue in filtered_issues:
            with st.expander(
                f"{'🔴' if issue.severity >= 80 else '🟠' if issue.severity >= 60 else '🟡'} "
                f"[{issue.severity_level.value.upper()}] {issue.message}",
                expanded=(issue.severity >= 80)
            ):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Category:** {issue.category.value.replace('_', ' ').title()}")
                    st.markdown(f"**Affected Component:** `{issue.affected_component}`")
                    st.markdown(f"**Rule Violated:** {issue.rule_violated}")
                    
                    if issue.detected_value:
                        st.markdown(f"**Detected:** {issue.detected_value}")
                    if issue.expected_value:
                        st.markdown(f"**Expected:** {issue.expected_value}")
                    
                    if issue.recommendation:
                        st.info(f"💡 **Recommendation:** {issue.recommendation}")
                
                with col2:
                    st.metric("Severity Score", f"{issue.severity}/100")
                    st.markdown(f"**Issue ID:** `{issue.issue_id}`")
    
    st.divider()
    
    # Recommendations
    st.markdown("### 💡 Recommendations")
    
    recommendations = report.root_cause_output.recommendations
    
    for rec in recommendations[:10]:  # Show top 10
        priority_emoji = {
            'CRITICAL': '🔴',
            'HIGH': '🟠',
            'MEDIUM': '🟡',
            'GENERAL': 'ℹ️'
        }.get(rec.get('priority', 'MEDIUM'), 'ℹ️')
        
        st.markdown(f"""
        {priority_emoji} **{rec.get('priority', 'MEDIUM')} Priority**  
        {rec.get('action', 'No action specified')}  
        *Impact: {rec.get('estimated_impact', 'Unknown')}*
        """)


def _display_gemini_chat():
    """Display Gemini chat interface."""
    st.divider()
    st.markdown("### 🤖 Ask Gemini About Your Results")
    
    st.info("💡 Gemini can explain issues, clarify recommendations, and answer questions about your inspection results.")
    
    # Initialize Gemini client
    try:
        if 'gemini_client' not in st.session_state:
            st.session_state.gemini_client = GeminiClient()
        
        gemini = st.session_state.gemini_client
        
        # Chat input
        user_question = st.text_input(
            "Ask a question:",
            placeholder="e.g., 'Why was feature leakage detected?' or 'How can I improve my score?'"
        )
        
        if user_question:
            with st.spinner("🤔 Gemini is thinking..."):
                # Prepare context
                report = st.session_state.inspection_report
                context = {
                    'pipeline_health_score': report.pipeline_health_score,
                    'total_issues': report.total_issues,
                    'critical_issues': report.critical_issues,
                    'deployment_ready': report.deployment_ready,
                    'issues': [issue.dict() for issue in report.root_cause_output.all_issues[:5]]
                }
                
                # Get answer
                answer = gemini.answer_question(user_question, context)
                
                st.markdown("**Gemini:**")
                st.markdown(answer)
        
        # Quick actions
        st.markdown("**Quick Questions:**")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📊 Explain my score"):
                with st.spinner("🤔 Gemini is thinking..."):
                    explanation = gemini.explain_findings(
                        [issue.dict() for issue in report.root_cause_output.all_issues],
                        report.pipeline_health_score
                    )
                    st.markdown(explanation)
        
        with col2:
            if st.button("🔍 Top issues"):
                critical = [i for i in report.root_cause_output.all_issues if i.severity >= 80]
                if critical:
                    with st.spinner("🤔 Gemini is thinking..."):
                        explanation = gemini.explain_issue(
                            critical[0].dict(),
                            context={'total_critical': len(critical)}
                        )
                        st.markdown(explanation)
                else:
                    st.success("No critical issues!")
        
        with col3:
            if st.button("💡 How to improve"):
                st.markdown("""
                **General Improvement Steps:**
                1. Address all critical issues first
                2. Fix data quality problems
                3. Remove feature leakage
                4. Validate model architecture
                5. Add proper preprocessing
                """)
    
    except ValueError as e:
        st.warning(f"⚠️ Gemini API not configured: {str(e)}")
        st.info("Add your GEMINI_API_KEY to .env file to enable chat features")


def _export_report(format_type: str):
    """Export report to file."""
    report = st.session_state.inspection_report
    exporter = ExportUtils()
    
    try:
        report_dict = report.dict()
        
        if format_type == "JSON":
            output_path = exporter.export_to_json(report_dict)
            st.success(f"✅ Report exported to: {output_path}")
            
            # Provide download
            with open(output_path, 'r') as f:
                st.download_button(
                    "📥 Download JSON",
                    f.read(),
                    f"inspection_report_{report.report_id}.json",
                    "application/json"
                )
        
        elif format_type == "HTML":
            output_path = exporter.export_to_html(report_dict)
            st.success(f"✅ Report exported to: {output_path}")
            
            # Provide download
            with open(output_path, 'r') as f:
                st.download_button(
                    "📥 Download HTML",
                    f.read(),
                    f"inspection_report_{report.report_id}.html",
                    "text/html"
                )
    
    except Exception as e:
        st.error(f"❌ Export failed: {str(e)}")