"""
Inspector Crew - CrewAI orchestration for ML artifact inspection.
Coordinates agents in phases for systematic analysis.
"""

from typing import Dict, Any
import time
from datetime import datetime
import uuid

from agents import (
    ArtifactParsingAgent,
    DataValidationAgent,
    FeatureAnalysisAgent,
    ModelConfigAgent,
    RootCauseAgent
)
from schemas.agent_output import InspectionReport


class InspectorCrew:
    """
    Orchestrates multi-agent inspection workflow.
    
    Execution Flow:
    - Phase 1 (Parallel): Artifact Parsing
    - Phase 2 (Parallel): Data Validation + Model Config
    - Phase 3 (Sequential): Feature Analysis
    - Phase 4 (Aggregation): Root Cause Analysis
    """
    
    def __init__(self):
        """Initialize inspector crew with all agents."""
        self.parsing_agent = ArtifactParsingAgent()
        self.data_agent = DataValidationAgent()
        self.feature_agent = FeatureAnalysisAgent()
        self.model_agent = ModelConfigAgent()
        self.root_cause_agent = RootCauseAgent()
        
        self.agents_executed = []
    
    def inspect(self, artifacts: Dict[str, Any]) -> InspectionReport:
        """
        Run complete inspection workflow.
        
        Args:
            artifacts: Dictionary containing:
                - dataset_path: Path to dataset (optional)
                - metadata_path: Path to metadata JSON (optional)
                - model_path: Path to model (optional)
                - config_path: Path to config JSON (optional)
                - target_column: Target column name (optional)
        
        Returns:
            InspectionReport with complete analysis
        """
        crew_start_time = time.time()
        report_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().isoformat()
        
        # Determine what artifacts were uploaded
        artifacts_uploaded = {
            'dataset': bool(artifacts.get('dataset_path') or artifacts.get('metadata_path')),
            'model': bool(artifacts.get('model_path')),
            'config': bool(artifacts.get('config_path'))
        }
        
        upload_mode = 'raw_data' if artifacts.get('dataset_path') else 'metadata_only'
        
        print("\n" + "="*80)
        print("ML ARTIFACT INSPECTOR - STARTING INSPECTION")
        print("="*80)
        print(f"Report ID: {report_id}")
        print(f"Timestamp: {timestamp}")
        print(f"Upload Mode: {upload_mode}")
        print(f"Artifacts: {artifacts_uploaded}")
        print("="*80 + "\n")
        
        # PHASE 1: Artifact Parsing
        print("📦 PHASE 1: Artifact Parsing")
        parsing_output = self.parsing_agent.execute(artifacts)
        self.agents_executed.append(self.parsing_agent.name)
        print(f"   ✓ {self.parsing_agent.name} completed in {parsing_output.execution_time_ms:.0f}ms")
        
        if parsing_output.status == 'success':
            print(f"   Parsed: {', '.join(parsing_output.artifacts_parsed)}\n")
        else:
            print(f"   ⚠ Warning: {parsing_output.error_message}\n")
        
        if parsing_output.status != 'success':
            print(f"\n⚠️ WARNING: Artifact parsing had issues: {parsing_output.error_message}")
            print("Continuing with limited inspection...\n")
        
        # PHASE 2: Parallel Validation
        print("🔍 PHASE 2: Parallel Validation (Data + Model)")
        
        # Prepare context for validation agents
        validation_context = {
            'dataset_metadata': parsing_output.dataset_metadata,
            'dataset_path': artifacts.get('dataset_path'),
            'model_metadata': parsing_output.model_metadata,
            'model_path': artifacts.get('model_path'),
            'pipeline_config': parsing_output.pipeline_config
        }
        
        # Run data validation
        data_output = None
        if parsing_output.dataset_metadata:
            try:
                data_output = self.data_agent.execute(validation_context)
                self.agents_executed.append(self.data_agent.name)
                print(f"   ✓ {self.data_agent.name} completed in {data_output.execution_time_ms:.0f}ms")
                if data_output.status == 'success':
                    print(f"     Issues found: {len(data_output.issues)}, Score: {data_output.data_quality_score}/100")
                else:
                    print(f"     ⚠ Warning: {data_output.error_message}")
            except Exception as e:
                print(f"   ⚠ Data validation skipped: {str(e)}")
        
        # Run model validation
        model_output = None
        if parsing_output.model_metadata or parsing_output.pipeline_config:
            try:
                model_output = self.model_agent.execute(validation_context)
                self.agents_executed.append(self.model_agent.name)
                print(f"   ✓ {self.model_agent.name} completed in {model_output.execution_time_ms:.0f}ms")
                if model_output.status == 'success':
                    print(f"     Issues found: {len(model_output.issues)}, Score: {model_output.model_quality_score}/100")
                else:
                    print(f"     ⚠ Warning: {model_output.error_message}")
            except Exception as e:
                print(f"   ⚠ Model validation skipped: {str(e)}")
        
        print()
        
        # PHASE 3: Feature Analysis
        print("🎯 PHASE 3: Feature Analysis (Leakage Detection)")
        feature_output = None
        if parsing_output.dataset_metadata:
            try:
                feature_output = self.feature_agent.execute(validation_context)
                self.agents_executed.append(self.feature_agent.name)
                print(f"   ✓ {self.feature_agent.name} completed in {feature_output.execution_time_ms:.0f}ms")
                if feature_output.status == 'success':
                    print(f"     Leakage detected: {feature_output.leakage_detected}")
                    print(f"     Issues found: {len(feature_output.issues)}, Score: {feature_output.feature_quality_score}/100")
                else:
                    print(f"     ⚠ Warning: {feature_output.error_message}")
            except Exception as e:
                print(f"   ⚠ Feature analysis skipped: {str(e)}")
        
        print()
        
        # PHASE 4: Root Cause Analysis
        print("📊 PHASE 4: Root Cause Analysis & Recommendations")
        
        root_cause_context = {
            'data_validation_output': data_output,
            'feature_analysis_output': feature_output,
            'model_config_output': model_output,
            'pipeline_config': parsing_output.pipeline_config
        }
        
        root_cause_output = self.root_cause_agent.execute(root_cause_context)
        self.agents_executed.append(self.root_cause_agent.name)
        print(f"   ✓ {self.root_cause_agent.name} completed in {root_cause_output.execution_time_ms:.0f}ms")
        print(f"     Pipeline Health Score: {root_cause_output.pipeline_health_score}/100")
        print(f"     Deployment Ready: {root_cause_output.deployment_ready}")
        print(f"     Total Issues: {len(root_cause_output.all_issues)}")
        print(f"     Critical Issues: {root_cause_output.blocking_issues_count}")
        
        # Calculate total execution time
        total_execution_time = (time.time() - crew_start_time) * 1000
        
        print("\n" + "="*80)
        print(f"INSPECTION COMPLETE - Total Time: {total_execution_time:.0f}ms")
        print("="*80 + "\n")
        
        # Count issues by severity
        total_issues = len(root_cause_output.all_issues)
        critical_issues = sum(1 for issue in root_cause_output.all_issues if issue.severity >= 80)
        
        # Build inspection report
        report = InspectionReport(
            report_id=report_id,
            timestamp=timestamp,
            artifacts_uploaded=artifacts_uploaded,
            upload_mode=upload_mode,
            parsing_output=parsing_output,
            data_validation_output=data_output,
            feature_analysis_output=feature_output,
            model_config_output=model_output,
            root_cause_output=root_cause_output,
            pipeline_health_score=root_cause_output.pipeline_health_score,
            deployment_ready=root_cause_output.deployment_ready,
            total_issues=total_issues,
            critical_issues=critical_issues,
            total_execution_time_ms=total_execution_time,
            agents_executed=self.agents_executed
        )
        
        return report
    
    def get_status(self) -> Dict[str, Any]:
        """Get current crew status."""
        return {
            'agents_available': [
                self.parsing_agent.name,
                self.data_agent.name,
                self.feature_agent.name,
                self.model_agent.name,
                self.root_cause_agent.name
            ],
            'agents_executed': self.agents_executed,
            'ready': True
        }