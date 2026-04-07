"""
Export utilities for generating PDF and HTML reports.
"""

import json
from pathlib import Path
from typing import Dict, Any
from datetime import datetime
from jinja2 import Template


class ExportUtils:
    """Generate and export inspection reports."""
    
    def __init__(self, output_dir: Path = None):
        """
        Initialize export utils.
        
        Args:
            output_dir: Directory to save exports (defaults to config OUTPUT_DIR)
        """
        from config.settings import OUTPUT_DIR
        self.output_dir = output_dir or OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def export_to_json(self, report_data: Dict[str, Any], filename: str = None) -> Path:
        """
        Export report to JSON file.
        
        Args:
            report_data: Report dictionary
            filename: Output filename (auto-generated if None)
        
        Returns:
            Path to exported file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"inspection_report_{timestamp}.json"
        
        output_path = self.output_dir / filename
        
        with open(output_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        return output_path
    
    def export_to_html(self, report_data: Dict[str, Any], filename: str = None) -> Path:
        """
        Export report to HTML file.
        
        Args:
            report_data: Report dictionary
            filename: Output filename (auto-generated if None)
        
        Returns:
            Path to exported file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"inspection_report_{timestamp}.html"
        
        output_path = self.output_dir / filename
        
        html_content = self._generate_html_report(report_data)
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        return output_path
    
    def _generate_html_report(self, report_data: Dict[str, Any]) -> str:
        """
        Generate HTML report from data.
        
        Args:
            report_data: Report dictionary
        
        Returns:
            HTML string
        """
        template = Template("""
<!DOCTYPE html>
<html>
<head>
    <title>ML Artifact Inspection Report</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 40px;
            background-color: #f5f5f5;
        }
        .container {
            background-color: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        h1 {
            color: #333;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 10px;
        }
        h2 {
            color: #555;
            margin-top: 30px;
        }
        .score {
            font-size: 48px;
            font-weight: bold;
            text-align: center;
            margin: 20px 0;
        }
        .score.pass { color: #4CAF50; }
        .score.fail { color: #f44336; }
        .summary {
            background-color: #f9f9f9;
            padding: 20px;
            border-left: 4px solid #2196F3;
            margin: 20px 0;
        }
        .issue {
            background-color: #fff;
            border: 1px solid #ddd;
            padding: 15px;
            margin: 10px 0;
            border-radius: 4px;
        }
        .issue.critical { border-left: 4px solid #f44336; }
        .issue.high { border-left: 4px solid #ff9800; }
        .issue.medium { border-left: 4px solid #ffc107; }
        .issue.low { border-left: 4px solid #8bc34a; }
        .severity-badge {
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            color: white;
            font-size: 12px;
            font-weight: bold;
        }
        .severity-critical { background-color: #f44336; }
        .severity-high { background-color: #ff9800; }
        .severity-medium { background-color: #ffc107; color: #333; }
        .severity-low { background-color: #8bc34a; }
        .metadata {
            background-color: #f5f5f5;
            padding: 15px;
            border-radius: 4px;
            margin: 20px 0;
        }
        .metadata-item {
            margin: 5px 0;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #4CAF50;
            color: white;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 ML Artifact Inspection Report</h1>
        
        <div class="metadata">
            <div class="metadata-item"><strong>Report ID:</strong> {{ report_id }}</div>
            <div class="metadata-item"><strong>Timestamp:</strong> {{ timestamp }}</div>
            <div class="metadata-item"><strong>Upload Mode:</strong> {{ upload_mode }}</div>
        </div>
        
        <h2>Pipeline Health Score</h2>
        <div class="score {{ 'pass' if deployment_ready else 'fail' }}">
            {{ pipeline_health_score }}/100
            <div style="font-size: 16px; margin-top: 10px;">
                {{ 'PASS ✓' if deployment_ready else 'FAIL ✗' }}
            </div>
        </div>
        
        <div class="summary">
            <h3>Summary</h3>
            <p><strong>Total Issues:</strong> {{ total_issues }}</p>
            <p><strong>Critical Issues:</strong> {{ critical_issues }}</p>
            <p><strong>Deployment Ready:</strong> {{ 'Yes ✓' if deployment_ready else 'No ✗' }}</p>
        </div>
        
        <h2>Score Breakdown</h2>
        <table>
            <tr>
                <th>Component</th>
                <th>Score</th>
            </tr>
            {% for component, score in score_breakdown.items() %}
            <tr>
                <td>{{ component.replace('_', ' ').title() }}</td>
                <td>{{ score }}</td>
            </tr>
            {% endfor %}
        </table>
        
        {% if issues %}
        <h2>Issues Detected</h2>
        {% for issue in issues %}
        <div class="issue {{ issue.severity_level }}">
            <span class="severity-badge severity-{{ issue.severity_level }}">
                {{ issue.severity_level.upper() }} ({{ issue.severity }}/100)
            </span>
            <h4>{{ issue.message }}</h4>
            <p><strong>Category:</strong> {{ issue.category.replace('_', ' ').title() }}</p>
            <p><strong>Affected Component:</strong> {{ issue.affected_component }}</p>
            <p><strong>Rule Violated:</strong> {{ issue.rule_violated }}</p>
            {% if issue.recommendation %}
            <p><strong>Recommendation:</strong> {{ issue.recommendation }}</p>
            {% endif %}
        </div>
        {% endfor %}
        {% endif %}
        
        <div style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #999; font-size: 12px;">
            Generated by ML Artifact Inspector
        </div>
    </div>
</body>
</html>
        """)
        
        # Extract issues from report data
        issues = []
        if 'root_cause_output' in report_data and 'all_issues' in report_data['root_cause_output']:
            issues = report_data['root_cause_output']['all_issues']
        
        # Extract score breakdown
        score_breakdown = {}
        if 'root_cause_output' in report_data and 'score_breakdown' in report_data['root_cause_output']:
            score_breakdown = report_data['root_cause_output']['score_breakdown']
        
        return template.render(
            report_id=report_data.get('report_id', 'N/A'),
            timestamp=report_data.get('timestamp', datetime.now().isoformat()),
            upload_mode=report_data.get('upload_mode', 'N/A'),
            pipeline_health_score=report_data.get('pipeline_health_score', 0),
            deployment_ready=report_data.get('deployment_ready', False),
            total_issues=report_data.get('total_issues', 0),
            critical_issues=report_data.get('critical_issues', 0),
            score_breakdown=score_breakdown,
            issues=issues
        )
    
    def export_to_pdf(self, report_data: Dict[str, Any], filename: str = None) -> Path:
        """
        Export report to PDF file (using HTML intermediate).
        Note: Requires wkhtmltopdf or similar tool for PDF conversion.
        
        Args:
            report_data: Report dictionary
            filename: Output filename (auto-generated if None)
        
        Returns:
            Path to exported file
        """
        # First generate HTML
        html_path = self.export_to_html(report_data, "temp_report.html")
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"inspection_report_{timestamp}.pdf"
        
        output_path = self.output_dir / filename
        
        # Note: For actual PDF conversion, would need to use a library like:
        # - weasyprint
        # - pdfkit (requires wkhtmltopdf)
        # - reportlab
        # For now, just copy HTML as placeholder
        
        import shutil
        shutil.copy(html_path, output_path.with_suffix('.html'))
        
        # Clean up temp file
        html_path.unlink()
        
        return output_path.with_suffix('.html')  # Return HTML version for now
