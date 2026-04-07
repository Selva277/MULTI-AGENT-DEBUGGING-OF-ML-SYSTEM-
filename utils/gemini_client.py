"""
Gemini API client for explanation and chat ONLY.
Strictly restricted from decision-making or validation.
"""

import google.generativeai as genai
from typing import Dict, Any, List, Optional
from config.settings import GEMINI_API_KEY, GEMINI_MODEL, GEMINI_TEMPERATURE, GEMINI_MAX_TOKENS


class GeminiClient:
    """
    Wrapper for Gemini API with strict usage restrictions.
    
    ALLOWED:
    - Explain agent findings in natural language
    - Answer user questions about detected issues
    - Clarify technical ML concepts
    - Provide educational content
    
    NOT ALLOWED:
    - Detect issues independently
    - Assign severity scores
    - Generate fix recommendations (that override agent outputs)
    - Make architectural decisions
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize Gemini client.
        
        Args:
            api_key: Gemini API key (defaults to config)
        """
        self.api_key = api_key or GEMINI_API_KEY
        
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not set. Please configure in .env file.")
        
        genai.configure(api_key=self.api_key)
        
        self.model = genai.GenerativeModel(GEMINI_MODEL)
        self.generation_config = {
            'temperature': GEMINI_TEMPERATURE,
            'max_output_tokens': GEMINI_MAX_TOKENS,
        }
        
        # System instruction to restrict Gemini behavior
        self.system_instruction = """
        You are an ML explainer assistant for the ML Artifact Inspector system.
        
        YOUR ROLE:
        - Explain validation findings in clear, natural language
        - Answer user questions about detected issues
        - Clarify ML concepts and terminology
        - Provide educational context
        
        STRICT RESTRICTIONS:
        - You CANNOT detect issues yourself
        - You CANNOT assign severity scores
        - You CANNOT override agent recommendations
        - You CANNOT make architectural decisions
        - You can ONLY explain what the rule-based agents have already detected
        
        When explaining issues:
        1. Use the provided context from agents
        2. Explain WHY the rule flagged the issue
        3. Describe the potential impact
        4. Clarify technical terms if needed
        5. ALWAYS defer to agent outputs - never contradict them
        
        Keep explanations concise, accurate, and helpful.
        """
    
    def explain_issue(self, issue: Dict[str, Any], context: Dict[str, Any] = None) -> str:
        """
        Generate natural language explanation of a detected issue.
        
        Args:
            issue: ValidationIssue dictionary
            context: Additional context (metadata, etc.)
        
        Returns:
            Human-readable explanation
        """
        prompt = f"""
        Explain this ML validation issue in simple terms:
        
        Issue Category: {issue.get('category')}
        Severity: {issue.get('severity')}/100 ({issue.get('severity_level')})
        Message: {issue.get('message')}
        Affected Component: {issue.get('affected_component')}
        Rule Violated: {issue.get('rule_violated')}
        Detected Value: {issue.get('detected_value')}
        Expected Value: {issue.get('expected_value')}
        
        Explain:
        1. What this issue means
        2. Why it was flagged
        3. What impact it could have
        
        Keep it concise (2-3 sentences).
        """
        
        if context:
            prompt += f"\n\nAdditional Context: {context}"
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=self.generation_config
            )
            return response.text
        except Exception as e:
            return f"Unable to generate explanation: {str(e)}"
    
    def explain_findings(self, all_issues: List[Dict[str, Any]], 
                        pipeline_health_score: float) -> str:
        """
        Generate summary explanation of all findings.
        
        Args:
            all_issues: List of all detected issues
            pipeline_health_score: Overall health score (0-100)
        
        Returns:
            Comprehensive summary explanation
        """
        # Organize issues by severity
        critical = [i for i in all_issues if i.get('severity', 0) >= 80]
        high = [i for i in all_issues if 60 <= i.get('severity', 0) < 80]
        medium = [i for i in all_issues if 40 <= i.get('severity', 0) < 60]
        
        prompt = f"""
        Summarize the ML pipeline inspection results:
        
        Overall Health Score: {pipeline_health_score}/100
        Total Issues Found: {len(all_issues)}
        - Critical Issues: {len(critical)}
        - High Severity: {len(high)}
        - Medium Severity: {len(medium)}
        
        Critical Issues:
        {self._format_issues_for_prompt(critical)}
        
        High Severity Issues:
        {self._format_issues_for_prompt(high)}
        
        Provide a concise summary:
        1. Overall assessment (2-3 sentences)
        2. Main concerns to address
        3. Whether this pipeline is production-ready
        
        Base your summary ONLY on the detected issues above. Do not add new issues.
        """
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=self.generation_config
            )
            return response.text
        except Exception as e:
            return f"Unable to generate summary: {str(e)}"
    
    def answer_question(self, question: str, inspection_context: Dict[str, Any]) -> str:
        """
        Answer user question about inspection results.
        
        Args:
            question: User's question
            inspection_context: Context from inspection (issues, scores, metadata)
        
        Returns:
            Answer to question
        """
        prompt = f"""
        User Question: {question}
        
        Inspection Context:
        {self._format_context_for_prompt(inspection_context)}
        
        Answer the user's question based ONLY on the inspection context provided.
        Do not make up new issues or recommendations.
        If the context doesn't contain enough information, say so.
        
        Keep your answer concise and helpful.
        """
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=self.generation_config
            )
            return response.text
        except Exception as e:
            return f"Unable to answer question: {str(e)}"
    
    def explain_ml_concept(self, concept: str) -> str:
        """
        Explain general ML concept (educational use).
        
        Args:
            concept: ML concept to explain
        
        Returns:
            Explanation of concept
        """
        prompt = f"""
        Explain this machine learning concept in simple terms:
        
        Concept: {concept}
        
        Provide a clear, concise explanation suitable for someone learning ML.
        Include:
        1. Definition
        2. Why it matters
        3. Common examples or use cases
        
        Keep it under 150 words.
        """
        
        try:
            response = self.model.generate_content(
                prompt,
                generation_config=self.generation_config
            )
            return response.text
        except Exception as e:
            return f"Unable to explain concept: {str(e)}"
    
    def _format_issues_for_prompt(self, issues: List[Dict[str, Any]]) -> str:
        """Format issues list for prompt."""
        if not issues:
            return "None"
        
        formatted = []
        for issue in issues[:5]:  # Limit to top 5 per category
            formatted.append(
                f"- {issue.get('message')} "
                f"(Component: {issue.get('affected_component')}, "
                f"Severity: {issue.get('severity')}/100)"
            )
        
        if len(issues) > 5:
            formatted.append(f"... and {len(issues) - 5} more")
        
        return "\n".join(formatted)
    
    def _format_context_for_prompt(self, context: Dict[str, Any]) -> str:
        """Format inspection context for prompt."""
        formatted = []
        
        for key, value in context.items():
            if isinstance(value, (list, dict)):
                formatted.append(f"{key}: {len(value)} items")
            else:
                formatted.append(f"{key}: {value}")
        
        return "\n".join(formatted)
