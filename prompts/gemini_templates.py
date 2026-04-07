"""
Gemini prompt templates with strict usage restrictions.
Templates ensure Gemini is used only for explanation, not decision-making.
"""

SYSTEM_INSTRUCTION = """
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


def get_issue_explanation_prompt(issue: dict, context: dict = None) -> str:
    """
    Generate prompt for explaining a single issue.
    
    Args:
        issue: ValidationIssue dictionary
        context: Additional context
    
    Returns:
        Formatted prompt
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
2. Why it was flagged by the rule-based detector
3. What impact it could have on model performance

Keep it concise (2-3 sentences).
"""
    
    if context:
        prompt += f"\n\nAdditional Context: {context}"
    
    return prompt


def get_findings_summary_prompt(all_issues: list, pipeline_health_score: float) -> str:
    """
    Generate prompt for summarizing all findings.
    
    Args:
        all_issues: List of all ValidationIssue dictionaries
        pipeline_health_score: Overall health score
    
    Returns:
        Formatted prompt
    """
    # Organize by severity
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
{_format_issues_list(critical)}

High Severity Issues:
{_format_issues_list(high)}

Provide a concise summary:
1. Overall assessment (2-3 sentences)
2. Main concerns to address
3. Whether this pipeline is production-ready

Base your summary ONLY on the detected issues above. Do not add new issues.
"""
    
    return prompt


def get_question_answer_prompt(question: str, inspection_context: dict) -> str:
    """
    Generate prompt for answering user questions.
    
    Args:
        question: User's question
        inspection_context: Context from inspection
    
    Returns:
        Formatted prompt
    """
    prompt = f"""
User Question: {question}

Inspection Context:
{_format_context(inspection_context)}

Answer the user's question based ONLY on the inspection context provided.
Do not make up new issues or recommendations.
If the context doesn't contain enough information, say so.

Keep your answer concise and helpful.
"""
    
    return prompt


def get_concept_explanation_prompt(concept: str) -> str:
    """
    Generate prompt for explaining ML concepts.
    
    Args:
        concept: ML concept to explain
    
    Returns:
        Formatted prompt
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
    
    return prompt


def get_recommendation_elaboration_prompt(recommendation: dict) -> str:
    """
    Generate prompt for elaborating on a recommendation.
    
    Args:
        recommendation: Recommendation dictionary
    
    Returns:
        Formatted prompt
    """
    prompt = f"""
Elaborate on this recommendation from the ML Artifact Inspector:

Priority: {recommendation.get('priority')}
Action: {recommendation.get('action')}
Affected Component: {recommendation.get('affected_component')}
Category: {recommendation.get('category')}
Estimated Impact: {recommendation.get('estimated_impact')}

Provide:
1. Step-by-step guidance on how to implement this recommendation
2. Explanation of why this will improve the pipeline
3. Any potential trade-offs or considerations

Keep it practical and actionable (3-4 sentences).
"""
    
    return prompt


def _format_issues_list(issues: list) -> str:
    """Format issues list for prompt."""
    if not issues:
        return "None"
    
    formatted = []
    for issue in issues[:5]:  # Limit to top 5
        formatted.append(
            f"- {issue.get('message')} "
            f"(Component: {issue.get('affected_component')}, "
            f"Severity: {issue.get('severity')}/100)"
        )
    
    if len(issues) > 5:
        formatted.append(f"... and {len(issues) - 5} more")
    
    return "\n".join(formatted)


def _format_context(context: dict) -> str:
    """Format inspection context for prompt."""
    formatted = []
    
    for key, value in context.items():
        if isinstance(value, (list, dict)):
            formatted.append(f"{key}: {len(value)} items")
        else:
            formatted.append(f"{key}: {value}")
    
    return "\n".join(formatted)


# Pre-configured prompt templates
TEMPLATES = {
    'issue_explanation': get_issue_explanation_prompt,
    'findings_summary': get_findings_summary_prompt,
    'question_answer': get_question_answer_prompt,
    'concept_explanation': get_concept_explanation_prompt,
    'recommendation_elaboration': get_recommendation_elaboration_prompt
}