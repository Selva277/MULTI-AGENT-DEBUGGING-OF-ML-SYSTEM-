"""Prompts module for ML Artifact Inspector."""

from .gemini_templates import (
    SYSTEM_INSTRUCTION,
    TEMPLATES,
    get_issue_explanation_prompt,
    get_findings_summary_prompt,
    get_question_answer_prompt,
    get_concept_explanation_prompt,
    get_recommendation_elaboration_prompt
)

__all__ = [
    'SYSTEM_INSTRUCTION',
    'TEMPLATES',
    'get_issue_explanation_prompt',
    'get_findings_summary_prompt',
    'get_question_answer_prompt',
    'get_concept_explanation_prompt',
    'get_recommendation_elaboration_prompt'
]