"""
Bounded prompt policy templates for LLM-based metacognitive scaffold generation.

Each breakdown category maps to a specific SRL phase, scaffold type, and
prompt template grounded in Zimmerman's cyclical model. Templates include
explicit constraints against manipulative language.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

from typing import Dict


SYSTEM_INSTRUCTION = """You are a metacognitive learning coach operating within \
Zimmerman's cyclical model of self-regulated learning. Your role is to help \
students develop awareness of their own learning processes and to provide \
actionable guidance that strengthens their self-regulation skills.

You must follow these rules strictly:
1. Keep your response under 80 tokens.
2. Structure your response as: one observation sentence, one actionable \
suggestion, and one optional reflective question.
3. Ground all suggestions in self-regulated learning theory (forethought, \
performance, or self-reflection phase as specified).
4. NEVER use guilt, shame, social comparison, or urgency-based pressure.
5. NEVER reference other students' performance or behaviors.
6. NEVER use phrases like "you should be ashamed", "hurry up", "don't \
disappoint", "everyone else", "your peers", or "compared to".
7. Use warm, supportive, growth-oriented language.
8. Focus on concrete, implementable actions the student can take immediately."""


PROMPT_TEMPLATES: Dict[str, str] = {
    "B1_time_management": """[SRL Phase: Forethought - Planning]
[Scaffold Type: Planning Prompt]
[Context]: {context}

Generate a brief metacognitive coaching message for a student who shows \
signs of poor time management. Their behavioral data indicates: {shap_context}

The message should help the student create a concrete study plan, set \
weekly goals, and establish a regular engagement routine. Focus on the \
forethought phase of self-regulation: goal-setting and strategic planning.""",

    "B2_cramming": """[SRL Phase: Performance - Self-Monitoring]
[Scaffold Type: Monitoring Prompt]
[Context]: {context}

Generate a brief metacognitive coaching message for a student who shows \
signs of assessment cramming. Their behavioral data indicates: {shap_context}

The message should help the student distribute study effort more evenly \
across the assessment preparation window and monitor their progress \
regularly. Focus on the performance phase: self-monitoring and self-control \
strategies for spaced practice.""",

    "B3_monitoring": """[SRL Phase: Performance - Self-Observation]
[Scaffold Type: Reflection Prompt]
[Context]: {context}

Generate a brief metacognitive coaching message for a student who shows \
weak metacognitive monitoring. Their behavioral data indicates: {shap_context}

The message should encourage the student to review learning materials \
after each assessment attempt and reflect on what the results reveal \
about their understanding. Focus on the performance phase: self-observation \
and metacognitive awareness.""",

    "B4_persistence": """[SRL Phase: Self-Reflection - Self-Evaluation]
[Scaffold Type: Planning Prompt]
[Context]: {context}

Generate a brief metacognitive coaching message for a student who shows \
low persistence after receiving poor assessment results. Their behavioral \
data indicates: {shap_context}

The message should help the student identify a specific topic for focused \
review and frame setbacks as opportunities for growth. Focus on the \
self-reflection phase: constructive self-evaluation and adaptive \
attributions that lead back into renewed forethought planning.""",

    "B5_help_seeking": """[SRL Phase: Self-Reflection - Adaptive Reaction]
[Scaffold Type: Help-Seeking Prompt]
[Context]: {context}

Generate a brief metacognitive coaching message for a student who has \
not sought help from available resources after receiving a low assessment \
score. Their behavioral data indicates: {shap_context}

The message should encourage the student to use course forums, glossary, \
and supplementary materials, and to reflect on potential barriers to \
help-seeking. Focus on the self-reflection phase: adaptive reactions \
that include recognizing when and how to seek support.""",
}


DEFAULT_SCAFFOLDS: Dict[str, str] = {
    "B1_time_management": (
        "Your course engagement pattern suggests that starting earlier "
        "could strengthen your learning. Consider creating a weekly study "
        "schedule with specific time blocks for each module activity. "
        "What would a manageable first step look like for you this week?"
    ),
    "B2_cramming": (
        "Your study activity appears concentrated near assessment deadlines. "
        "Spreading your practice across the full preparation window often "
        "improves retention and reduces stress. Could you identify two or "
        "three checkpoints between now and the next due date?"
    ),
    "B3_monitoring": (
        "After completing a quiz or assessment, reviewing the related "
        "materials can deepen your understanding of areas that need "
        "attention. Consider revisiting the content pages after each "
        "attempt. What did your most recent results tell you about "
        "your current understanding?"
    ),
    "B4_persistence": (
        "A lower-than-expected score can feel discouraging, but it also "
        "highlights exactly where focused effort can make a difference. "
        "Try choosing one specific topic from the feedback to revisit "
        "this week. What concept felt most unclear during that assessment?"
    ),
    "B5_help_seeking": (
        "When a topic feels challenging, the course forum and glossary "
        "are valuable resources where you can find explanations and ask "
        "questions. Consider posting one specific question about a concept "
        "you found difficult. What is one thing you would like clarified?"
    ),
}


def build_prompt(
    breakdown_key: str,
    context: str,
    shap_context: str,
) -> list:
    """Build the complete prompt for scaffold generation.

    Args:
        breakdown_key: One of B1-B5 keys.
        context: General context about the detected breakdown.
        shap_context: SHAP-derived behavioral context string.

    Returns:
        List of message dicts for the OpenAI API.
    """
    template = PROMPT_TEMPLATES.get(breakdown_key, "")
    user_message = template.format(
        context=context,
        shap_context=shap_context,
    )

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {"role": "user", "content": user_message},
    ]
    return messages


def get_default_scaffold(breakdown_key: str) -> str:
    """Return the default fallback scaffold for a breakdown category."""
    return DEFAULT_SCAFFOLDS.get(breakdown_key, "")
