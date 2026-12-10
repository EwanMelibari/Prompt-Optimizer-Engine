"""The three fixed V1 strategies. Pure data: no LLM provider, no prompt rendering.

There is deliberately no registry, selection or scoring: all three strategies are
applied to every valid request. `applicability` is guidance for the LLM on how to
apply a strategy PROPORTIONATELY; it is never a reason to skip a strategy.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Strategy(StrEnum):
    """Stable identifiers: they travel with every alternative through the pipeline."""

    DECOMPOSITION = "decomposition"
    CONTEXT_INJECTION = "context_injection"
    STRUCTURED_REASONING = "structured_reasoning"


@dataclass(frozen=True, slots=True)
class StrategyDefinition:
    id: Strategy
    purpose: str
    guidelines: tuple[str, ...]
    expected_characteristics: tuple[str, ...]
    useful_when: tuple[str, ...]
    unnecessary_when: tuple[str, ...]  # where applying it would add needless complexity


STRATEGIES: tuple[StrategyDefinition, ...] = (
    StrategyDefinition(
        id=Strategy.DECOMPOSITION,
        purpose=(
            "Improve prompts by organizing complex requests into smaller, logically "
            "ordered tasks or components."
        ),
        guidelines=(
            "Identify the major tasks involved.",
            "Organize them into logical steps.",
            "Clarify dependencies between tasks when relevant.",
            "Preserve the original scope.",
            "Avoid breaking simple requests into unnecessary steps.",
        ),
        expected_characteristics=(
            "Clear task organization.",
            "Logical sequence.",
            "Explicit subtasks when needed.",
            "Better separation of responsibilities.",
        ),
        useful_when=(
            "The request combines several distinct tasks or components.",
            "The order of work matters or tasks depend on each other.",
        ),
        unnecessary_when=(
            "The request is a single, simple task that gains nothing from being split.",
        ),
    ),
    StrategyDefinition(
        id=Strategy.CONTEXT_INJECTION,
        purpose=(
            "Improve prompts by making relevant context, assumptions, constraints, and "
            "background information explicit."
        ),
        guidelines=(
            "Use information explicitly provided by the user.",
            "Incorporate relevant findings from the requirement analysis.",
            "Preserve constraints and technical requirements.",
            "Clearly distinguish known information from assumptions.",
            "Use placeholders for important unknown information when appropriate.",
            "Never fabricate context to make the prompt appear complete.",
        ),
        expected_characteristics=(
            "Clearer context.",
            "Explicit constraints.",
            "Better-defined scope.",
            "Reduced ambiguity.",
            "No invented user information.",
        ),
        useful_when=(
            "The original prompt leaves constraints, scope or background implicit.",
            "The analysis found ambiguities or important missing information.",
        ),
        unnecessary_when=(
            "The prompt is already specific and self-contained, so added context would be padding.",
        ),
    ),
    StrategyDefinition(
        id=Strategy.STRUCTURED_REASONING,
        purpose=(
            "Improve prompts by organizing the expected approach and output structure "
            "into a clear, logical framework."
        ),
        guidelines=(
            "Clarify the expected approach or process.",
            "Specify relevant evaluation criteria.",
            "Organize the expected output into meaningful sections when useful.",
            "Request explanations, justifications, or verification where appropriate.",
            "Do not request disclosure of private internal chain-of-thought reasoning.",
        ),
        expected_characteristics=(
            "Clear instructions.",
            "Explicit expectations.",
            "Organized output.",
            "Appropriate verification criteria.",
            "Better consistency and clarity.",
        ),
        useful_when=(
            "The result must meet quality criteria or be checked.",
            "The output benefits from a defined shape such as sections or a format.",
        ),
        unnecessary_when=("A short free-form answer is all that is needed.",),
    ),
)

_BY_ID = {d.id: d for d in STRATEGIES}


def get_strategy(strategy: Strategy) -> StrategyDefinition:
    return _BY_ID[Strategy(strategy)]