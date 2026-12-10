"""OutputValidator tests (step 4). Deterministic: no LLM, no server.

Run: PYTHONPATH=app .venv/bin/python -m pytest app/agent/llm/test_validation.py -q
"""
from agent.llm import (
    Constraint,
    ConstraintKind,
    GeneratedAlternative,
    OutputValidator,
    Requirement,
    RequirementAnalysisResult,
    Source,
    Strategy,
    ViolationKind,
)

VALIDATOR = OutputValidator()
ORIGINAL = ("Write a python script that parses nginx logs and outputs a CSV "
            "summary in under 200 words, without using Java.")
ANALYSIS = RequirementAnalysisResult(
    requirements=(Requirement(text="Write a python script that parses nginx logs",
                              source=Source.EXPLICIT, evidence="python script that parses nginx logs"),),
    constraints=(
        Constraint(text="outputs a CSV summary in under 200 words", kind=ConstraintKind.OUTPUT_FORMAT,
                   evidence="outputs a CSV summary in under 200 words"),
        Constraint(text="without using Java", kind=ConstraintKind.EXCLUSION, evidence="without using Java"),
    ),
)
GOOD = ("Write a python script that parses nginx logs. Output a CSV summary in under 200 words. "
        "Do not use Java. Explain each step briefly.")


def kinds(outcome):
    return {v.kind for v in outcome.violations}


def test_valid_alternative_is_accepted():
    outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, GOOD, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert outcome.valid and outcome.violations == () and outcome.to_error() is None


def test_empty_output_is_rejected_structurally():
    for text in ("", "   \n "):
        outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, text, original_prompt=ORIGINAL, analysis=ANALYSIS)
        assert kinds(outcome) == {ViolationKind.EMPTY_PROMPT}
        error = outcome.to_error()
        assert error is not None and error.strategy is Strategy.DECOMPOSITION
        assert error.stage.value == "structural_validation"


def test_invalid_strategy_identity_is_rejected():
    outcome = VALIDATOR.validate("organised_reasoning", GOOD, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert outcome.strategy is None and kinds(outcome) == {ViolationKind.INVALID_STRATEGY}
    assert outcome.to_error() is None  # cannot attribute an error to an unknown strategy


def test_missing_explicit_technology_is_a_constraint_violation():
    text = ("Write a script that parses nginx logs. Output a CSV summary in under 200 words. "
            "Do not use Java.")
    outcome = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, text, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.MISSING_EXPLICIT_DETAIL in kinds(outcome)  # python dropped


def test_missing_number_and_format_from_constraints_are_detected():
    text = "Write a python script that parses nginx logs without Java."
    outcome = VALIDATOR.validate(Strategy.STRUCTURED_REASONING, text, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.MISSING_CONSTRAINT in kinds(outcome)


def test_negation_preserved_passes_and_lost_negation_fails():
    kept = VALIDATOR.validate(Strategy.DECOMPOSITION, GOOD, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.NEGATION_LOST not in kinds(kept)

    lost = ("Write a python script that parses nginx logs in Java. "
            "Output a CSV summary in under 200 words.")
    outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, lost, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.NEGATION_LOST in kinds(outcome)


def test_negation_in_original_is_checked_even_without_analysis_constraints():
    empty = RequirementAnalysisResult()
    text = "Write a python script that parses nginx logs using Java in under 200 words."
    outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, text, original_prompt=ORIGINAL, analysis=empty)
    assert ViolationKind.NEGATION_LOST in kinds(outcome)


def test_unsupported_invented_technology_version_and_number_are_detected():
    text = GOOD + " Use PostgreSQL 15 with React and allow 5000 rows."
    outcome = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, text, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.UNSUPPORTED_SPECIFIC in kinds(outcome)


def test_harmless_explanatory_wording_and_step_numbers_are_not_rejected():
    text = (GOOD + "\n1. First parse the logs carefully.\n2. Then summarise the result clearly.\n"
            "Step 3: keep the explanation simple and well organised.")
    outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, text, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert outcome.valid, outcome.violations


def test_grounded_specifics_from_analysis_are_allowed():
    analysis = RequirementAnalysisResult(
        requirements=ANALYSIS.requirements, constraints=ANALYSIS.constraints)
    # nginx logs is in the original prompt; CSV/200 also grounded.
    outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, GOOD, original_prompt=ORIGINAL, analysis=analysis)
    assert ViolationKind.UNSUPPORTED_SPECIFIC not in kinds(outcome)


def test_well_formed_placeholders_pass_and_are_not_treated_as_facts():
    text = GOOD + " The target audience is [insert target audience]."
    outcome = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, text, original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert outcome.valid, outcome.violations


def test_malformed_placeholders_are_rejected():
    for bad in ("Use [TBD] here.", "Fill in [...] later.", "Pick one: [Option A]"):
        text = GOOD + " " + bad
        outcome = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, text, original_prompt=ORIGINAL, analysis=ANALYSIS)
        assert ViolationKind.MALFORMED_PLACEHOLDER in kinds(outcome), bad


def test_collection_requires_exactly_one_per_strategy():
    good = [GeneratedAlternative(s, GOOD) for s in Strategy]
    assert VALIDATOR.validate_collection(good, original_prompt=ORIGINAL, analysis=ANALYSIS).valid

    missing = VALIDATOR.validate_collection(good[:2], original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert not missing.valid and any(v.kind is ViolationKind.MISSING_STRATEGY for v in missing.violations)

    duplicate = VALIDATOR.validate_collection(
        good + [GeneratedAlternative(Strategy.DECOMPOSITION, GOOD)],
        original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert not duplicate.valid and any(v.kind is ViolationKind.DUPLICATE_STRATEGY for v in duplicate.violations)


def test_markdown_heading_labels_are_not_unsupported_specifics():
    # Regression from a real qwen3.5:4b run: scaffolding headings were flagged.
    text = (GOOD + "\n\n**Output Format:**\nA CSV file with the summary.\n\n"
            "**Verification & Output Structure:**\n- Confirm the word count.")
    outcome = VALIDATOR.validate(Strategy.STRUCTURED_REASONING, text,
                                 original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.UNSUPPORTED_SPECIFIC not in kinds(outcome)


def test_parenthetical_negation_preserves_exclusion_constraint():
    # Regression from a real run: "(no Java)" preserves "without using Java".
    text = ("Write a python script that parses nginx logs. Output a CSV summary "
            "in under 200 words. Language: Python (no Java).")
    outcome = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, text,
                                 original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.MISSING_CONSTRAINT not in kinds(outcome)
    assert ViolationKind.NEGATION_LOST not in kinds(outcome)


def test_violation_messages_never_quote_prompt_or_generated_text():
    outcome = VALIDATOR.validate(
        Strategy.DECOMPOSITION, GOOD + " Use PostgreSQL 15.",
        original_prompt=ORIGINAL, analysis=ANALYSIS)
    joined = " ".join(v.description for v in outcome.violations)
    assert "PostgreSQL" not in joined and "nginx" not in joined and "zebra" not in joined
