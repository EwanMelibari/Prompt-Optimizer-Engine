"""OutputValidator tests (step 4). Deterministic: no LLM, no server.

Run: PYTHONPATH=app .venv/bin/python -m pytest app/agent/llm/test_validation.py -q
"""
from agent.llm import (
    Constraint,
    ConstraintKind,
    GeneratedAlternative,
    MissingInformation,
    MissingInformationImportance,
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


def test_wrong_target_negation_does_not_satisfy_exclusion():
    # "Use Java, not Python" / "Do not use Python, use Java" invert the
    # "without using Java" exclusion: a negation cue anywhere is not enough,
    # it must bind to the excluded item.
    for text in (
        "Write a python script that parses nginx logs in Java. "
        "Output a CSV summary in under 200 words. Use Java, not Python.",
        "Write a python script that parses nginx logs. "
        "Output a CSV summary in under 200 words. Do not use Python, use Java.",
    ):
        outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, text,
                                     original_prompt=ORIGINAL, analysis=ANALYSIS)
        assert not outcome.valid, text
        assert ViolationKind.NEGATION_LOST in kinds(outcome), text


def test_original_negation_fallback_runs_even_when_other_constraints_exist():
    # "except the appendix" is inverted to "including the appendix" while the
    # analysis (correctly) also carries the Java exclusion constraint.
    original = ORIGINAL[:-1] + ", and summarize everything except the appendix please."
    text = GOOD + " Summarize everything including the appendix."
    outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, text,
                                 original_prompt=original, analysis=ANALYSIS)
    assert ViolationKind.NEGATION_LOST in kinds(outcome)


def test_instead_of_paraphrase_preserves_exclusion():
    text = ("Write a python script that parses nginx logs. "
            "Output a CSV summary in under 200 words. Use Python instead of Java.")
    outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, text,
                                 original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert ViolationKind.NEGATION_LOST not in kinds(outcome)


def test_cardinal_scaffolding_and_ordinary_capitalised_words_are_not_invented():
    for extra in (" Break the work into 3 steps.", " Keep the Format simple.",
                  " Add an FAQ section at the end."):
        outcome = VALIDATOR.validate(Strategy.DECOMPOSITION, GOOD + extra,
                                     original_prompt=ORIGINAL, analysis=ANALYSIS)
        assert ViolationKind.UNSUPPORTED_SPECIFIC not in kinds(outcome), extra


def test_terms_from_missing_information_are_grounded_sources():
    analysis = RequirementAnalysisResult(
        constraints=ANALYSIS.constraints,
        missing_information=(MissingInformation(
            description="Input via URL or stdin file",
            importance=MissingInformationImportance.NECESSARY),),
    )
    outcome = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, GOOD + " Accept the logs via URL.",
                                 original_prompt=ORIGINAL, analysis=analysis)
    assert ViolationKind.UNSUPPORTED_SPECIFIC not in kinds(outcome)


def test_source_year_is_not_required_when_analysis_does_not_cite_it():
    outcome = VALIDATOR.validate(
        Strategy.DECOMPOSITION,
        "Summarize the attached report for a busy manager. Keep it very short.",
        original_prompt="Please summarize this 2024 annual report about climate policy "
                        "for parliament in plain English today.",
        analysis=RequirementAnalysisResult(),
    )
    assert ViolationKind.MISSING_EXPLICIT_DETAIL not in kinds(outcome)


def test_cited_number_still_required_when_analysis_cites_it():
    # The 200-word limit is an explicit constraint: dropping it must fail.
    outcome = VALIDATOR.validate(
        Strategy.DECOMPOSITION,
        "Write a python script that parses nginx logs. Output a CSV summary. Do not use Java.",
        original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert not outcome.valid


def test_characterization_lowercase_invented_tech_is_not_detected():
    # KNOWN LIMITATION (lexical heuristic): lowercase non-lexicon technologies
    # are invisible to specific_terms. Pinned so any strengthening is deliberate.
    outcome = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, GOOD + " Build the ui with svelte and graphql.",
                                 original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert outcome.valid


def test_characterization_nested_placeholder_and_word_numbers():
    # KNOWN LIMITATIONS, pinned: [[insert ...]] matches the inner placeholder;
    # invented word-form numbers are not digit specifics.
    nested = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, GOOD + " Audience: [[insert target audience]].",
                                original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert nested.valid
    wordy = VALIDATOR.validate(Strategy.CONTEXT_INJECTION, GOOD + " Allow five thousand rows.",
                               original_prompt=ORIGINAL, analysis=ANALYSIS)
    assert wordy.valid


def test_violation_messages_never_quote_prompt_or_generated_text():
    outcome = VALIDATOR.validate(
        Strategy.DECOMPOSITION, GOOD + " Use PostgreSQL 15.",
        original_prompt=ORIGINAL, analysis=ANALYSIS)
    joined = " ".join(v.description for v in outcome.violations)
    assert "PostgreSQL" not in joined and "nginx" not in joined and "zebra" not in joined
