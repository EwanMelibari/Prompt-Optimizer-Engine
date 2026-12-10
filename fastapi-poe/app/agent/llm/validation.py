"""Deterministic output validation (step 4). No LLM, no regeneration.

Each generated alternative is checked independently:

* structural: non-empty, valid strategy identity, well-formed placeholders;
* constraints: every explicit analysis constraint must survive (token-level
  evidence match, plus a negation cue bound to the excluded item's clause
  when the constraint is negated), explicit technologies from the original
  prompt must still be present, and numbers/versions the analysis cites
  explicitly must be preserved;
* unsupported details: specific terms (technologies, versions, numbers,
  capitalised names) in the alternative that appear in neither the original
  prompt nor the grounded analysis are flagged.

These are HEURISTICS (shared with `grounding`), not proofs of semantic
preservation: paraphrases can false-positive and fluent drift can pass.
Intent/scope preservation beyond these checks belongs to offline golden
evaluation. Violation messages are generic and contain no prompt or
generated text, so they are safe to log or to feed back into a retry prompt.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from .analysis import RequirementAnalysisResult
from .errors import FailureStage, FailureType, GenerationError
from .grounding import TECH_LEXICON, EvidenceMatch, evidence_match, specific_terms, ungrounded_specifics
from .strategies import STRATEGIES, Strategy

# Agreed placeholder format (FR-05): [insert <what is missing>]
PLACEHOLDER_RE = re.compile(r"\[[^\[\]]*\]")
_PLACEHOLDER_VALID = re.compile(r"^\[insert\s+[^\[\]]+\]$", re.IGNORECASE)
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)]\s+")
_STEP_NUMBER = re.compile(r"(?i)\b(?:steps?|phases?|parts?|sections?)\s+\d+\b")
_CARDINAL_SCAFFOLD = re.compile(r"(?i)\b\d+\s+(?:steps?|sections?|parts?|phases?|stages?)\b")

_NEGATION_CUES = (
    "not", "no", "never", "without", "don't", "dont", "do not", "must not",
    "should not", "avoid", "exclude", "excluding", "except", "unless", "rather than",
    "instead of",
)
_SINGLE_CUES = frozenset(
    "not no never without dont avoid exclude excluding except unless".split())
_PHRASE_CUES = frozenset({
    ("do", "not"), ("must", "not"), ("should", "not"), ("rather", "than"),
    ("instead", "of"), ("don", "t"),
})
_SEGMENT_BREAKS = ",;.:!?\n"
# Ordinary scaffolding words that specific_terms flags when capitalised
# mid-sentence ("Format", "FAQ"): their presence asserts nothing specific.
_SCAFFOLD_TERMS = frozenset(
    "format output structure section sections step steps example examples note notes "
    "faq introduction conclusion approach process verification result results".split())


class ViolationKind(StrEnum):
    EMPTY_PROMPT = "empty_prompt"
    INVALID_STRATEGY = "invalid_strategy"
    DUPLICATE_STRATEGY = "duplicate_strategy"
    MISSING_STRATEGY = "missing_strategy"
    MALFORMED_PLACEHOLDER = "malformed_placeholder"
    MISSING_CONSTRAINT = "missing_constraint"
    MISSING_EXPLICIT_DETAIL = "missing_explicit_detail"
    NEGATION_LOST = "negation_lost"
    UNSUPPORTED_SPECIFIC = "unsupported_specific"


@dataclass(frozen=True, slots=True)
class ValidationViolation:
    kind: ViolationKind
    stage: FailureStage
    description: str  # generic and content-free; safe for logs and retry prompts


@dataclass(frozen=True, slots=True)
class AlternativeValidation:
    strategy: Strategy | None  # None when the supplied identity was invalid
    violations: tuple[ValidationViolation, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.violations

    def to_error(self) -> GenerationError | None:
        """Map to the shared content-free error contract (first violation)."""
        if self.valid or self.strategy is None:
            return None  # an invalid identity has no strategy to attribute to
        return GenerationError(self.violations[0].stage, FailureType.MALFORMED_RESPONSE, self.strategy)


@dataclass(frozen=True, slots=True)
class CollectionValidation:
    per_alternative: tuple[AlternativeValidation, ...] = ()
    violations: tuple[ValidationViolation, ...] = ()  # collection-level (dup/missing)

    @property
    def valid(self) -> bool:
        return not self.violations and all(a.valid for a in self.per_alternative)


class _AlternativeLike(Protocol):
    strategy: Strategy
    prompt: str


def _stem(token: str) -> str:
    """Crude suffix stem so paraphrases match: outputs/output, using/use, parsing/parse."""
    t = token.casefold().rstrip(".-")
    if t.endswith("ies") and len(t) > 4:
        t = t[:-3] + "y"
    elif t.endswith("ing") and len(t) > 4:
        t = t[:-3]
    elif t.endswith("ed") and len(t) > 3:
        t = t[:-2]
    elif t.endswith("es") and len(t) > 3:
        t = t[:-2]
    elif t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
        t = t[:-1]
    return t[:-1] if t.endswith("e") and len(t) > 2 else t


_STOPWORDS = frozenset(
    "a an the of to in on for and or with at by from is are be".split())


def _constraint_preserved(quote: str, text: str, generated_stems: set[str],
                          generated_tokens: set[str] | None = None) -> bool:
    """Evidence match, >=80% stemmed content-token overlap (paraphrase-tolerant),
    or every specific term of the quote present (e.g. "(no Java)" preserves
    "without using Java": the verb is dropped, the excluded specific and the
    negation -- checked separately -- survive).

    Negation cues are excluded from the overlap: they are checked separately,
    because "without X" and "do not use X" share no negation token yet both
    preserve the exclusion.
    """
    if evidence_match(quote, text) is not EvidenceMatch.NONE:
        return True
    if generated_tokens is not None:
        specifics = specific_terms(quote)
        if specifics and specifics <= generated_tokens:
            return True
    cues = {c.casefold() for c in _NEGATION_CUES}
    content = {
        _stem(tok) for tok in _tokens(quote)
        if tok.casefold() not in cues and tok.casefold() not in _STOPWORDS
    }
    if not content:
        return False
    return len(content & generated_stems) / len(content) >= 0.8


def _has_negation(text: str) -> bool:
    low = f" {text.casefold()} "
    return any(re.search(rf"(?<![a-z]){re.escape(cue)}(?![a-z])", low) for cue in _NEGATION_CUES)


def _segments(text: str) -> list[list[str]]:
    """Case-folded tokens grouped into clause segments (split on , ; . : ! ? newline)."""
    segments: list[list[str]] = [[]]
    prev_end = 0
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9_.+#-]*", text):
        if any(ch in _SEGMENT_BREAKS for ch in text[prev_end:m.start()]):
            segments.append([])
        segments[-1].append(m.group().casefold().rstrip(".-"))
        prev_end = m.end()
    return [s for s in segments if s]


def _segment_has_cue(tokens: list[str]) -> bool:
    if any(t in _SINGLE_CUES for t in tokens):
        return True
    return any((a, b) in _PHRASE_CUES for a, b in zip(tokens, tokens[1:]))


def _negation_binds(text: str, target: str) -> bool:
    """True if every occurrence of `target` sits in a clause segment that also
    carries a negation cue within 4 tokens. This is what stops "Use Java, not
    Python" from satisfying "without using Java" (cue present, wrong target)."""
    found = False
    for tokens in _segments(text):
        for i, tok in enumerate(tokens):
            if tok != target:
                continue
            found = True
            cue_at = [j for j, t in enumerate(tokens) if t in _SINGLE_CUES]
            cue_at += [j for j in range(len(tokens) - 1) if (tokens[j], tokens[j + 1]) in _PHRASE_CUES]
            if not any(abs(i - j) <= 4 for j in cue_at):
                return False
    return found


def _negation_satisfied(text: str, targets: set[str], generated_tokens: set[str]) -> bool:
    present = [t for t in targets if t in generated_tokens]
    if not present:
        return _has_negation(text)
    return all(_negation_binds(text, t) for t in present)


def _original_negation_satisfied(original: str, text: str, generated_tokens: set[str]) -> bool:
    for segment in _segments(original):
        if not _segment_has_cue(segment):
            continue
        cue_at = next((i for i, t in enumerate(segment) if t in _SINGLE_CUES), None)
        if cue_at is None:  # phrase cue
            cue_at = next((i for i in range(len(segment) - 1)
                           if (segment[i], segment[i + 1]) in _PHRASE_CUES), 0)
        targets = specific_terms(" ".join(segment)) | {
            t for t in segment[cue_at + 1:]
            if t not in _STOPWORDS and t not in _SINGLE_CUES and t != "please"
        }
        if not _negation_satisfied(text, targets, generated_tokens):
            return False
    return True


def _tokens(text: str) -> set[str]:
    return {t.casefold().rstrip(".-") for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.+#-]*", text)}


_BOLD_SPAN = re.compile(r"\*\*[^*\n]+\*\*")
_HEADING_LINE = re.compile(r"(?m)^\s*#{1,6}\s+.*$")


def _clean_for_specifics(text: str) -> str:
    """Remove placeholders (unknown slots, not asserted facts), markdown
    headings/bold labels (scaffolding headings such as **Output Format:** are
    not asserted specifics) and harmless scaffolding numbers (list markers,
    'Step 1') before the specifics scan."""
    without_placeholders = PLACEHOLDER_RE.sub(" ", text)
    without_headings = _HEADING_LINE.sub("", without_placeholders)
    without_bold = _BOLD_SPAN.sub(" ", without_headings)
    without_steps = _STEP_NUMBER.sub("step", without_bold)
    without_cardinals = _CARDINAL_SCAFFOLD.sub("steps", without_steps)
    return _LIST_MARKER.sub("", without_cardinals)


def _analysis_sources(analysis: RequirementAnalysisResult,
                        *, include_missing: bool = True) -> tuple[str, ...]:
    sources: list[str] = []
    for req in analysis.requirements:
        sources.append(req.text)
        if req.evidence:
            sources.append(req.evidence)
    for constraint in analysis.constraints:
        sources.append(constraint.text)
        sources.append(constraint.evidence)
    if include_missing:
        # Terms the analysis itself flagged as missing are legitimate context
        # for the generated prompt, not invented details.
        sources += [m.description for m in analysis.missing_information]
    return tuple(sources)


class OutputValidator:
    """Stateless, deterministic. One instance can be shared everywhere."""

    def validate(
        self,
        strategy: Strategy | str,
        prompt: str,
        *,
        original_prompt: str,
        analysis: RequirementAnalysisResult,
    ) -> AlternativeValidation:
        try:
            resolved = Strategy(strategy)
        except ValueError:
            return AlternativeValidation(
                None,
                (ValidationViolation(ViolationKind.INVALID_STRATEGY, FailureStage.STRUCTURAL_VALIDATION,
                                       "unknown strategy identifier"),),
            )

        violations: list[ValidationViolation] = []
        text = prompt.strip()
        if not text:
            return AlternativeValidation(
                resolved,
                (ValidationViolation(ViolationKind.EMPTY_PROMPT, FailureStage.STRUCTURAL_VALIDATION,
                                       "the generated prompt is empty"),),
            )

        # -- placeholders -------------------------------------------------- #
        for bracket in PLACEHOLDER_RE.findall(text):
            if not _PLACEHOLDER_VALID.match(bracket.strip()):
                violations.append(ValidationViolation(
                    ViolationKind.MALFORMED_PLACEHOLDER, FailureStage.STRUCTURAL_VALIDATION,
                    "placeholders must use the format [insert <missing detail>]"))

        generated_tokens = _tokens(text)
        generated_stems = {_stem(tok) for tok in generated_tokens}

        # -- explicit constraints from the analysis ------------------------ #
        for constraint in analysis.constraints:
            preserved = (
                _constraint_preserved(constraint.evidence, text, generated_stems, generated_tokens)
                or _constraint_preserved(constraint.text, text, generated_stems, generated_tokens)
            )
            negated = _has_negation(constraint.evidence) or _has_negation(constraint.text)
            if negated:
                targets = specific_terms(constraint.evidence) | specific_terms(constraint.text)
                satisfied = (_negation_satisfied(text, targets, generated_tokens)
                             if targets else _has_negation(text))
                if not satisfied:
                    violations.append(ValidationViolation(
                        ViolationKind.NEGATION_LOST, FailureStage.CONSTRAINT_VALIDATION,
                        "a negated constraint or exclusion lost its negation; "
                        "keep the negation and the excluded item"))
            if not preserved:
                violations.append(ValidationViolation(
                    ViolationKind.MISSING_CONSTRAINT, FailureStage.CONSTRAINT_VALIDATION,
                    "an explicit constraint from the analysis is not preserved; "
                    "preserve every listed constraint"))

        # -- explicit technologies / numbers from the original prompt ------ #
        # Technologies are always preserved. Numbers/versions are required
        # only when the analysis cites them as explicit (e.g. the 200-word
        # constraint): a summarised source's year must not have to be echoed.
        cited_tokens = {t for s in _analysis_sources(analysis, include_missing=False)
                        for t in _tokens(s)}
        required = {
            term for term in specific_terms(original_prompt)
            if term in TECH_LEXICON
            or (any(c.isdigit() for c in term) and term in cited_tokens)
        }
        if required - generated_tokens:
            violations.append(ValidationViolation(
                ViolationKind.MISSING_EXPLICIT_DETAIL, FailureStage.CONSTRAINT_VALIDATION,
                "an explicit technology, version or number from the original "
                "prompt is missing; preserve it"))

        # -- negation in the original prompt, even if analysis missed it --- #
        # Always runs (deduped against constraint-loop findings): other
        # constraints existing must not disable this fallback. Evaluated per
        # negated clause: a cue belonging to one clause (Java) must not
        # satisfy another clause's exception (appendix).
        if _has_negation(original_prompt) and not any(
                v.kind is ViolationKind.NEGATION_LOST for v in violations):
            satisfied = _original_negation_satisfied(original_prompt, text, generated_tokens)
            if not satisfied:
                violations.append(ValidationViolation(
                    ViolationKind.NEGATION_LOST, FailureStage.CONSTRAINT_VALIDATION,
                    "a negation or exception from the original prompt lost its "
                    "negation; keep it"))

        # -- unsupported invented specifics -------------------------------- #
        cleaned = _clean_for_specifics(text)
        unsupported = (ungrounded_specifics(cleaned, original_prompt, *_analysis_sources(analysis))
                       - _SCAFFOLD_TERMS)
        if unsupported:
            violations.append(ValidationViolation(
                ViolationKind.UNSUPPORTED_SPECIFIC, FailureStage.SEMANTIC_VALIDATION,
                "the prompt introduces a specific technology, version, number "
                "or name that is not in the original prompt or analysis; "
                "remove it or replace it with an [insert ...] placeholder"))

        return AlternativeValidation(resolved, tuple(violations))

    def validate_collection(
        self,
        alternatives: Sequence[_AlternativeLike],
        *,
        original_prompt: str,
        analysis: RequirementAnalysisResult,
        expected: tuple = tuple(s.id for s in STRATEGIES),
    ) -> CollectionValidation:
        violations: list[ValidationViolation] = []
        per_alternative: list[AlternativeValidation] = []
        seen: dict[Strategy, int] = {}
        for alt in alternatives:
            outcome = self.validate(alt.strategy, alt.prompt,
                                     original_prompt=original_prompt, analysis=analysis)
            per_alternative.append(outcome)
            try:
                sid = Strategy(alt.strategy)
            except ValueError:
                continue
            seen[sid] = seen.get(sid, 0) + 1
        for sid, count in seen.items():
            if count > 1:
                violations.append(ValidationViolation(
                    ViolationKind.DUPLICATE_STRATEGY, FailureStage.STRUCTURAL_VALIDATION,
                    "duplicate result for a strategy; exactly one per strategy is required"))
        for sid in expected:
            sid = Strategy(sid)
            if sid not in seen:
                violations.append(ValidationViolation(
                    ViolationKind.MISSING_STRATEGY, FailureStage.STRUCTURAL_VALIDATION,
                    "a required strategy has no result; exactly one per strategy is required"))
        return CollectionValidation(tuple(per_alternative), tuple(violations))
