"""Deterministic grounding checks: is this text supported by the user's prompt?

These are HEURISTICS, not proofs. They catch the common fabrications cheaply
(invented technologies, versions, numbers, formats, paraphrased "evidence").
Semantic drift cannot be decided here; it is measured offline instead.
No LLM, no I/O, no logging.
"""
from __future__ import annotations

import re
from enum import StrEnum

_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+#-]*")  # keeps c++, c#, node.js, 3.11
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
_EDGE = " \"'`.,;:!?()[]{}"
_SENTENCE_BREAKS = ".!?:;*•>-\"'(["

# Function words only: they carry no content, so they cannot make evidence "match".
_STOPWORDS = frozenset(
    "a an the of to in on for and or with be is are was it its that this as at by from "
    "i me my we you your".split()
)

# Lower-case technology names cannot be spotted by capitalisation. Small, extendable.
TECH_LEXICON = frozenset(
    """python java javascript typescript rust kotlin swift ruby php scala sql bash c++ c#
    django flask fastapi react vue angular spring express pandas numpy pytorch tensorflow
    scikit-learn postgresql postgres mysql sqlite mongodb redis json yaml csv xml docker
    kubernetes aws azure gcp linux git""".split()
)

FUZZY_MIN_OVERLAP = 0.8


class EvidenceMatch(StrEnum):
    EXACT = "exact"  # the quote occurs in the prompt (case/space/quote-style insensitive)
    FUZZY = "fuzzy"  # near-verbatim: >= 80% of its content words occur in the prompt
    NONE = "none"    # cannot be tied to the prompt


def normalize_text(text: str) -> str:
    return " ".join(text.translate(_QUOTES).casefold().split())


def _tokens(text: str) -> list[str]:
    return [t.rstrip(".-") for t in _TOKEN.findall(text)]


def evidence_match(evidence: str, prompt: str) -> EvidenceMatch:
    """Does `evidence` (a quote an LLM claims to take from the prompt) really come from it?"""
    quote = normalize_text(evidence).strip(_EDGE)
    if not quote:
        return EvidenceMatch.NONE
    if quote in normalize_text(prompt):
        return EvidenceMatch.EXACT
    content = [t for t in (x.casefold() for x in _tokens(quote)) if t and t not in _STOPWORDS]
    if not content:
        return EvidenceMatch.NONE
    prompt_tokens = {t.casefold() for t in _tokens(prompt)}
    hits = sum(1 for t in content if t in prompt_tokens)
    return EvidenceMatch.FUZZY if hits / len(content) >= FUZZY_MIN_OVERLAP else EvidenceMatch.NONE


def _starts_sentence(text: str, pos: int) -> bool:
    before = text[:pos]
    stripped = before.rstrip()
    if not stripped:
        return True
    return stripped[-1] in _SENTENCE_BREAKS or "\n" in before[len(stripped):]


def specific_terms(text: str) -> set[str]:
    """Terms that look like concrete specifics: digits, MixedCase/ACRONYMS, a capitalised
    word inside a sentence, or a known technology name. Returned case-folded."""
    terms: set[str] = set()
    for m in _TOKEN.finditer(text):
        tok = m.group().rstrip(".-")
        if not tok:
            continue
        has_digit = any(c.isdigit() for c in tok)
        if len(tok) < 2 and not has_digit:
            continue  # "I", "a"
        low = tok.casefold()
        mixed = any(c.isupper() for c in tok[1:])
        capitalised_inside = tok[0].isupper() and not _starts_sentence(text, m.start())
        if has_digit or mixed or capitalised_inside or low in TECH_LEXICON:
            terms.add(low)
    return terms


def ungrounded_specifics(candidate: str, *sources: str) -> set[str]:
    """Specific terms in `candidate` that occur in none of the `sources`."""
    grounded = {t.casefold() for s in sources for t in _tokens(s)}
    return {t for t in specific_terms(candidate) if t not in grounded}