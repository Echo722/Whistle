"""AI query planning: CN->EN translation bridge, full-sentence CLAP2 prompt,
ME hard-exclusion extraction, and dynamic text/audio route weighting.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from audiosearch.retrieval.query.interpret import (
    _ENGLISH_NEGATION_STOPWORDS,
    _RELATIVE_EXCLUSION_CUES,
    _tokenize,
    interpret,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'_-]*")
_EN_NEG_STOPWORD_ALT = "|".join(
    re.escape(w) for w in sorted(_ENGLISH_NEGATION_STOPWORDS, key=len, reverse=True)
)
# Boolean ME syntax: -term / -"phrase" and UPPERCASE NOT (never hijack lowercase "not").
_NEG_TOKEN_RE = re.compile(
    r'(?:(?<=^)|(?<=\s))'
    r'(?:-"([^"]+)"|-([^\s]+)|'
    rf'NOT\s+(?:(?i:{_EN_NEG_STOPWORD_ALT})\s+)*"([^"]+)"|'
    rf'NOT\s+(?:(?i:{_EN_NEG_STOPWORD_ALT})\s+)*([^\s]+))'
)
_NUMERIC_VAL_RE = re.compile(
    r"^\d+(?:\.\d+)?(?:db|lufs|lkfs|hz|khz|ms|s|st|%)?$",
    re.IGNORECASE,
)

# Spoken numeric+unit phrases normalized before ``interpret()`` (which splits digits & CJK).
_PRE_NORMALIZATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"(?:(?<![0-9])8|(?<![零一二三四五六七八九十百千万两])八)\s*-?\s*位(?!置|于|数|移|次|面)"
        ),
        " eight-bit chiptune ",
    ),
    (
        re.compile(
            r"(?:(?<![0-9])16|(?<![零一二三四五六七八九十百千万两])十六)\s*-?\s*位(?!置|于|数|移|次|面)"
        ),
        " sixteen-bit retro ",
    ),
)


@dataclass(frozen=True, slots=True)
class AiQueryPlan:
    raw_query: str
    positive_text_query: str
    audio_prompt: str
    is_chinese: bool
    translation_coverage: float
    hard_exclusions: tuple[str, ...]
    omitted_spans: tuple[str, ...]
    text_weight: float
    audio_weight: float


def _has_cjk(text: str) -> bool:
    return _CJK_RE.search(text) is not None


def _normalize_for_interpret(text: str) -> str:
    out = text
    for pattern, repl in _PRE_NORMALIZATIONS:
        out = pattern.sub(repl, out)
    return " ".join(out.split())


def _extract_me_exclusions(query: str) -> tuple[str, list[str]]:
    exclusions: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        quoted_minus, bare_minus, quoted_not, bare_not = match.groups()
        is_not = quoted_not is not None or bare_not is not None
        raw_val = (
            quoted_minus
            if quoted_minus is not None
            else bare_minus
            if bare_minus is not None
            else quoted_not
            if quoted_not is not None
            else bare_not
            if bare_not is not None
            else ""
        ).strip()
        if bare_minus is not None:
            # Preserve negative numeric tokens such as "-12dB" or "-3.5".
            if _NUMERIC_VAL_RE.fullmatch(raw_val):
                return match.group(0)
            # Clean unclosed quote forms like `-"fire` without leaking raw `"`.
            raw_val = raw_val.strip('"')
        elif bare_not is not None:
            raw_val = raw_val.strip('"')
            if raw_val.casefold() in _ENGLISH_NEGATION_STOPWORDS:
                return " "
        if not raw_val:
            return " " if is_not else match.group(0)
        exclusions.append(raw_val)
        return " "

    positive = _NEG_TOKEN_RE.sub(_collect, query)
    positive = " ".join(positive.split())
    return positive, exclusions


def _extract_positive_text(text: str) -> str:
    """Strip recognized Chinese/English negation clauses while preserving positive spans."""
    atoms = _tokenize(text)
    parts: list[str] = []
    need_space = False
    prev_is_cjk = False
    polarity_negative = False
    active_cue = ""
    excluded_this_clause = 0
    has_positive_content = False
    neg_had_prior_positive = False

    for atom in atoms:
        if atom.kind == "separator":
            polarity_negative = False
            active_cue = ""
            excluded_this_clause = 0
            neg_had_prior_positive = False
            if parts:
                need_space = True
            continue
        if atom.kind == "boundary":
            if parts:
                need_space = True
            continue
        if atom.kind == "negation":
            polarity_negative = True
            active_cue = atom.cue or atom.raw
            excluded_this_clause = 0
            neg_had_prior_positive = has_positive_content
            continue
        if atom.kind == "only":
            polarity_negative = False
            active_cue = ""
            excluded_this_clause = 0
            neg_had_prior_positive = False
            if parts:
                need_space = True
            continue
        if atom.kind == "filler":
            if polarity_negative:
                if (
                    atom.raw == "的"
                    and not neg_had_prior_positive
                    and active_cue in _RELATIVE_EXCLUSION_CUES
                    and excluded_this_clause > 0
                ):
                    polarity_negative = False
                    active_cue = ""
                    excluded_this_clause = 0
                    neg_had_prior_positive = False
                    if parts:
                        need_space = True
                continue
            cur_is_cjk = _has_cjk(atom.raw)
            if parts and (need_space or not (prev_is_cjk and cur_is_cjk)):
                parts.append(" ")
            parts.append(atom.raw)
            need_space = False
            prev_is_cjk = cur_is_cjk
            continue

        if (
            polarity_negative
            and atom.kind == "english"
            and atom.raw.casefold() in _ENGLISH_NEGATION_STOPWORDS
        ):
            continue

        if polarity_negative:
            excluded_this_clause += 1
            continue

        has_positive_content = True

        cur_is_cjk = _has_cjk(atom.raw)
        if parts and (need_space or not (prev_is_cjk and cur_is_cjk)):
            parts.append(" ")
        parts.append(atom.raw)
        need_space = False
        prev_is_cjk = cur_is_cjk

    return " ".join("".join(parts).split())


_EXCLUSION_TOKEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "metallic": ("metal",),
}


def _expand_exclusion_terms(
    raw_terms: list[str], extra_translated: tuple[str, ...]
) -> tuple[str, ...]:
    seen: list[str] = []

    def add(term: str) -> None:
        cleaned = term.strip().casefold()
        if cleaned and cleaned not in seen:
            seen.append(cleaned)
            for syn in _EXCLUSION_TOKEN_SYNONYMS.get(cleaned, ()):
                if syn not in seen:
                    seen.append(syn)

    for raw in raw_terms:
        add(raw)
        if _has_cjk(raw):
            interp = interpret(_normalize_for_interpret(raw))
            for desc in interp.audio_descriptions:
                for token in desc.split():
                    if not _has_cjk(token):
                        add(token)
    for term in extra_translated:
        for token in term.split():
            add(token)
    return tuple(seen)


def build_clap2_prompt(raw_desc: str) -> str:
    """Format an English description as a clean full sentence for CLAP2."""
    # Strip any untranslated CJK spans so CLAP2's English text tower receives pure English.
    ascii_parts = _ASCII_TOKEN_RE.findall(raw_desc)
    deduped: list[str] = []
    for part in ascii_parts:
        token = part.strip()
        if not token:
            continue
        if not deduped or deduped[-1].casefold() != token.casefold():
            deduped.append(token)
    cleaned = " ".join(deduped)
    if not cleaned:
        return ""
    lowered = cleaned.casefold()
    words = cleaned.split()
    if len(words) >= 7 or lowered.startswith(("a ", "an ", "the ")):
        sentence = cleaned[0].upper() + cleaned[1:]
        return sentence if sentence.endswith((".", "!", "?")) else f"{sentence}."
    return f"A clear sound effect of {cleaned}."


def analyze_ai_query(query: str) -> AiQueryPlan:
    """Build dual-route queries, hard exclusions, and dynamic CN/EN fusion weights."""
    raw = query.strip()
    if not raw:
        return AiQueryPlan(
            raw_query="",
            positive_text_query="",
            audio_prompt="",
            is_chinese=False,
            translation_coverage=1.0,
            hard_exclusions=(),
            omitted_spans=(),
            text_weight=1.0,
            audio_weight=1.0,
        )

    positive_raw, me_excluded = _extract_me_exclusions(raw)
    is_chinese = _has_cjk(raw)

    interp_input = _normalize_for_interpret(positive_raw)
    interpreted = interpret(interp_input) if interp_input else None

    if interpreted is not None and interpreted.exclusion_scope == "recognized_not_enforced":
        # Strip recognized Chinese & English negation clauses from dense text query.
        cleaned_pos = _extract_positive_text(positive_raw)
        if cleaned_pos:
            positive_text_query = cleaned_pos
        elif interpreted.audio_descriptions:
            positive_text_query = interpreted.audio_descriptions[0]
        else:
            positive_text_query = ""
    else:
        positive_text_query = positive_raw

    extra_excl = interpreted.excluded_terms if interpreted is not None else ()
    hard_exclusions = _expand_exclusion_terms(me_excluded, extra_excl)
    omitted_spans = interpreted.omitted_spans if interpreted is not None else ()

    if interpreted is None:
        translation_coverage = 1.0
        audio_prompt = ""
    else:
        if _has_cjk(interp_input):
            total_cjk = sum(len(span) for span in _CJK_RE.findall(interp_input))
            filler_cjk = sum(len(span) for span in _CJK_RE.findall("".join(interpreted.dropped_fillers)))
            content_cjk = max(0, total_cjk - filler_cjk)
            omitted_cjk = sum(len(span) for span in _CJK_RE.findall(" ".join(omitted_spans)))
            if content_cjk <= 0:
                translation_coverage = 1.0
            else:
                translation_coverage = max(0.0, min(1.0, 1.0 - (omitted_cjk / content_cjk)))
        else:
            translation_coverage = 1.0

        if not _has_cjk(positive_raw) and not (
            interpreted.exclusion_scope == "recognized_not_enforced"
        ):
            # Pure English query without negation: use full sentence form directly.
            audio_prompt = build_clap2_prompt(positive_raw)
        elif interpreted.audio_descriptions:
            audio_prompt = build_clap2_prompt(interpreted.audio_descriptions[0])
        else:
            audio_prompt = ""

    if not audio_prompt or (is_chinese and translation_coverage < 0.25):
        text_weight, audio_weight = 1.5, 0.25
    elif is_chinese and translation_coverage < 0.85:
        text_weight, audio_weight = 1.25, 0.75
    else:
        text_weight, audio_weight = 1.0, 1.0

    return AiQueryPlan(
        raw_query=raw,
        positive_text_query=positive_text_query,
        audio_prompt=audio_prompt,
        is_chinese=is_chinese,
        translation_coverage=round(translation_coverage, 4),
        hard_exclusions=hard_exclusions,
        omitted_spans=omitted_spans,
        text_weight=text_weight,
        audio_weight=audio_weight,
    )


__all__ = [
    "AiQueryPlan",
    "analyze_ai_query",
    "build_clap2_prompt",
]
