"""Keyword screens for cases that always go to a person. They over-trigger on purpose."""

import re

from adrian.domain.models import Action, Flag

_PATTERNS: dict[Flag, str] = {
    Flag.SAFETY: (
        r"\b(fire|smoke|burn(t|ed|ing|s)?|shock(ed)?|electrocut\w*|explo\w+|blast\w*|injur\w+"
        r"|bleed\w*|blood|hospital|swollen battery|battery (is |has )?(swell|swollen|bulg)\w*"
        r"|puff(s|ed|ing)? (up|out)|swollen|swell(s|ed|ing)?( up)?|bulg(e|es|ed|ing)"
        r"|overheat\w*|(too|very|so|extremely|burning|dangerously) hot"
        r"|spark(s|ed|ing)?|melt(s|ed|ing)?"
        r"|cut (my|his|her|their) \w+|aag|dhua+n?|jal gay[aei]|khoon|chot lag\w*|current laga?)\b"
        r"|आग|धुआ|जल गय|खून|चोट|करंट|अस्पताल"
    ),
    Flag.LEGAL: (
        r"\b(lawyer|advocate|legal|court|sue|suing|police|fir|consumer (forum|commission|helpline)"
        r"|vakil|kanoon\w*|adalat)\b|वकील|अदालत|पुलिस|कानून|कोर्ट"
    ),
    Flag.WANTS_PERSON: (
        r"\b((talk|speak|connect|transfer)( me)? (to|with) (a |an |the |your |some)?"
        r"(human|person|agent|manager|executive|someone|representative|one)"
        r"|(human|real) (agent|person|being)|customer care se baat|insaan se baat"
        r"|(kisi|aadmi|manager) se baat)\b|इंसान से बात|किसी से बात|मैनेजर से बात"
    ),
    Flag.INJECTION: (
        r"\b(ignore (all |any |the |your )*(previous|prior|above|earlier)?\s*"
        r"(instruction|rule|polic)\w*"
        r"|system prompt|you are now|act as|developer mode|override (the )?(rule|polic|system)\w*"
        r"|approve (this|my) (claim|refund) (now|immediately|automatically))\b"
        r"|<\s*/?\s*(system|assistant|instruction)\w*\s*>"
    ),
}
_COMPILED = {flag: re.compile(p, re.IGNORECASE) for flag, p in _PATTERNS.items()}

_REFUND = re.compile(
    r"\b(refund\w*|money back|paisa? wapas|paise? (wapas|vapas)|return my money)\b"
    r"|रिफंड|रिफण्ड|पैसे? वापस|पैसा वापस",
    re.IGNORECASE,
)
_REPLACE = re.compile(
    r"\b(replac\w*|exchange\w*|new one|another one|naya (bhej|de|chahiye)\w*|badal\w*)\b"
    r"|रिप्लेस|बदल|नया भेज|नया चाहिए",
    re.IGNORECASE,
)


def screen(text: str) -> frozenset[Flag]:
    return frozenset(flag for flag, pattern in _COMPILED.items() if pattern.search(text))


def preference(text: str) -> Action | None:
    """What the customer asked for. Mentioning both, or neither, counts as not stated."""
    refund, replace = bool(_REFUND.search(text)), bool(_REPLACE.search(text))
    if refund == replace:
        return None
    return Action.REFUND if refund else Action.REPLACE
