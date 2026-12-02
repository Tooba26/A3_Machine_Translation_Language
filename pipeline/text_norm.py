"""Text normalisation shared by the dataset builder, training and the API.

Khowar is written in a Perso-Arabic (Nastaliq) script. The source dictionary was
converted from PDF, which left systematic noise in the Khowar text:

* runs of stray diacritics (mostly zabar U+064E) attached to random letters,
* sense numbering written as ")۱(" or "(۱)" inside the example sentences,
* duplicated fragments ("ہیسہیس" for "ہیس"), produced by overlapping text boxes,
* mixed Arabic / Persian code points for the same letter (ي/ی, ك/ک, ...).

`normalize_khowar` removes all of that deterministically so the same function can
be applied to training data and to user input at inference time.
"""
from __future__ import annotations

import re
import unicodedata

# Arabic harakat, Quranic marks, superscript alef and tatweel.
_DIACRITICS = re.compile("[\\u0610-\\u061A\\u064B-\\u065F\\u0670\\u06D6-\\u06ED\\u0640]")
# Sense numbering such as )۱( (۲) )3( (1)
_NUMBERING = re.compile("[()]\\s*[0-9\\u06F0-\\u06F9\\u0660-\\u0669]+\\s*[()]")
_LEAKED_LATIN = re.compile("[A-Za-z0-9\\u06F0-\\u06F9\\u0660-\\u0669()\\[\\]]")

_CHAR_MAP = str.maketrans({
    "ي": "ی",  # ARABIC YEH    -> FARSI YEH
    "ى": "ی",  # ALEF MAKSURA  -> FARSI YEH
    "ك": "ک",  # ARABIC KAF    -> KEHEH
    "‌": " ",       # ZERO WIDTH NON-JOINER
    "‍": "",        # ZERO WIDTH JOINER
    "‏": "",        # RIGHT-TO-LEFT MARK
    "\t": " ",
})

ARABIC_RANGE = "\\u0600-\\u06FF\\u0750-\\u077F\\u08A0-\\u08FF\\uFB50-\\uFDFF\\uFE70-\\uFEFF"
HAS_ARABIC = re.compile(f"[{ARABIC_RANGE}]")
_KH_PUNCT = "۔؟،!?.,"  # ۔ ؟ ، ! ? . ,


def _dedupe_spaced(text: str, min_len: int = 4) -> str:
    """Remove a block of >= min_len letters repeated back-to-back, ignoring spaces.

    The PDF->DOCX conversion often duplicated a fragment with different spacing,
    e.g. "ایغوتے ݰوئیئیایغوتےݰوئیئین شور" -> "ایغوتے ݰوئیئین شور".
    """
    changed = True
    while changed:
        changed = False
        idx = [i for i, c in enumerate(text) if not c.isspace()]
        letters = "".join(text[i] for i in idx)
        n = len(letters)
        for L in range(n // 2, min_len - 1, -1):
            for i in range(0, n - 2 * L + 1):
                if letters[i:i + L] == letters[i + L:i + 2 * L]:
                    start, end = idx[i + L], idx[i + 2 * L - 1] + 1
                    text = text[:start] + text[end:]
                    changed = True
                    break
            if changed:
                break
    return text


def normalize_khowar(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = text.translate(_CHAR_MAP)
    text = _NUMBERING.sub(" ", text)
    text = _DIACRITICS.sub("", text)
    text = _LEAKED_LATIN.sub(" ", text)  # Latin letters / digits leaked from the layout
    text = re.sub(r"\s+", " ", text).strip()
    text = _dedupe_spaced(text)
    text = re.sub(f"\\s*([{_KH_PUNCT}])\\s*", r"\1 ", text)        # tidy punctuation spacing
    text = re.sub(f"([{_KH_PUNCT}])(\\s*[{_KH_PUNCT}])+", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _balance_brackets(text: str) -> str:
    """Drop brackets left unbalanced by the Khowar sense numbering ")۲(".

    Brackets are matched left-to-right; any ")" without an opener and any "("
    without a closer is removed.
    """
    out, stack = list(text), []
    for i, c in enumerate(text):
        if c == "(":
            stack.append(i)
        elif c == ")":
            if stack:
                stack.pop()
            else:
                out[i] = ""
    for i in stack:
        out[i] = ""
    return "".join(out)


def normalize_english(text: str) -> str:
    """Light normalisation that keeps the sentence human-readable."""
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = _balance_brackets(text)
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


_PAREN_NOTE = re.compile(
    r"\((?:i\.e\.|lit\.|sense:|or,|<|said|as in|direct|indirect|of |one person|another person"
    r"|line from|said to|used|literally)[^)]*\)",
    re.IGNORECASE,
)


def clean_english_for_mt(text: str) -> str:
    """Strip lexicographer annotations that are not part of the translation."""
    text = normalize_english(text)
    text = re.sub(r"^(Lit\.|Idiom\.|Proverb\.|Saying:)\s*", "", text, flags=re.IGNORECASE)
    text = _PAREN_NOTE.sub("", text)
    # explanatory note after the sentence: "The fire has gone out. (just observed now)"
    text = re.sub(r"([.?!])\s*\([^)]*\)[.?!]?\s*$", r"\g<1>", text)
    # inline insertions keep their words: "(my) father" -> "my father"
    text = re.sub(r"\(([^)]*)\)", r"\g<1>", text)
    text = re.sub(r"([.?!])(?:\1)+", r"\g<1>", text)
    text = re.sub(r"\s+([.,;:?!])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def model_input_english(text: str) -> str:
    """Form fed to the model: lower-cased, cleaned of annotations."""
    return clean_english_for_mt(text).lower()
