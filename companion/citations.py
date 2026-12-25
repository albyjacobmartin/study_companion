"""Check what the model cites, and turn its reply into something safe to show.

The model cites numbered passages: [S1], [S2]. Code maps the numbers to file and page, so a page can never
be invented. Every rule fails closed: a section with no valid citation is labelled "not from your notes".
"""
import difflib
import re
import unicodedata
from dataclasses import dataclass

from .pdf import words

GENERAL = "[general]"
# Only square brackets that stand apart count: "(S2)" may be a switch and "GOTO[S1]" is a table entry.
_NUMBERS = r"S\d+(?:\s*(?:,|;|&|and|-|–|\s)\s*S?\d+)*"
# A mark glued to an ordinary word ("derivation[S4]") counts too.
_APART = r"(?:(?<![A-Za-z0-9])|(?-i:(?<=[a-z]{3}))(?<!goto)(?<!action))"
CITATION = re.compile(rf"{_APART}[\[【]\s*({_NUMBERS})\s*[\]】]", re.I)
GENERAL_MARK = re.compile(r"\[\s*(?:general(?: knowledge)?|not from (?:your|the) notes)\s*\]", re.I)
COVERAGE = re.compile(r"^\W*coverage\W*\s*(full|partial|none)\b[^\n]*(?:\n|$)", re.I)
# A source typed out in words, such as "[Notes: unit 1.pdf, p.99]" or "(unit 1.pdf, pages 4-6)". Nobody checked it.
_INSIDE = r"(?:[^\[\]()]|\([^()]*\)|\[[^\[\]]*\])*"
TYPED_SOURCE = re.compile(
    rf"[ \t]*(?:[\[【]\s*(?:from (?:your|the) )?(?:notes?|sources?)\s*[:,]{_INSIDE}[\]】]|[\[(【]{_INSIDE}\.pdf\b{_INSIDE}[\])】])", re.I)
HEADING = re.compile(r"^#{1,6}\s", re.M)
CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]+`)", re.S)
FORMULA = re.compile(r"\\\[(.+?)\\\]|\$\$(.+?)\$\$", re.S)  # on lines of its own
COMMAND = re.compile(r"\\[A-Za-z]+")  # \times or \text: typesetting, not a word of the answer

# A cited statement must share at least this much of its wording with the passage it cites.
# Set from evals/evaluate.py: real citations sit far above it, citations of the wrong passage below.
MIN_SUPPORT = 0.25
# A statement with no citation gets one from the code when nearly all of its wording is in one passage.
AUTO_SUPPORT = 0.75


@dataclass
class Checked:
    text: str  # only valid [S1] marks, plus [general] on every section without one
    cited: list  # passage numbers in order of first use, starting at 1
    grounding: str  # "notes", "mixed" or "general"
    removed: int  # citations that did not hold up
    added: int = 0  # citations the code found for statements the model left unmarked


def split_coverage(text):
    """Separate the model's own judgement ("COVERAGE: partial") from the answer."""
    match = COVERAGE.match(text.lstrip())
    return (match.group(1).lower(), text.lstrip()[match.end() :].lstrip()) if match else (None, text)


def _numbers(group):
    """'S1, S3' -> [1, 3] and 'S1-S3' -> [1, 2, 3]"""
    out = []
    for part in re.split(r"\s*(?:,|;|&|\band\b)\s*|\s+(?=S?\d)", group):
        ends = [int(n) for n in re.findall(r"\d+", part)]
        if len(ends) == 2 and re.search(r"[-–]", part) and 0 < ends[1] - ends[0] < 10:
            out += range(ends[0], ends[1] + 1)
        else:
            out += ends
    return out


def _said(statement):
    return set(words(COMMAND.sub(" ", CITATION.sub(" ", GENERAL_MARK.sub(" ", statement)))))


def support(statement, passage):
    """Share of a statement's meaningful words that also occur in the passage (0 to 1)."""
    said = _said(statement)
    return len(said & set(words(passage))) / len(said) if said else 0.0


def _check_line(line, passages, problems):
    """Keep only the citations in one line that exist and that the passage backs up."""

    def fix(match):
        keep = []
        for number in _numbers(match.group(2)):
            if not 1 <= number <= len(passages) or number in keep:
                problems.append(number)
            elif support(line, f"{passages[number - 1].section} {passages[number - 1].text}") < MIN_SUPPORT:
                problems.append(number)
            else:
                keep.append(number)
        return match.group(1) + "".join(f"[S{n}]" for n in keep) if keep else ""

    return re.sub(r"([ \t]*)" + CITATION.pattern, fix, line, flags=re.I)


def _find_source(line, passages):
    """The passage an unmarked statement clearly comes from, or None."""
    if len(_said(line)) < 5 or re.match(r"\s*(?:#|\|[\s:|-]+$|\*\*Understood need)", line):
        return None
    scores = [support(line, f"{p.section} {p.text}") for p in passages]
    best = max(range(len(scores)), key=scores.__getitem__)
    return best + 1 if scores[best] >= AUTO_SUPPORT else None


def _add_sources(text, passages):
    """Cite unmarked statements whose wording is clearly from the notes. Returns (text, how many)."""
    lines, added = text.split("\n"), 0
    for i, line in enumerate(lines):
        if line.lstrip().startswith("|") or CITATION.search(line) or GENERAL_MARK.search(line) or line.rstrip().endswith(("?", ":")):
            continue
        number = _find_source(line, passages)
        if number:
            lines[i], added = f"{line.rstrip()} [S{number}]", added + 1
    return "\n".join(lines), added


def _one_line(formula):
    """A display formula on one line with its citation behind it: inside, a citation would break the formula."""
    inside = " ".join((formula.group(1) or formula.group(2)).split())
    marks = "".join(mark.group() for mark in CITATION.finditer(inside))
    return f"\\[{CITATION.sub('', inside).strip()}\\]" + (f" {marks}" if marks else "")


def check(text, passages, coverage=None):
    """Validate every citation, find missing ones, and label whatever is not backed by the notes."""
    problems, added = [], 0
    text = re.sub(r"^#+\s*\**Understood need\**:?\**[ \t]*\n+", "**Understood need:** ", text, flags=re.I | re.M)
    if coverage == "none" or not passages:
        passages = []
    text = GENERAL_MARK.sub(GENERAL, text)
    text = TYPED_SOURCE.sub(lambda m: problems.append(m.group()) or "", text)
    parts = re.split(r"(```.*?(?:```|\Z))", text, flags=re.S)
    for i in range(0, len(parts), 2):
        lines = FORMULA.sub(_one_line, parts[i]).split("\n")
        parts[i] = "\n".join(_check_line(line, passages, problems) for line in lines)
    text = "".join(parts)
    if passages and "```" not in text:
        text, added = _add_sources(text, passages)

    starts = [m.start() for m in HEADING.finditer(text)]
    blocks = [text[: starts[0]]] + [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])] if starts else [text]
    kinds, out = [], []
    for i, block in enumerate(blocks):
        body = HEADING.sub("", block, count=1)
        is_intro = bool(starts) and i == 0  # the "Understood need" line is about the student, not a fact
        if is_intro or not words(re.sub(r"^.*\n?", "", body, count=1) if starts else body):
            out.append(GENERAL_MARK.sub("", block) if is_intro else block)
            continue
        cited, general = bool(CITATION.search(block)), GENERAL in block
        kinds.append("mixed" if cited and general else "notes" if cited else "general")
        if not cited:
            block = f"{block.replace(GENERAL, '').rstrip()}\n\n{GENERAL}\n\n"
        out.append(block)
    text = re.sub(r"\n{3,}", "\n\n", "".join(out)).strip()
    cited = list(dict.fromkeys(n for m in CITATION.finditer(text) for n in _numbers(m.group(1))))
    whole = set(kinds)
    grounding = "general" if not cited else "notes" if whole == {"notes"} else "mixed"
    return Checked(text, cited, grounding, len(problems), added)


def strip_marks(text):
    return re.sub(r"[ \t]{2,}", " ", GENERAL_MARK.sub("", CITATION.sub("", TYPED_SOURCE.sub("", text))))


# ---------------------------------------------------------------- quotes
def _letters(text):
    """Only letters, digits and vowel signs, so spacing and punctuation do not matter. Works for Hindi too."""
    text = unicodedata.normalize("NFKC", COMMAND.sub(" ", text)).lower()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in "LNM")


def find_quote(quote, passages, preferred=None):
    """The number of the passage that really contains the quote, or None. The model must copy, not paraphrase."""
    wanted = _letters(quote)
    if len(wanted) < (6 if re.search(r"\d", quote) else 12):  # "pH 6.5-8.5" is short but exact
        return None
    order = sorted(range(1, len(passages) + 1), key=lambda n: n != preferred)
    for number in order:
        if wanted in _letters(passages[number - 1].text):
            return number
    said = words(quote, keep_stopwords=True)  # allow a dropped bullet or a small slip
    for number in order:
        text = words(passages[number - 1].text, keep_stopwords=True)
        for i in range(max(1, len(text) - len(said) + 1)):
            window = text[i : i + len(said) + 2]
            if len(said) >= 5 and sum(w in window for w in said) >= 0.85 * len(said):
                return number
    return None


def quoted_from(quote, text):
    """Does the quote really occur in the text? Works in any language; allows "..." and a corrected spelling."""
    parts = [part for part in re.split(r"\.{3}|…", quote) if len(_letters(part)) >= 3]
    if not parts or sum(len(_letters(part)) for part in parts) < 5:
        return False
    whole = _letters(text)
    if all(_letters(part) in whole for part in parts):
        return True
    there = [_letters(word) for word in text.split()]
    asked = [_letters(word) for word in " ".join(parts).split() if _letters(word)]
    close = sum(1 for word in asked if word in there or difflib.get_close_matches(word, there, n=1, cutoff=0.75))
    return len(asked) >= 3 and close >= 0.85 * len(asked)


# ---------------------------------------------------------------- LaTeX written outside a formula
SYMBOLS = """
rightarrow → to → longrightarrow → Rightarrow ⇒ leftarrow ← leftrightarrow ↔ times × cdot · div ÷ pm ± ast ∗ circ ∘
leq ≤ le ≤ geq ≥ ge ≥ neq ≠ ne ≠ approx ≈ equiv ≡ propto ∝ infty ∞ sum ∑ in ∈ notin ∉ subseteq ⊆ cup ∪ cap ∩ emptyset ∅
forall ∀ exists ∃ ldots … dots … cdots … alpha α beta β gamma γ delta δ epsilon ε varepsilon ε eta η theta θ lambda λ mu μ
pi π rho ρ sigma σ tau τ phi φ omega ω Delta Δ Sigma Σ Omega Ω
""".split()
SYMBOLS = dict(zip(SYMBOLS[::2], SYMBOLS[1::2]))
# Formulas and Windows paths match first and are left alone.
BARE_COMMAND = re.compile(r"\\\(.+?\\\)|\\\[.+?\\\]|\$\$.+?\$\$|\b[A-Za-z]:\\\S*|\\([A-Za-z]+)(?![A-Za-z\\]|\.\w)", re.S)


def readable(text):
    """Symbols for LaTeX commands written outside a formula: "E \\rightarrow T" becomes "E → T".

    shortcut: single commands only, so \\frac{a}{b} stays as typed; extend it when a real reply has one.
    """
    parts = CODE.split(text)
    parts[::2] = [BARE_COMMAND.sub(lambda m: SYMBOLS.get(m.group(1), m.group()), part) for part in parts[::2]]
    return "".join(parts)


# ---------------------------------------------------------------- display
IMAGE = re.compile(r"!\[([^\[\]]*)\]\([^)]*\)")
_ADDRESS = r"\(\s*(?:<|&lt;)?(?:www\.|(?=[^\s)]*(?::[^\s)]|//|&)))[^\s)]*(?:\s[^)]*)?\)"  # links to the notes are relative
LINK = re.compile(rf"\[([^\[\]]*)\]{_ADDRESS}", re.I)
ADDRESS = re.compile(rf"\]{_ADDRESS}", re.I)
LINK_LABEL = re.compile(r"^([ \t>*+\-\d.)]*)\[(?=(?:\\.|[^\[\]\\])+\]:)", re.M)  # "[1]: http://..." defines a link for use elsewhere
HTML = re.compile(r"<(?=[a-zA-Z/!])")
_MARK = rf"(?:[\[【]\s*{_NUMBERS}\s*[\]】]|\[general\])"
MARKS = re.compile(rf"([ \t]*){_APART}({_MARK}(?:[ \t]*{_MARK})*)(?:[ \t]*([.,;:?!]+)(?=[\s|)*_\"'”]|$))?", re.I)
TIMES = re.compile(r"(?<=[\w)\]'′])\*(?=[\w(])")  # "id*id" is a product, not the start of italics
BULLET = re.compile(r"^([ \t]*)[•‣◦▪●○■][ \t]*")
LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d{1,3}[.)])[ \t]+\S")


def to_markdown(text, chip=None, general="*Not from your notes*"):
    """Streamlit markdown from a checked reply.

    `chip(number)` returns the markdown for a citation; without it, citations are left out. A plain $ stays a
    dollar sign (compiler notes use it as the end marker), and formulas come from \\( \\) and \\[ \\]. Images and
    outside links are dropped: text hidden in a PDF could otherwise make the page call an outside address.
    """
    out = []
    for i, part in enumerate(CODE.split(text)):
        if i % 2:
            out.append(part)
            continue
        part = HTML.sub("&lt;", TYPED_SOURCE.sub("", readable(part)))
        part = part.replace("\\$", "$").replace("$", "\\$")
        part = TIMES.sub(r"\\*", part)
        part = re.sub(r"\\\[(.+?)\\\]", lambda m: f"\n$$\n{_math(m)}\n$$\n", part, flags=re.S)
        part = re.sub(r"\\\((.+?)\\\)", lambda m: f"${_math(m)}$", part, flags=re.S)
        out.append(_without_links(MARKS.sub(lambda m: _place(m, chip, general), part)))
    return _tidy_lines("".join(out))


def _without_links(text):
    """Last step, so nothing can put a link together afterwards. Only links to the notes themselves remain."""
    text = ADDRESS.sub("]", LINK.sub(r"\1", IMAGE.sub(r"\1", text))).replace("![", "! [")
    return LINK_LABEL.sub(r"\1\\[", text)


def _math(match):
    return match.group(1).replace("\\*", "*").strip().replace("&lt;", "<").replace("\\\\$", "\\$")


def _place(match, chip, general):
    """Show the marks after the punctuation ("done. [p. 2]"), or remove them together with the space before."""
    gap, marks, end = match.group(1), match.group(2), match.group(3) or ""
    before = match.string[: match.start()][-1:]
    if end and before in tuple(".,;:?!"):
        end = ""  # "done. [S1]." already has its full stop
    shown = []
    for mark in re.findall(_MARK, marks, re.I):
        if mark.lower() == GENERAL:
            shown += [general] if general else []
        elif chip:
            shown += [chip(number) for number in _numbers(mark.strip("[]【】 "))]
    if not shown:
        return end
    return end + (gap if before in ("", "\n") and not end else " ") + " ".join(shown)


def _tidy_lines(text):
    """Turn typed bullets into real lists, start a list after a blank line, and leave no empty paragraphs."""
    out, in_code, in_list = [], False, False
    for line in text.split("\n"):
        fence = line.lstrip().startswith("```")
        if fence or in_code:
            in_code, in_list = in_code != fence, False
            out.append(line)
            continue
        line = BULLET.sub(r"\1- ", line)
        if not line.strip():
            in_list = False
            if out and out[-1].strip():
                out.append("")
            continue
        item = bool(LIST_ITEM.match(line))
        if item and not in_list and out and out[-1].strip() and not HEADING.match(out[-1]):
            out.append("")
        in_list = item or (in_list and not HEADING.match(line))
        out.append(line)
    return "\n".join(out).rstrip("\n")


def while_streaming(text):
    """Hide a half-written mark at the end, so the reader never sees "[S" or an open formula flicker past."""
    if re.match(r"\W*c?o?v?e?r?a?g?e?\W*[a-z]*$", text, re.I) and "\n" not in text and len(text) < 24:
        return ""
    text = TYPED_SOURCE.sub("", split_coverage(text)[1])
    text = re.sub(rf"[ \t]*{_APART}[\[【]\s*(?:S\d*[\dS,;&\s–-]*|(?:g|n|from |sources?\b)[^\]\n]*)?$", "", text, flags=re.I)
    for opening, closing in (("\\(", "\\)"), ("\\[", "\\]")):
        if text.count(opening) > text.count(closing):
            text = text[: text.rfind(opening)]
    return re.sub(r"\\[A-Za-z]*$", "", text)
