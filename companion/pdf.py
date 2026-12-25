"""PDF -> pages, topics and chunks. No AI calls, so it is fast, free and testable.

1. Read each page as lines, with the type size and boldness of every line.
2. Drop what is not study material: running headers and footers, page numbers, contents lists.
3. Find the headings: lines in larger type than the body text, or bold lines when there are hardly any.
4. Choose the headings that open a topic. Topics drive the topic map, mastery and practice.
5. Cut the text into chunks that keep every heading together with its content.
"""
import io
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import NamedTuple

from pypdf import PdfReader
from pypdf.errors import DependencyError
from pypdf.generic import ArrayObject, TextStringObject, create_string_object

from .config import CHUNK_OVERLAP, CHUNK_SIZE

LONG_TOPIC = 8000  # characters. A longer topic is split at its subheadings, so that it can be practised
MANY_TOPICS = 40  # from here on, small neighbouring topics (one slide each, say) are merged
SOME_TEXT = 40  # a topic needs at least this much text of its own


class UnreadablePDF(Exception):
    """The message is written for the student."""


@dataclass
class Page:
    number: int
    text: str


@dataclass
class Heading:
    title: str
    level: int  # 1 = largest type
    page: int
    start: int  # offset in the page text


@dataclass
class Topic:
    title: str
    page: int


@dataclass
class Chunk:
    page: int
    start: int  # offsets in the page text, so neighbouring chunks can be joined without repeats
    end: int
    topic: int  # index into Document.topics
    section: str
    text: str


@dataclass
class Document:
    title: str
    pages: list[Page]
    unreadable: list[int]  # pages that show something but hold no text, usually scans
    headings: list[Heading] = field(default_factory=list)
    topics: list[Topic] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)


class Line(NamedTuple):
    text: str
    size: float  # the type size most of its characters use
    bold: bool  # the whole line is bold


# ---------------------------------------------------------------- cleaning
# Word stores bullets and arrows as private-use characters that mean nothing outside its symbol font.
SYMBOL_FONT = {"\uf0e0": "→", "\uf0df": "←", "\uf0de": "⇒", "\uf0b4": "×", "\uf0b1": "±", "\uf0a3": "≤", "\uf0b3": "≥"}
PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")
CHEMISTRY = re.compile(r"(?<=[₀-₉])\s(?=[A-Z][a-z]?(?:[₀-₉(]|\b))")  # "H₂ SO₄" -> "H₂SO₄"
PLAIN = str.maketrans(
    {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st", "\u2010": "-", "\u2011": "-",
     "\x00": None, "\u00ad": None, "\u200b": None, "\ufeff": None}
)


def clean_line(text, code=False):
    """Tidy one line. Program code keeps its indentation."""
    text = re.sub("\u00ad\\s*$", "-", text)  # a soft hyphen at the end of a line splits a word
    text = PRIVATE_USE.sub(lambda m: SYMBOL_FONT.get(m.group(), "•"), text.translate(PLAIN))
    if code:
        return text.replace("\t", "    ").replace("\u00a0", " ").rstrip()
    text = re.sub(r"[^\S\n]+", " ", text)
    text = CHEMISTRY.sub("", text)
    text = re.sub(r"(?<=[₀-₉ₓ])\s+(?=[),.;:\]])", "", text)  # "SO₂ )" -> "SO₂)"
    text = re.sub(r"(?<=[A-Za-z])- (?!(?:and|or|to)\b)(?=[a-z])", "-", text)  # "fine- grained"
    return text.strip()


def join_hyphens(lines, vocabulary):
    """Re-join a word split across two lines. Keep the hyphen in real compounds such as high-energy."""
    out = []
    for line in lines:
        previous = out[-1].text if out else ""
        broken = re.search(r"([A-Za-z]+)-$", previous)
        rest = re.match(r"[A-Za-z]+", line.text)
        if broken and rest and (line.text[0].islower() or broken.group(1)[0].isupper()):
            first, second = broken.group(1).lower(), rest.group().lower()
            is_compound = first + second not in vocabulary and first in vocabulary and second in vocabulary
            glue = "-" if is_compound or line.text[0].isupper() else ""
            out[-1] = out[-1]._replace(text=previous[:-1] + glue + line.text)
        else:
            out.append(line)
    return out


# ---------------------------------------------------------------- reading a page
BOLD_FONT = re.compile(r"bold|black|heavy|demi|cmbx|sfbx", re.I)
CODE_FONT = re.compile(r"mono|courier|consol|menlo|typewriter|cmtt|sftt", re.I)
SHOW_TEXT = (b"Tj", b"TJ", b"'", b'"')
PAINT = (b"f", b"F", b"f*", b"S", b"s", b"B", b"B*", b"b", b"b*")


class _PageReader:
    """Collects a page's lines while pypdf walks through its drawing instructions."""

    def __init__(self, page):
        self.pieces = []  # (text, size, bold, code)
        self.picture = 0.0  # share of the page that its largest image covers
        self.shapes = 0
        self._spelled = []  # for each open marked section: the letters it stands for, or None
        self._area = abs(float(page.mediabox.width) * float(page.mediabox.height)) or 1.0
        page.extract_text(visitor_operand_before=self._instruction, visitor_text=self._text)

    def _instruction(self, operator, operands, cm, tm):
        if operator in SHOW_TEXT and any(letters is not None for letters in self._spelled):
            # Hindi, Kannada and other joined letters: the shapes on the page have no letters of their own, but
            # the section around them says what they spell. Use that once, and nothing for further shapes in it.
            # The zero-width space gives every shape a width; without one, pypdf sees a gap and adds a space.
            # shortcut: Kannada keeps a few stray spaces where one shape is two letters; add widths if that matters.
            i = next(i for i, letters in enumerate(self._spelled) if letters is not None)
            letters, self._spelled[i] = TextStringObject(self._spelled[i] + "\u200b"), ""
            operands[-1] = ArrayObject([letters]) if operator == b"TJ" else letters
        elif operator in (b"BDC", b"BMC"):
            about = operands[1] if len(operands) > 1 else None
            letters = about.get("/ActualText") if isinstance(about, dict) else None
            self._spelled.append(None if letters is None else str(create_string_object(letters)))
        elif operator == b"EMC" and self._spelled:
            self._spelled.pop()
        elif operator in (b"Do", b"INLINE IMAGE"):
            self.picture = max(self.picture, abs(cm[0] * cm[3] - cm[1] * cm[2]) / self._area)
        elif operator in PAINT:
            self.shapes += 1

    def _text(self, text, cm, tm, font, size):
        name = str((font or {}).get("/BaseFont", ""))
        scale = math.hypot(tm[2], tm[3]) * math.hypot(cm[2], cm[3])
        self.pieces.append((text, round((size or 0) * scale, 1), bool(BOLD_FONT.search(name)), bool(CODE_FONT.search(name))))

    def lines(self):
        out, buffer, sizes, bold, code = [], "", Counter(), True, 0
        for text, size, is_bold, is_code in [*self.pieces, ("\n", 0, True, False)]:
            for i, part in enumerate(text.split("\n")):
                if i:  # a newline ended the previous line
                    letters = sum(sizes.values())
                    cleaned = clean_line(buffer, code > letters / 2)
                    if cleaned.strip():
                        out.append(Line(cleaned, sizes.most_common(1)[0][0], bold))
                    buffer, sizes, bold, code = "", Counter(), True, 0
                buffer += part
                if part.strip():
                    n = len(part.strip())
                    sizes[size] += n
                    bold = bold and is_bold
                    code += n * is_code
        return out


def _is_garbled(text):
    """True when the font does not say which letters its shapes stand for, so only codes come out."""
    odd = sum(ch == "\ufffd" or (unicodedata.category(ch) in ("Cc", "Cn", "Co") and ch not in "\n\t") for ch in text)
    return odd > 0.2 * len(text)


def read_page(page):
    """(lines, readable). Not readable means the page shows something that has no usable text, such as a scan."""
    reader = _PageReader(page)
    lines = reader.lines()
    text = "".join(line.text for line in lines)
    if _is_garbled("".join(piece[0] for piece in reader.pieces)):
        return [], False
    if len(text) < SOME_TEXT and reader.picture > 0.5:  # a scan, perhaps stamped "Scanned with ..."
        return [], False
    if len(text) < 20:
        return [], not (reader.picture > 0.05 or reader.shapes > 30)
    return lines, True


# ---------------------------------------------------------------- what is not study material
CONTENTS_LINE = re.compile(r"(?:[.…·]\s?){4,}\s*(?:\d{1,3}|[ivxl]+)\s*$", re.I)  # "Bonding ........ 12"
PAGE_NUMBER = re.compile(r"\W*(?:page\s*)?\d{1,3}(?:\s*(?:/|of)\s*\d{1,3})?\W*", re.I)


def _same_but_numbers(text):
    return re.sub(r"\d+", "#", text)


def drop_furniture(pages, body):
    """Remove headers, footers, page numbers and contents lists. A header is never set in larger type."""
    seen = Counter()
    for _, lines in pages:
        edges = lines[:3] + lines[-3:]
        seen.update({_same_but_numbers(line.text) for line in edges if line.size <= body * 1.04 and len(line.text) > 4})
    running = {text for text, n in seen.items() if n >= 3 and n >= 0.4 * len(pages)}
    out = []
    for number, lines in pages:
        keep = []
        for i, line in enumerate(lines):
            edge = i < 3 or i >= len(lines) - 3
            if edge and (_same_but_numbers(line.text) in running or PAGE_NUMBER.fullmatch(line.text)):
                continue
            if not CONTENTS_LINE.search(line.text):
                keep.append(line)
        out.append((number, keep))
    return out


# ---------------------------------------------------------------- headings
PART = re.compile(r"^(?:unit|module|chapter|lecture|part|lesson|week)\s*[-–:.]?\s*(\d{1,2}|[ivx]{1,5})\b[\s:.)–-]*", re.I)
NUMBER = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})[.):]?\s+(?=\S)")
CONTINUED = re.compile(r"\s*[-–(:]?\s*\(?(?:contd|cont(?:inued)?)\b[. )]*$", re.I)
ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10, "xi": 11, "xii": 12}


def heading_number(title):
    """'7.1 Closure' -> (7, 1); 'Unit IV: Counters' -> (4,); 'Key points' -> ()"""
    part, match = PART.match(title), NUMBER.match(title)
    if part:
        value = part.group(1).lower()
        return (int(value),) if value.isdigit() else (ROMAN[value],) if value in ROMAN else ()
    return tuple(int(n) for n in match.group(1).split(".")) if match else ()


def bare_title(title):
    """'7.1 Closure of an Item Set' -> 'Closure of an Item Set'"""
    return PART.sub("", NUMBER.sub("", title)).strip() or title


def body_type(pages):
    """(size of the body text, smallest size that counts as larger, how far apart equal sizes may be)."""
    used = Counter()
    for _, lines in pages:
        for line in lines:
            used[line.size] += len(line.text)
    if not used:
        return 0, 0, 1
    total, covered, sizes_needed = sum(used.values()), 0, 0
    for _, n in used.most_common():
        covered, sizes_needed = covered + n, sizes_needed + 1
        if covered >= 0.8 * total:
            break
    body = used.most_common(1)[0][0]
    if sizes_needed <= 6:
        return body, body * 1.04, 1.03
    # Text recognised from a scan: the size wobbles from line to line, so only clearly larger lines count.
    covered = 0
    for size, n in sorted(used.items()):
        covered += n
        if covered >= 0.9 * total:
            return size, size * 1.15, 1.12
    return body, body * 1.15, 1.12


def _looks_like_heading(text):
    plain = strip_marks(text)
    letters = sum(ch.isalpha() for ch in plain)
    return (
        len(plain) <= 120
        and letters >= 0.4 * len(plain)
        and bool(re.search(r"[^\W\d_]{3,}|[^\W\d_a-zA-Z]{2,}", plain))  # a real word, in any script
        and not plain.endswith((".", ",", ";"))
        and not re.search(r"[=∫∑√{}]", plain)  # formulas and code
    )


def _is_list(run):
    """Three or more numbered lines in a row with nothing between them are a list, not headings."""
    depths = {len(heading_number(line.text)) for line in run}
    return len(run) >= 3 and len(depths) == 1 and depths != {0}


def _heading_lines(lines, chosen):
    """Indexes of the lines that are headings, leaving out numbered lists in heading type."""
    keep, run = set(), []
    for i, line in enumerate([*lines, None]):
        if line and chosen(i, line) and (not run or run[-1] == i - 1 and lines[run[-1]].size == line.size):
            run.append(i)
            continue
        if not _is_list([lines[j] for j in run]):
            keep.update(run)
        run = [i] if line and chosen(i, line) else []
    return keep


def find_headings(pages):
    """pages: [(number, [Line])]. Returns the headings in order, with their level and position."""
    body, larger, same = body_type(pages)
    amount = sum(len(line.text) for _, lines in pages for line in lines)
    lengths = sorted(len(line.text) for _, lines in pages for line in lines)
    usual = lengths[int(len(lengths) * 0.75)] if lengths else 0

    def is_large(i, line):
        return line.size > larger and _looks_like_heading(line.text)

    large = {number: _heading_lines(lines, is_large) for number, lines in pages}
    count = sum(map(len, large.values()))
    if sum(len(lines[i].text) for number, lines in pages for i in large[number]) > 0.3 * amount:
        large, count = {number: set() for number, _ in pages}, 0  # mostly large type: size says nothing here

    found = []  # [title, size, page, start, end]
    for number, lines in pages:

        def is_bold(i, line):
            """Bold line at body size, followed by running text. A table's header row is followed by short rows."""
            after = next((other for other in lines[i + 1 :] if not other.bold), None)
            return (
                line.bold and line.size >= body * 0.97 and len(line.text) <= 90 and _looks_like_heading(line.text)
                and (after is None or len(after.text) >= 0.5 * usual or bool(re.match(r"[•\-–*]|\d+[.)]", after.text)))
            )

        chosen = large[number]
        if count < 3 or amount / count > 6000:  # hardly any large type: bold lines are the headings
            chosen = chosen | _heading_lines(lines, is_bold)
        offset = 0
        for i, line in enumerate(lines):
            if i in chosen:
                last = found[-1] if found else None
                wrapped = last and last[2] == number and last[4] + 1 == offset and last[1] == line.size
                if wrapped and not heading_number(line.text) and len(last[0]) + len(line.text) < 160:
                    last[0], last[4] = f"{last[0]} {line.text}", offset + len(line.text)
                else:
                    found.append([line.text, line.size, number, offset, offset + len(line.text)])
            offset += len(line.text) + 1

    levels, level, previous = {}, 0, math.inf
    for size in sorted({f[1] for f in found}, reverse=True):
        if size * same < previous:
            level, previous = level + 1, size
        levels[size] = level
    return [Heading(title, levels[size], page, start) for title, size, page, start, _ in found]


# ---------------------------------------------------------------- topics
def rank_headings(headings):
    """For each heading: 1 opens a topic, 2 opens one only if the topic is long, 0 names a section.

    Unit, module or chapter titles come first. Then main numbers: 7.1 to 7.4 belong to topic 7. Then type size:
    the largest type that is used at least three times.
    """
    numbers = [heading_number(h.title) for h in headings]
    majors = [n[0] for n in numbers if n]
    parts = [bool(PART.match(h.title) and n) for h, n in zip(headings, numbers)]
    restarts = sum(b < a for a, b in zip(majors, majors[1:]))
    if sum(parts) >= 2:
        level = max(h.level for h, is_part in zip(headings, parts) if is_part)
        return _rank_by_level(headings, level)
    if len(set(majors)) >= 3:
        highest = min(h.level for h, n in zip(headings, numbers) if n)
        if restarts and sum(h.level < highest for h in headings) > restarts:  # 1, 2, 3 again under each big heading
            return _rank_by_level(headings, highest - 1)
        return _rank_by_number(headings, numbers)
    used = Counter(h.level for h in headings)
    level = next((lv for least in (3, 2, 1) for lv in sorted(used) if used[lv] >= least), 1)
    return _rank_by_level(headings, level)


def _rank_by_level(headings, level):
    below = min((h.level for h in headings if h.level > level), default=0)
    return [1 if h.level <= level else 2 if h.level == below else 0 for h in headings]


def _rank_by_number(headings, numbers):
    ranks, current, level, opened = [], None, 0, 0
    for i, (heading, number) in enumerate(zip(headings, numbers)):
        rank = 0
        if number and number[0] == current:
            level = max(level, heading.level)
            following = next((n for n in numbers[i + 1 :] if n), ())
            if len(number) == 1 and not (following[:1] == number and len(following) > 1):
                ranks[opened], rank, opened = 0, 1, i  # "3. Handles, conflicts..." then "3. Handle": the closer one
            elif len(number) == 2:
                rank = 2
        elif number:
            rank, current, level, opened = 1, number[0], heading.level, i
        elif heading.level <= level or current is None:
            rank, current, level, opened = 1, None, heading.level, i
        ranks.append(rank)
    return ranks


def choose_topics(headings, amounts):
    """[(title, [heading indexes])] in reading order. `amounts`: characters of text under each heading."""
    ranks = rank_headings(headings)
    groups = []  # [title, indexes, title of the topic it was split from]
    for i, rank in enumerate(ranks):
        if rank == 1 or not groups:
            end = next((j for j in range(i + 1, len(ranks)) if ranks[j] == 1), len(ranks))
            split = sum(amounts[i:end]) > LONG_TOPIC and ranks[i:end].count(2) >= 2
            title = CONTINUED.sub("", headings[i].title)
            if groups and groups[-1][0].lower() == title.lower():
                groups[-1][1].append(i)  # "Deadlock (contd.)"
                continue
            parent = title
            groups.append([title, [i], None])
        elif rank == 2 and split:
            groups.append([headings[i].title, [i], parent])
        else:
            groups[-1][1].append(i)

    def size(group):
        return sum(amounts[i] for i in group[1])

    at = 0
    while at < len(groups):  # a topic with next to no text joins its neighbour, so that nothing is lost
        if 0 < size(groups[at]) < SOME_TEXT and len(groups) > 1:
            here, other = groups.pop(at), min(at, len(groups) - 1)
            groups[other][1] = sorted(here[1] + groups[other][1])
        else:
            at += 1
    groups = [g for g in groups if size(g)]
    while len(groups) > MANY_TOPICS:  # merge the smallest neighbours, unless every topic is a good size
        at = min(range(len(groups) - 1), key=lambda i: size(groups[i]) + size(groups[i + 1]))
        if size(groups[at]) + size(groups[at + 1]) > LONG_TOPIC / 4:
            break
        first, second = groups[at], groups.pop(at + 1)
        first[1] += second[1]
        if len(first[0]) + len(second[0]) <= 70:
            first[0] = f"{first[0]} / {second[0]}"
    names = Counter(bare_title(g[0]).lower() for g in groups)
    return [
        (f"{bare_title(parent)}: {bare_title(title)}" if parent and names[bare_title(title).lower()] > 1 else title, indexes)
        for title, indexes, parent in groups
    ]


# ---------------------------------------------------------------- chunks
def split_text(text):
    """[(start, end)] spans of about CHUNK_SIZE characters that start and end at a line or sentence."""
    cuts = [0] + [m.end() for m in re.finditer(r"\n+|(?<=[.;:?!।])\s+(?=\S)", text)]
    if cuts[-1] != len(text):
        cuts.append(len(text))
    pieces = []
    for a, b in zip(cuts, cuts[1:]):
        while b - a > CHUNK_SIZE:  # one very long sentence: fall back to a word boundary
            space = text.rfind(" ", a + CHUNK_SIZE // 2, a + CHUNK_SIZE)
            middle = space + 1 if space > 0 else a + CHUNK_SIZE
            pieces.append((a, middle))
            a = middle
        if b > a:
            pieces.append((a, b))
    spans, first = [], 0
    while first < len(pieces):
        last = first
        while last + 1 < len(pieces) and pieces[last + 1][1] - pieces[first][0] <= CHUNK_SIZE:
            last += 1
        if last + 1 < len(pieces) and pieces[-1][1] - pieces[last + 1][0] < CHUNK_SIZE * 0.2:
            last = len(pieces) - 1  # do not leave a tiny tail behind
        spans.append((pieces[first][0], pieces[last][1]))
        if last == len(pieces) - 1:
            break
        following = last + 1
        while following - 1 > first and pieces[last][1] - pieces[following - 1][0] <= CHUNK_OVERLAP:
            following -= 1
        first = following
    return spans


def _trim(text):
    return text.strip("\n").rstrip()  # leading spaces are code indentation


def _spans(pages, headings):
    """[(page, start, end, heading index)]: the text between one heading and the next. Index -1: before any heading."""
    out, current = [], -1
    for page in pages:
        here = [i for i, h in enumerate(headings) if h.page == page.number]
        starts = [headings[i].start for i in here] + [len(page.text)]
        if starts[0] > 0:
            out.append((page, 0, starts[0], current))  # carries on from the previous page
        for i, end in zip(here, starts[1:]):
            out.append((page, headings[i].start, end, i))
            current = i
    return out


def _own_text(span, headings):
    """Characters in a span that are not the heading itself."""
    page, start, end, i = span
    title = len(headings[i].title) if i >= 0 and headings[i].page == page.number and headings[i].start == start else 0
    return max(0, len(page.text[start:end].strip()) - title)


def build_chunks(spans, headings, owner):
    """Keep whole sections together and pack short ones, so a heading always stays with its content.

    A chunk never crosses a page (its citation is exact) or a topic (its mastery is clear).
    `owner`: {heading index: topic index}. Headings without an owner are page titles with no text.
    """
    chunks = []
    held = None  # [page, start, end, topic, [sections], characters of real text]

    def flush():
        if held and held[5]:
            page, start, end, topic, sections, _ = held
            chunks.append(Chunk(page.number, start, end, topic, "; ".join(sections), _trim(page.text[start:end])))

    for at, span in enumerate(spans):
        page, start, end, i = span
        if i not in owner:
            continue
        topic, own = owner[i], _own_text(span, headings)
        section = bare_title(headings[i].title) if i >= 0 else ""
        last_on_page = at + 1 == len(spans) or spans[at + 1][0] is not page
        if not own and last_on_page:
            continue  # its text starts on the next page, which carries the section name
        if held and held[0] is page and held[3] == topic and held[2] == start:
            only_heading = not held[5]
            if only_heading or (end - held[1] <= CHUNK_SIZE and own):
                held[2], held[5] = end, held[5] + own
                if section and section not in held[4]:
                    held[4] = [section] if only_heading else held[4] + [section]
                if held[2] - held[1] <= CHUNK_SIZE * 1.3:
                    continue
                start, own, held = held[1], held[5], None  # heading plus a long section: split below
        flush()
        held = [page, start, end, topic, [section] if section else [], own]
        if end - start > CHUNK_SIZE * 1.3:
            for a, b in split_text(page.text[start:end]):
                text = _trim(page.text[start + a : start + b])
                chunks.append(Chunk(page.number, start + a, start + b, topic, section, text))
            held = None
    flush()
    return chunks


def _pages_as_topics(doc):
    """No usable headings: a few pages make a topic, named after its first line if that looks like a title."""
    groups = []
    for page in doc.pages:
        first, _, rest = page.text.partition("\n")
        titled = len(first) <= 60 and first[:1].isupper() and _looks_like_heading(first) and len(first) < 0.7 * len(rest.partition("\n")[0])
        if groups and not titled and sum(len(p.text) for p in groups[-1][1]) + len(page.text) <= LONG_TOPIC / 1.5:
            groups[-1][1].append(page)
        else:
            groups.append([first if titled else "", [page]])
    for title, pages in groups:
        numbers = f"Page {pages[0].number}" if len(pages) == 1 else f"Pages {pages[0].number} to {pages[-1].number}"
        doc.topics.append(Topic(title or numbers, pages[0].number))
        for page in pages:
            for a, b in split_text(page.text):
                if page.text[a:b].strip():
                    doc.chunks.append(Chunk(page.number, a, b, len(doc.topics) - 1, "", _trim(page.text[a:b])))


# ---------------------------------------------------------------- the whole document
def _open(data):
    if data[:4] == b"PK\x03\x04":
        raise UnreadablePDF("This looks like a Word, PowerPoint or zip file. Save it as a PDF first, then upload that.")
    if b"%PDF" not in data[:1024]:
        raise UnreadablePDF("This is not a PDF file. Export or print your notes to PDF, then upload that.")
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise UnreadablePDF("This PDF is password-protected. Save a copy without the password and upload that.")
    return reader


def read_pdf(data, name="notes.pdf"):
    """Parse a PDF into a Document. Raises UnreadablePDF with a message for the student."""
    raw, unreadable = [], []
    try:
        reader = _open(data)
        page_count = len(reader.pages)
    except UnreadablePDF:
        raise
    except DependencyError as exc:
        raise UnreadablePDF("This PDF is locked against copying. Open it, print it to a new PDF and upload that.") from exc
    except Exception as exc:  # a damaged file can fail in any way inside the PDF library
        raise UnreadablePDF("This file is damaged and cannot be read. Try exporting it to PDF again.") from exc
    for number in range(1, page_count + 1):
        try:
            lines, readable = read_page(reader.pages[number - 1])
        except Exception:  # one broken page must not cost the student the other pages
            lines, readable = [], False
        if lines:
            raw.append((number, lines))
        if not readable:
            unreadable.append(number)

    body, _, _ = body_type(raw)
    raw = drop_furniture(raw, body)
    vocabulary = set(re.findall(r"[a-z]+", " ".join(line.text for _, lines in raw for line in lines if not line.text.endswith("-")).lower()))
    pages = [(number, join_hyphens(lines, vocabulary)) for number, lines in raw]
    pages = [(number, lines) for number, lines in pages if lines]

    doc = Document(name, [Page(n, "\n".join(line.text for line in lines)) for n, lines in pages], unreadable)
    doc.headings = find_headings(pages)
    spans = _spans(doc.pages, doc.headings)
    amounts = Counter()
    for span in spans:
        amounts[span[3]] += _own_text(span, doc.headings)
    topics = choose_topics(doc.headings, [amounts[i] for i in range(len(doc.headings))]) if doc.headings else []
    if len(topics) == 1 and sum(amounts.values()) > LONG_TOPIC:
        topics = []  # one heading for a long document says too little
    if topics:
        if amounts[-1] >= SOME_TEXT:  # text before the first heading
            topics.insert(0, ("Introduction", [-1]))
        elif amounts[-1]:
            topics[0][1].insert(0, -1)
        owner = {i: t for t, (_, indexes) in enumerate(topics) for i in indexes}
        doc.topics = [Topic(title, next(s[0].number for s in spans if s[3] in indexes)) for title, indexes in topics]
        doc.chunks = build_chunks(spans, doc.headings, owner)
    else:
        doc.headings = []
        _pages_as_topics(doc)
    return doc


# ---------------------------------------------------------------- words, for keyword search and overlap checks
STOPWORDS = frozenset(
    """a about after all also am an and any are as at be because been before being between both but by can could did do
    does doing done during each explain for from get give go had has have having he her here him his how i if in into is
    it its itself just let like make many may me mean means might more most much must my need no not of off on one only
    or other our out over own please same say she should show so some such tell than that the their them then there
    these they this those through to too under until up us use used using very want was we were what when where which
    while who whom whose why will with would you your vs difference define describe""".split()
)
WORD = re.compile(r"[^\W_]+(?:'[a-z]+)?")
MARKS = re.compile("[" + "".join(chr(c) for c in range(0x300, 0x1000) if unicodedata.category(chr(c))[0] == "M") + "\u200c\u200d]")
COMPOUND = re.compile(r"\b([a-z]{2,})-([a-z]{2,})\b")
SPELLING = re.compile(r"i[sz](?:ation|ations|ing|ed|es|e|er|ers)$")  # tokenise, tokenization, tokenizer
SUFFIXES = ("ations", "ation", "ingly", "edly", "ings", "ing", "ies", "ers", "ness", "ment", "ed", "er", "es", "ly", "s")


def strip_marks(text):
    """Letters without accents and vowel signs: é -> e, CO₂ -> CO2.

    Many PDFs store Hindi and Kannada vowel signs out of order, so words are compared by their consonants.
    """
    return MARKS.sub("", unicodedata.normalize("NFKD", text))


def stem(word):
    """Light suffix stripping: enough to match parser / parsing and tokenise / tokenization."""
    word = word.replace("'s", "").replace("'", "").replace("sulph", "sulf")
    if len(word) > 6 and SPELLING.search(word):
        return SPELLING.sub("iz", word)
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3 and not (suffix == "s" and word.endswith("ss")):
            word = word[: -len(suffix)] + ("y" if suffix == "ies" else "")
            break
    if len(word) > 4 and word[-1] == word[-2] and word[-1] not in "ls":
        word = word[:-1]
    return word[:-1] if word.endswith("e") and len(word) > 4 else word


def words(text, keep_stopwords=False):
    """Normalised word stems, in any script."""
    text = strip_marks(text).lower().replace("’", "'")
    text = COMPOUND.sub(r"\1-\2 \1\2", text)  # multi-modal also matches multimodal
    return [stem(w) for w in WORD.findall(text) if keep_stopwords or w not in STOPWORDS]
