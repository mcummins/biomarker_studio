"""Parse Cronometer "detailed report" PDFs (printed from the web diary).

The CSV servings export no longer carries per-food nutrition, but the
printable diary still shows, for every entry, its energy and (for
non-gram units) its weight in grams, plus kcal/protein/carbs/fat per meal:

    8:11 AM   Bulk Supplements, Creatine Monohydrate   1  x 2 tsp — 5g      0 kcal
    Breakfast                          631 kcal • 26 g protein • 16 g carbs • 28 g fat

This module turns those PDFs into two tables:

    entries: day, group, seq, time, name, qty, unit, grams, kcal
    meals:   day, group, kcal, protein, carbs, fat

Days that were still lazy-loading when the page was printed show up as
"Loading..." in the PDF; they are returned in ``unloaded_days`` so the
caller can report which dates need re-printing.

Requires poppler's ``pdftotext`` on PATH (``brew install poppler``).
"""
from __future__ import annotations

import html
import re
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

# Column geometry of the printed diary, in PDF points (A4 portrait, Chrome).
# Time, name and kcal columns sit at fixed x positions; the quantity/unit
# columns are auto-sized per day, so their boundary is measured per day (the
# quantity is right-aligned, i.e. every row of a day shares the same xMax).
X_GROUP_MAX = 48.0       # meal headers start at x~41
X_TIME_MAX = 120.0       # time column starts at x~53
X_NAME_MIN = 145.0       # food name column starts at x~153
X_KCAL_WORD = 455.7      # the literal "kcal" of an entry row
X_KCAL_NUM_RIGHT = 446.7 # the kcal figure is right-aligned here
X_RIGHT_MAX = 480.0      # ignore "SHOW MORE" etc. to the right of this
ROW_GAP = 15.0           # lines within a row are <=13.5pt apart; rows are >=16.5pt apart

_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_WORD = re.compile(
    r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>'
)
_DAY = re.compile(r"Diary for \w+, (\w+ \d{1,2}, \d{4})")
_GRAMS = re.compile(r"\s*—\s*([\d.]+)\s*g\s*$")


@dataclass
class Word:
    x0: float
    y0: float
    x1: float
    text: str


@dataclass
class ParsedDiary:
    entries: List[dict] = field(default_factory=list)
    meals: List[dict] = field(default_factory=list)
    days_seen: List[str] = field(default_factory=list)
    unloaded_days: List[str] = field(default_factory=list)
    notes: List[dict] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)


def _pages(pdf_path: str) -> List[List[Word]]:
    xml = subprocess.run(
        ["pdftotext", "-bbox", pdf_path, "-"], check=True, capture_output=True
    ).stdout.decode("utf-8", errors="replace")
    pages = []
    for chunk in xml.split("<page ")[1:]:
        words = []
        for x0, y0, x1, _y1, text in _WORD.findall(chunk):
            text = html.unescape(text).strip()
            if text:
                words.append(Word(float(x0), float(y0), float(x1), text))
        pages.append(words)
    return pages


def _lines(words: List[Word]) -> List[Tuple[float, List[Word]]]:
    """Group words that share a baseline, top to bottom, each left to right."""
    out: List[Tuple[float, List[Word]]] = []
    for w in sorted(words, key=lambda w: (w.y0, w.x0)):
        if out and abs(out[-1][0] - w.y0) < 1.0:
            out[-1][1].append(w)
        else:
            out.append((w.y0, [w]))
    for _y, ws in out:
        ws.sort(key=lambda w: w.x0)
    return out


def _join(words: List[Word]) -> str:
    return " ".join(w.text for w in sorted(words, key=lambda w: (round(w.y0, 1), w.x0)))


# The table is laid out per day: a long unit text ("large - 4 1/2\" diameter") widens it and pushes
# the calorie column right.  ``_shift`` is how far the current day's column sits from the usual place.
_shift = 0.0


def _day_shifts(pages: List[List[Word]]) -> Dict[str, float]:
    """Each day's calorie-column offset from X_KCAL_WORD, read off its own rows."""
    from collections import Counter

    votes: Dict[str, Counter] = {}
    day = None
    for words in pages:
        for _y, ws in _lines(words):
            m = _DAY.search(" ".join(w.text for w in ws))
            if m:
                day = datetime.strptime(m.group(1), "%B %d, %Y").strftime("%Y-%m-%d")
                continue
            if day is None:
                continue
            for w in ws:
                if w.text == "kcal" and w.x0 > 420:          # meal headers carry theirs further left
                    votes.setdefault(day, Counter())[round(w.x0, 1)] += 1
    return {d: c.most_common(1)[0][0] - X_KCAL_WORD for d, c in votes.items()}


def _anchor(words: List[Word]) -> Optional[Tuple[float, Word, Word]]:
    """(baseline y, kcal figure, 'kcal' word) of a table row, if it has one."""
    for w in words:
        if w.text == "kcal" and abs(w.x0 - X_KCAL_WORD - _shift) < 3:
            same = [v for v in words if abs(v.y0 - w.y0) < 1.0]
            nums = [v for v in same if _NUM.match(v.text) and abs(v.x1 - X_KCAL_NUM_RIGHT - _shift) < 3]
            if nums:
                return w.y0, nums[-1], w
    return None


def _qty_edge(blocks: List[List[Word]]) -> Optional[float]:
    """Right edge shared by the quantity figures of one day's table."""
    from collections import Counter

    votes: Counter = Counter()
    for block in blocks:
        anchor = _anchor(block)
        if anchor is None:
            continue
        y, kcal_num, _ = anchor
        for w in block:
            if w is not kcal_num and abs(w.y0 - y) < 1.0 and _NUM.match(w.text) and w.x0 > X_NAME_MIN:
                votes[round(w.x1 * 2) / 2] += 1     # 0.5pt bins
    return votes.most_common(1)[0][0] if votes else None


def _parse_block(words: List[Word], qty_edge: Optional[float]) -> Optional[dict]:
    """One table row (possibly wrapped over several lines) -> entry dict."""
    anchor = _anchor(words)
    if anchor is None:
        return None
    y, kcal_num, kcal_word = anchor
    qty_word = None
    if qty_edge is not None:
        cands = [w for w in words if abs(w.y0 - y) < 1.0 and _NUM.match(w.text)
                 and w is not kcal_num and abs(w.x1 - qty_edge) < 1.0]
        qty_word = cands[-1] if cands else None
    edge = qty_edge if qty_edge is not None else 330.0 + _shift
    skip = {id(kcal_num), id(kcal_word), id(qty_word)}
    time_words = [w for w in words if w.x0 < X_TIME_MAX]
    name_words = [w for w in words if X_NAME_MIN <= w.x0 < edge + 2 and id(w) not in skip]
    unit_words = [w for w in words if w.x0 >= edge + 2 and id(w) not in skip]
    unit = _join(unit_words)
    grams = None
    m = _GRAMS.search(unit)
    if m:
        grams = float(m.group(1))
        unit = unit[: m.start()].strip()
    return {
        "time": _join(time_words),
        "name": _join(name_words),
        "qty": float(qty_word.text) if qty_word is not None else None,
        "unit": unit,
        "grams": grams,
        "kcal": float(kcal_num.text),
    }


def parse_pdf(pdf_path: str) -> ParsedDiary:
    global _shift
    result = ParsedDiary()
    day: Optional[str] = None
    group: Optional[str] = None
    # pass 1: cut the page stream into table rows ("blocks") per day/meal
    rows: List[dict] = []            # {day, group, words}
    pending: List[Word] = []         # anchor-less fragment carried over a page break

    pages = _pages(pdf_path)
    shifts = _day_shifts(pages)
    _shift = 0.0
    for page_no, words in enumerate(pages, start=1):
        words = [w for w in words if w.text not in ("SHOW", "MORE")]
        block: List[Word] = list(pending)
        pending = []
        prev_y: Optional[float] = None
        rows_on_page = 0

        def close(block: List[Word], last_on_page: bool = False):
            nonlocal pending, rows_on_page
            if not block or day is None or group is None:
                return
            if _anchor(block) is not None:
                rows.append({"day": day, "group": group, "words": block})
                rows_on_page += 1
            elif last_on_page:
                pending = block          # row continues on the next page
            elif rows and rows_on_page == 0 and rows[-1]["day"] == day and rows[-1]["group"] == group:
                rows[-1]["words"] = rows[-1]["words"] + block   # tail of a row split by the page break
            else:
                text = _join(block)
                # diary notes and (in Uncategorized) biometrics have no kcal figure
                if text and "Loading" not in text and group != "Uncategorized":
                    result.notes.append({"day": day, "group": group, "text": text})

        for y, ws in _lines(words):
            text = " ".join(w.text for w in ws)
            m = _DAY.search(text)
            if m:
                close(block)
                block = []
                day = datetime.strptime(m.group(1), "%B %d, %Y").strftime("%Y-%m-%d")
                _shift = shifts.get(day, 0.0)
                group = None
                result.days_seen.append(day)
                prev_y = y
                continue
            if "protein" in text and "carbs" in text and ws[0].x0 < X_GROUP_MAX:
                close(block)
                block = []
                head = re.match(
                    r"(.+?)\s+(-?[\d.]+) kcal • (-?[\d.]+) g protein • (-?[\d.]+) g carbs • (-?[\d.]+) g fat",
                    text,
                )
                if head and day is not None:
                    group = head.group(1).strip()
                    result.meals.append(
                        {
                            "day": day,
                            "group": group,
                            "kcal": float(head.group(2)),
                            "protein": float(head.group(3)),
                            "carbs": float(head.group(4)),
                            "fat": float(head.group(5)),
                        }
                    )
                prev_y = y
                continue
            if text.startswith(("Energy Summary", "Nutrients for", "Nutrition Scores")):
                # per-day nutrient summary printed after the diary table
                close(block)
                block = []
                group = None
                prev_y = y
                continue
            if day is None or group is None:
                continue
            ws = [w for w in ws if w.x0 < X_RIGHT_MAX + _shift]
            if not ws:
                continue
            if prev_y is not None and block and y - prev_y >= ROW_GAP:
                close(block)
                block = []
            block.extend(ws)
            prev_y = y
        close(block, last_on_page=True)

    # pass 2: the quantity column edge is shared by all rows of a day
    by_day: Dict[str, List[dict]] = {}
    for row in rows:
        by_day.setdefault(row["day"], []).append(row)
    for d, day_rows in by_day.items():
        _shift = shifts.get(d, 0.0)
        edge = _qty_edge([r["words"] for r in day_rows])
        seq: Dict[str, int] = {}
        for row in day_rows:
            entry = _parse_block(row["words"], edge)
            if entry is None:
                continue
            g = row["group"]
            entry.update(day=d, group=g, seq=seq.get(g, 0))
            seq[g] = seq.get(g, 0) + 1
            if entry["qty"] is None:
                result.problems.append(f"{d} {g}: no quantity found for '{entry['name'][:60]}'")
            result.entries.append(entry)
    _shift = 0.0
    loaded = {e["day"] for e in result.entries}
    result.unloaded_days = [d for d in result.days_seen if d not in loaded]
    return result


def parse_many(pdf_paths: List[str]) -> ParsedDiary:
    """Parse several PDFs.  When a day appears in more than one file, the copy with the most
    entries wins (a day can be only partly loaded when printed); on a tie, the later file."""
    merged = ParsedDiary()
    by_day_entries: Dict[str, List[dict]] = {}
    by_day_meals: Dict[str, List[dict]] = {}
    seen: Dict[str, bool] = {}
    for path in pdf_paths:
        parsed = parse_pdf(path)
        merged.problems.extend(f"{path.split('/')[-1]}: {p}" for p in parsed.problems)
        merged.notes.extend(parsed.notes)
        loaded = {e["day"] for e in parsed.entries}
        for d in parsed.days_seen:
            seen[d] = seen.get(d, False) or d in loaded
        for d in loaded:
            entries = [e for e in parsed.entries if e["day"] == d]
            if len(entries) >= len(by_day_entries.get(d, [])):
                by_day_entries[d] = entries
                by_day_meals[d] = [m for m in parsed.meals if m["day"] == d]
    for d in sorted(by_day_entries):
        merged.entries.extend(by_day_entries[d])
        merged.meals.extend(by_day_meals.get(d, []))
    merged.days_seen = sorted(seen)
    merged.unloaded_days = sorted(d for d, ok in seen.items() if not ok)
    return merged


if __name__ == "__main__":
    import sys

    parsed = parse_many(sys.argv[1:])
    print(f"days in PDFs: {len(parsed.days_seen)}, with rows: {len({e['day'] for e in parsed.entries})}, "
          f"still 'Loading...': {len(parsed.unloaded_days)}")
    print(f"entries: {len(parsed.entries)}, meal headers: {len(parsed.meals)}, problems: {len(parsed.problems)}")
    for p in parsed.problems[:40]:
        print("  !", p)
