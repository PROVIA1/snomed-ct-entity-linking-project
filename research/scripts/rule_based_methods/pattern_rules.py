import re
from dataclasses import dataclass
from typing import List, Pattern


@dataclass
class SpanMatch:
    start: int
    end: int
    text: str
    rule_name: str


class PatternSpotter:
    """Catches spans that Aho-Corasick misses due to hyphen/boundary issues."""

    def __init__(self):
        self._compile()

    def _compile(self):
        # WBC-8.4, K-3.9, Creat-0.9 -> captures WBC, K, Creat
        self.lab_hyphen = re.compile(
            r"\b([A-Za-z][A-Za-z0-9]{0,8})(?=-\d)"
        )

        # CK(CPK)-640 -> captures "CK(CPK" (gold omits closing paren)
        self.ck_cpk = re.compile(
            r"\b(CK\s*\(\s*CPK)(?=\s*\)-)",
            re.IGNORECASE,
        )

        # Ox3, AOx3, A&Ox3, oriented x3
        self.orientation = re.compile(
            r"\b(?:A{0,2}[&+]?)?O\s*x\s*[123]\b|\boriented\s*x\s*[123]\b",
            re.IGNORECASE,
        )

        # no m/r/g, no c/c/e, no w/r/r
        self.no_slash = re.compile(
            r"\bno\s*\n?\s*(?:m/r/g|c/c/e|w/c/r|w/r/r)\b",
            re.IGNORECASE
        )

        # CN II-XII intact, CNs 2-12
        self.cn_range = re.compile(
            r"\bCNs?\s*\n?\s*(?:II\s*[-–]\s*XII|2\s*[-–]\s*12)(?:\s+(?:intact|grossly\s+intact))?\b",
            re.IGNORECASE,
        )

    def spot(self, text: str) -> List[SpanMatch]:
        spans: List[SpanMatch] = []

        for m in self.lab_hyphen.finditer(text):
            spans.append(SpanMatch(m.start(1), m.end(1), m.group(1), 'lab_hyphen'))

        for m in self.ck_cpk.finditer(text):
            spans.append(SpanMatch(m.start(1), m.end(1), m.group(1), 'ck_cpk'))

        for m in self.orientation.finditer(text):
            spans.append(SpanMatch(m.start(), m.end(), m.group(), 'orientation'))

        for m in self.no_slash.finditer(text):
            spans.append(SpanMatch(m.start(), m.end(), m.group(), 'no_slash'))

        for m in self.cn_range.finditer(text):
            spans.append(SpanMatch(m.start(), m.end(), m.group(), 'cn_range'))

        # Dedupe exact duplicates
        seen = {}
        for s in spans:
            seen[(s.start, s.end)] = s
        return sorted(seen.values(), key=lambda x: x.start)