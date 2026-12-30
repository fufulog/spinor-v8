"""Streaming name-to-byte-range index for ordinary top-level Blood declarations.

This routes a question to cached tensors. It does not store declaration bodies,
read answers, or synthesize source. Deliberately lexical, not a Blood parser.
"""
import copy
import re


class Symbols:
    _name = re.compile(rb"[a-zA-Z_][a-zA-Z_0-9]*")
    _member = re.compile(rb"\b([a-zA-Z_][a-zA-Z_0-9]*)\.\s*$")
    _typed = re.compile(rb"\b([a-zA-Z_][a-zA-Z_0-9]*)\s*:\s*([a-zA-Z_][a-zA-Z_0-9]*)\b")
    _decl = re.compile(rb"^[ \t]*(?:(?:pub|priv)[ \t]+)?(?:struct|enum|fn|trait)[ \t]+([a-zA-Z_][a-zA-Z_0-9]*)\b")
    _noise = re.compile(rb"""//.*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""")

    def __init__(self):
        self.spans = {}
        self._tail = b""
        self._offset = 0
        self._start = None
        self._symbol = None
        self._depth = 0

    def snapshot(self):
        clone = copy.copy(self)
        clone.spans = self.spans.copy()
        return clone

    def feed(self, chunk):
        """Track ranges across arbitrary turn boundaries, including split names."""
        lines = (self._tail + chunk).split(b"\n")
        self._tail = lines.pop()
        for raw in lines:
            start = self._offset
            self._offset += len(raw) + 1
            line = self._noise.sub(b"", raw)
            if self._depth == 0:
                m = self._decl.match(line)
                if m:
                    self._symbol = m[1]
                    if self._start is None:
                        self._start = start
                elif line.lstrip().startswith(b"@") and self._symbol is None:
                    if self._start is None:
                        self._start = start
                    continue
                elif self._symbol is None:
                    self._start = None
                    continue
            self._depth = max(0,self._depth + line.count(b"{") - line.count(b"}"))
            if self._depth == 0 and b"}" in line and self._symbol:
                self.spans[self._symbol] = (self._start,self._offset)
                self._start = self._symbol = None

    def select(self, question):
        """Prefer a typed receiver, then the last explicitly named symbol."""
        code = self._noise.sub(b"", question)
        receiver = self._member.search(code)
        if receiver:
            name = dict(self._typed.findall(code)).get(receiver[1])
            if name is not None:
                return (name, self.spans[name]) if name in self.spans else None
        for name in reversed(self._name.findall(question)):
            if name in self.spans:
                return name,self.spans[name]
        return None
