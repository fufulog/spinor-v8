"""A byte-stream client for one resident Spinor-V8 CUDA session.

Run 'make -f v8/Makefile session' from microllm first. The model receives
the exact bytes in call order, with no prompt templates or silent eviction.
"""
import json
import subprocess
from array import array
from pathlib import Path

if __package__:
    from .kv_symbols import Symbols
else:
    from kv_symbols import Symbols

MICRO = Path(__file__).resolve().parents[1]
BUILD = MICRO / "runs" / "v8" / "build"


class Session:
    def __init__(self, checkpoint, capacity=262144, *, fp16=False):
        binary = BUILD / ("kv_session_v8_fp16" if fp16 else "kv_session_v8")
        self._proc = subprocess.Popen(
            [binary, Path(checkpoint).resolve(), str(capacity)], cwd=MICRO,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            self.info = self._reply()
        except BaseException:
            self.close()
            raise
        self.pos = 0
        self.symbols = Symbols()
        self._symbol_mark = None
        self.capacity = self.info["capacity"]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._proc.stdin.close()
        self._proc.stdout.close()
        self._proc.wait()

    def _reply(self):
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"V8 session ended (status {self._proc.wait()})")
        reply = json.loads(line)
        if isinstance(reply, dict):
            if "error" in reply:
                raise ValueError(reply["error"])
            if "pos" in reply:
                self.pos = reply["pos"]
        return reply

    def _command(self, name, payload=b""):
        self._proc.stdin.write(name.encode("ascii") + b"\n")
        if payload:
            self._proc.stdin.write(payload)
        self._proc.stdin.flush()
        return self._reply()

    def _check(self, count):
        if not isinstance(count, int) or count < 1 or count > self.capacity - self.pos:
            raise ValueError(f"requested {count} bytes, {self.capacity - self.pos} left")

    def append(self, data):
        """Append a new turn (or part thereof). Return position, top byte and elapsed ms."""
        if isinstance(data, str):
            data = data.encode("utf8")
        if not isinstance(data, bytes):
            raise TypeError("expected str or bytes")
        self._check(len(data))
        result = self._command(f"append {len(data)}", data)
        self.symbols.feed(data)
        return result

    def turn(self, data, *, bias=0.0):
        """Append a Blood query, prioritizing one explicitly named declaration.

        Uses a name and two offsets only. The model generates from K and V
        already in GPU memory. Call this before generation on each new turn.
        """
        if isinstance(data, str):
            data = data.encode("utf8")
        if not isinstance(data, bytes):
            raise TypeError("expected str or bytes")
        self._check(len(data))
        match = self.symbols.select(data)
        if match and match[1][1] <= self.pos - 1024:
            self.focus(*match[1], bias=bias)
        else:
            self.unfocus()
            match = None
        result = self.append(data)
        result["focus"] = match
        return result

    def generate(self, count):
        """Generate exactly count greedy bytes and keep them in the live state."""
        self._check(count)
        data = bytes.fromhex(self._command(f"generate {count}")["hex"])
        self.symbols.feed(data)
        return data

    def logits(self):
        """Return the 256 next-byte logits without mutating the cache."""
        return self._command("logits")

    def reset(self):
        """Explicitly discard this conversation."""
        result = self._command("reset")
        self.symbols = Symbols()
        self._symbol_mark = None
        return result

    def mark(self):
        """Keep one branch point. A subsequent mark replaces this one."""
        result = self._command("mark")
        self._symbol_mark = self.symbols.snapshot()
        return result

    def back(self):
        """Restore the last mark including the recurrent and online Ridge state."""
        result = self._command("back")
        self.symbols = self._symbol_mark.snapshot()
        return result

    def window(self, length):
        """Diagnostic only. Limit subsequent direct attention reads, keeping stored KV."""
        if not isinstance(length, int) or not 1024 <= length <= self.capacity:
            raise ValueError("window outside the allocated cache")
        return self._command(f"window {length}")

    def dense(self, enabled=True):
        """Disable the normal early-exit and value-skip heuristics for subsequent reads."""
        return self._command(f"dense {int(bool(enabled))}")

    def focus(self, begin, end, bias=0.0):
        """Prioritize already stored KV in [begin,end) for the next turn.

        The extra read uses a short relative distance starting at self.pos.
        Original attention stays on. The input bytes are never resubmitted.
        """
        if not isinstance(begin, int) or not isinstance(end, int) or not 0 <= begin < end <= self.pos-1024:
            raise ValueError("focus requires a span at least 1024 bytes behind the current tip")
        return self._command(f"focus {begin} {end} {float(bias):.9g}")

    def unfocus(self):
        return self._command("unfocus")

    def row(self, at):
        """Read actual decoded cold K,V and cumulative G for one committed position."""
        if not isinstance(at, int) or not 0 <= at < self.pos // 4 * 4:
            raise ValueError("need a position in a complete four-byte block")
        size = self._command(f"read {at}")["bytes"]
        data = self._proc.stdout.read(size)
        if len(data) != size:
            raise RuntimeError("short CUDA row")
        values = array("f")
        values.frombytes(data)
        return values
