"""CPU tests plus optional V8 GPU tests with V8_CHECKPOINT set."""
import os
import unittest

if __package__:
    from .kv_session import Session
    from .kv_symbols import Symbols
else:
    from kv_session import Session
    from kv_symbols import Symbols


class Routing(unittest.TestCase):
    def test_arbitrary_boundaries_and_receiver(self):
        prefix = b'// pub struct Ignore { }\n'
        one = b'@derive(Copy)\npub struct Alpha {\n    pub x: u64, // }\n}\n'
        two = b'pub struct Beta { pub y: u64 }\n'
        three = b'pub fn example() -> str {\n    "}"\n}\n'
        expected = {}
        raw = prefix
        for name, text in ((b"Alpha",one), (b"Beta",two), (b"example",three)):
            expected[name] = (len(raw),len(raw)+len(text))
            raw += text
        for chunk in (1,2,13,len(raw)):
            index = Symbols()
            for i in range(0,len(raw),chunk):
                index.feed(raw[i:i+chunk])
            self.assertEqual(expected, index.spans)
            q = b"pub fn q(a: Alpha, b: Beta) -> u64 {\n    "
            self.assertEqual(index.select(q+b"a.")[0], b"Alpha")
            self.assertEqual(index.select(q+b"b.")[0], b"Beta")
            self.assertIsNone(index.select(b"pub fn q(a: Unknown,b: Beta) { a."))
            self.assertIsNone(index.select(b"AlphaOther"))
            self.assertEqual(index.select(b"/// use Alpha\n")[0], b"Alpha")

    def test_version_and_snapshot(self):
        index = Symbols()
        index.feed(b"pub enum Item { Old }\npub str")
        old = index.snapshot()
        index.feed(b"uct Item { pub current: u64 }\n")
        self.assertEqual(index.spans[b"Item"][0], len(b"pub enum Item { Old }\n"))
        self.assertEqual(old.spans[b"Item"][0], 0)
        old.feed(b"uct Different {}\n")
        self.assertNotIn(b"Different",index.spans)


@unittest.skipUnless(os.getenv("V8_CHECKPOINT"), "set V8_CHECKPOINT for CUDA")
class Live(unittest.TestCase):
    def test_continuation(self):
        with Session(os.environ["V8_CHECKPOINT"],8192,fp16=os.getenv("V8_FP16")=="1") as s:
            with self.assertRaises(ValueError):
                s.generate(1)
            s.append(b"pub struct Axis { pub plum: u64 }\n" + b"// dummy\n"*230)
            for remainder in range(4):
                s.append(b"x"*(4+(remainder-s.pos)%4))
                self.assertEqual(s.pos%4,remainder)
                pos=s.pos
                s.mark()
                cold=s.row(0)
                s.append(b"bogus\x00bytes\n"*101)
                s.window(1024)
                s.dense()
                s.back()
                self.assertEqual(s.pos,pos)
                self.assertEqual(s.row(0),cold)
                prompt="pub fn q(p: Axis) -> u64 {\n    p."
                self.assertEqual(s.turn(prompt)["focus"][0], b"Axis")
                expected=s.generate(24)
                s.back()
                s.turn(prompt)
                self.assertEqual(s.generate(24),expected)
                s.back()
            s.append(bytes(range(256))*4)
            s.append(b"z"*(8192-s.pos))
            last=s.logits()
            self.assertEqual(s.pos,8192)
            with self.assertRaises(ValueError):
                s.append(b"x")
            with self.assertRaises(ValueError):
                s._command("append 1",b"x")  # Verify independent enforcement in C.
            self.assertEqual(s.logits(),last)
            s.reset()
            self.assertFalse(s.symbols.spans)
            with self.assertRaises(ValueError):
                s.back()
            self.assertEqual(s.append("café")["pos"],5)


if __name__ == "__main__":
    unittest.main()
