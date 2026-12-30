# 16 new tasks: name -> dict(pre, doc, spec, sig, ref, dev, strong)
def D(*a, h=""): return h + 'test "dev" {\n' + "".join(f"    {x}\n" for x in a) + "}\n"
def S(body, h=""): return h + 'test "strong" {\n' + body + '\n}\n'
N = {}
def add(name, sig, doc, spec, ref, dev, strong, pre=""):
    N[name] = dict(pre=pre, sig=sig, doc=doc, spec=spec, ref=ref, dev=dev, strong=strong)

add("overlap_area", "pub fn overlap_area(a: Rect, b: Rect) -> u64",
 "Area of the intersection of rectangles a and b (0 if they do not overlap).",
 "x0 = larger of a.x and b.x; x1 = smaller of a.x + a.w and b.x + b.w; same for y. If x1 <= x0 or y1 <= y0 return 0, else (x1 - x0) * (y1 - y0).",
 "    let x0 = if a.x > b.x { a.x } else { b.x }\n    let y0 = if a.y > b.y { a.y } else { b.y }\n    let x1 = if a.x + a.w < b.x + b.w { a.x + a.w } else { b.x + b.w }\n    let y1 = if a.y + a.h < b.y + b.h { a.y + a.h } else { b.y + b.h }\n    if x1 <= x0 || y1 <= y0 { return 0 }\n    (x1 - x0) * (y1 - y0)\n}\n",
 D("assert overlap_area(Rect { x: 0, y: 0, w: 4, h: 4 }, Rect { x: 2, y: 2, w: 4, h: 4 }) == 4",
   "assert overlap_area(Rect { x: 0, y: 0, w: 1, h: 1 }, Rect { x: 5, y: 5, w: 1, h: 1 }) == 0"),
 S("""    for ax in 0..5 { for aw in 0..5 { for bx in 0..5 { for bw in 0..5 { for ay in 0..3 { for by in 0..3 {
        let a = Rect { x: ax, y: ay, w: aw, h: 2 }
        let b = Rect { x: bx, y: by, w: bw, h: 3 }
        let n: u64 = 0
        for x in 0..12 { for y in 0..8 { if x >= ax && x < ax + aw && x >= bx && x < bx + bw && y >= ay && y < ay + 2 && y >= by && y < by + 3 { n += 1 } } }
        assert overlap_area(a, b) == n } } } } } }"""),
 pre="@derive(Copy)\npub struct Rect { x: u64, y: u64, w: u64, h: u64 }\n\n")

add("total_area", "pub fn total_area(shapes: [Shape]) -> u64",
 "Sum of the areas of all shapes. A square's area is side * side, a box's is w * h, a dot's is 0.",
 "let s: u64 = 0; for sh in shapes { match sh { Shape.Square { side } => s += side * side, Shape.Box { w, h } => s += w * h, Shape.Dot => {} } }; return s.",
 "    let s: u64 = 0\n    for sh in shapes {\n        match sh {\n            Shape.Square { side } => { s += side * side },\n            Shape.Box { w, h } => { s += w * h },\n            Shape.Dot => {},\n        }\n    }\n    s\n}\n",
 D("assert total_area([Shape.Square { side: 3 }, Shape.Box { w: 2, h: 5 }]) == 19", "assert total_area([Shape.Dot]) == 0"),
 S("""    let v: Vec<Shape> = []
    let want: u64 = 0
    assert total_area(v) == 0
    for i in 0..60 { let k = i % 3
        if k == 0 { v.push(Shape.Square { side: i % 11 })
            want += (i % 11) * (i % 11) }
        if k == 1 { v.push(Shape.Box { w: i, h: i % 7 })
            want += i * (i % 7) }
        if k == 2 { v.push(Shape.Dot) }
        assert total_area(v) == want }"""),
 pre="@derive(Copy)\npub enum Shape { Square { side: u64 }, Box { w: u64, h: u64 }, Dot }\n\n")

add("word_count", "pub fn word_count(s: str) -> u64",
 "Number of words in s. Words are separated by one or more spaces; leading and trailing spaces are ignored.",
 "Keep in_word = false and n = 0. For each byte: if it is a space set in_word = false; else if not in_word then n += 1 and set in_word = true. Return n.",
 "    let n: u64 = 0\n    let inw = false\n    for i in 0..s.len() {\n        if s.byte(i) == ' ' { inw = false } else if !inw { n += 1\n            inw = true }\n    }\n    n\n}\n",
 D('assert word_count("a bc d") == 3', 'assert word_count("") == 0', 'assert word_count("  hi  there ") == 2'),
 S("""    for len in 0..9 { let total: u64 = 1
        for i in 0..len { total = total * 3 }
        for code in 0..total { let s = ""
            let c = code
            for i in 0..len { let d = c % 3
                s.push("ab "[d..d+1])
                c = c / 3 }
            let w: u64 = 0
            for i in 0..len { if s.byte(i) != ' ' && (i + 1 == len || s.byte(i + 1) == ' ') { w += 1 } }
            assert word_count(s) == w } }"""))

add("turnstile", "pub fn turnstile(events: str) -> u64",
 "Simulate a turnstile that starts Locked. 'c' (coin) unlocks it. 'p' (push) passes one person if unlocked and locks it again; pushing while locked does nothing. Return how many people passed.",
 "let st = Gate.Locked; let n: u64 = 0. For each byte e: if e == 'c' set st = Gate.Open. If e == 'p' and st is Gate.Open then n += 1 and st = Gate.Locked. Return n.",
 "    let open = false\n    let n: u64 = 0\n    for i in 0..events.len() {\n        let e = events.byte(i)\n        if e == 'c' { open = true }\n        if e == 'p' && open { n += 1\n            open = false }\n    }\n    n\n}\n",
 D('assert turnstile("cp") == 1', 'assert turnstile("p") == 0', 'assert turnstile("cpcp") == 2'),
 S("""    for len in 0..9 { let total: u64 = 1
        for i in 0..len { total = total * 3 }
        for code in 0..total { let s = ""
            let c = code
            let w: u64 = 0
            let coin = false
            for i in 0..len { let d = c % 3
                s.push("cpx"[d..d+1])
                if d == 0 { coin = true }
                if d == 1 && coin { w += 1
                    coin = false }
                c = c / 3 }
            assert turnstile(s) == w } }"""),
 pre="@derive(Copy)\npub enum Gate { Locked, Open }\n\n")

add("csv_fields", "pub fn csv_fields(line: str) -> u64",
 "Number of comma-separated fields in a CSV line. Commas inside double quotes do not separate fields. The empty line has 1 field.",
 "n = 1; quoted = false. For each byte c: if c == '\"' flip quoted; else if c == ',' and not quoted then n += 1. Return n.",
 "    let n: u64 = 1\n    let q = false\n    for i in 0..line.len() {\n        let c = line.byte(i)\n        if c == '\"' { q = !q } else if c == ',' && !q { n += 1 }\n    }\n    n\n}\n",
 D('assert csv_fields("a,b,c") == 3', 'assert csv_fields("") == 1', 'assert csv_fields("\\"a,b\\",c") == 2'),
 S("""    for len in 0..8 { let total: u64 = 1
        for i in 0..len { total = total * 3 }
        for code in 0..total { let s = ""
            let c = code
            let w: u64 = 1
            let quotes: u64 = 0
            for i in 0..len { let d = c % 3
                if d == 0 { s.push("a") }
                if d == 1 { s.push(",")
                    if quotes % 2 == 0 { w += 1 } }
                if d == 2 { s.push("\\"")
                    quotes += 1 }
                c = c / 3 }
            assert csv_fields(s) == w } }"""))

add("first_unique", "pub fn first_unique(s: str) -> Option<u64>",
 "Index of the first byte of s that occurs exactly once, or None.",
 "let counts: Map<u8, u64> = Map.new(). For each i: let c = s.byte(i); counts.insert(c, (counts.lookup(c) ?? 0) + 1). Then loop i again and return .Some(i) for the first byte whose count is 1; .None after.",
 "    let m: Map<u8, u64> = Map.new()\n    for i in 0..s.len() {\n        let c = s.byte(i)\n        m.insert(c, (m.lookup(c) ?? 0) + 1)\n    }\n    for i in 0..s.len() {\n        if (m.lookup(s.byte(i)) ?? 0) == 1 { return .Some(i) }\n    }\n    .None\n}\n",
 D('assert first_unique("aabc") == .Some(2)', 'assert first_unique("aabb") == .None', 'assert first_unique("") == .None'),
 S("""    for len in 0..8 { let total: u64 = 1
        for i in 0..len { total = total * 3 }
        for code in 0..total { let s = ""
            let c = code
            for i in 0..len { let d = c % 3
                s.push("abc"[d..d+1])
                c = c / 3 }
            let w: u64 = 99
            for i in 0..len { let k: u64 = 0
                for j in 0..len { if s.byte(i) == s.byte(j) { k += 1 } }
                if k == 1 && w == 99 { w = i } }
            if w == 99 { assert first_unique(s) == .None } else { assert first_unique(s) == .Some(w) } } }"""))

add("first_duplicate", "pub fn first_duplicate(xs: [u64]) -> Option<u64>",
 "The first value in xs that has already appeared earlier, or None.",
 "let seen: Set<u64> = Set.new(). For each x: if seen.contains(x) return .Some(x); else seen.insert(x). Return .None.",
 "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        if !seen.insert(x) { return .Some(x) }\n    }\n    .None\n}\n",
 D("assert first_duplicate([1,2,3,2,1]) == .Some(2)", "assert first_duplicate([1,2,3]) == .None", "assert first_duplicate([]) == .None"),
 S("""    for n in 0..8 { let total: u64 = 1
        for i in 0..n { total = total * 4 }
        for code in 0..total { let xs: Vec<u64> = []
            let c = code
            for i in 0..n { xs.push(c % 4 * 1000000)
                c = c / 4 }
            let w: u64 = 1
            for i in 0..n { for j in 0..i { if xs[i] == xs[j] && w == 1 { w = xs[i] } } }
            if w == 1 { assert first_duplicate(xs) == .None } else { assert first_duplicate(xs) == .Some(w) } } }"""))

add("to_hex", "pub fn to_hex(data: [u8]) -> str",
 "Lowercase hex encoding of data, two characters per byte.",
 "let digits = \"0123456789abcdef\"; let out = \"\". For each b: let v = b.to_u64(); push digits[v / 16..v / 16 + 1] then digits[v % 16..v % 16 + 1]. Return out.",
 "    let digits = \"0123456789abcdef\"\n    let out = \"\"\n    for b in data {\n        let v = b.to_u64()\n        out.push(digits[v / 16..v / 16 + 1])\n        out.push(digits[v % 16..v % 16 + 1])\n    }\n    out\n}\n",
 D('assert to_hex([255, 16]) == "ff10"', 'assert to_hex([]) == ""', 'assert to_hex([5]) == "05"'),
 S("""    let d = "0123456789abcdef"
    let v: Vec<u8> = []
    for n in 0..256 { v.push(n.to_u8())
        let g = to_hex(v)
        assert g.len() == 2 * (n + 1)
        for i in 0..n+1 { assert g.byte(2 * i) == d.byte(i / 16)
            assert g.byte(2 * i + 1) == d.byte(i % 16) } }"""))

add("rgb565", "pub fn rgb565(r: u8, g: u8, b: u8) -> u16",
 "Pack 8-bit r, g, b into RGB565: top 5 bits of r, top 6 bits of g, top 5 bits of b (r highest).",
 "((r.to_u16() >> 3) << 11) | ((g.to_u16() >> 2) << 5) | (b.to_u16() >> 3)",
 "    ((r.to_u16() >> 3) << 11) | ((g.to_u16() >> 2) << 5) | (b.to_u16() >> 3)\n}\n",
 D("assert rgb565(255, 255, 255) == 65535", "assert rgb565(0, 0, 0) == 0", "assert rgb565(255, 0, 0) == 63488"),
 S("""    for i in 0..256 { let c = i.to_u8()
        assert rgb565(c, 0, 0).to_u64() == (i / 8) * 2048
        assert rgb565(0, c, 0).to_u64() == (i / 4) * 32
        assert rgb565(0, 0, c).to_u64() == i / 8
        let j = (i * 37 + 11) % 256
        let k = (i * 101 + 3) % 256
        assert rgb565(c, j.to_u8(), k.to_u8()).to_u64() == (i / 8) * 2048 + (j / 4) * 32 + k / 8 }"""))

add("sum_values", "pub fn sum_values(s: str) -> u64 fails { std.Malformed }",
 "s is a list like \"a=1;b=22;c=3\". Return the sum of the numbers. The empty string sums to 0. Fail with std.Malformed if an entry has no '=' or its value is empty or not all digits.",
 "If s.is_empty() return 0. For each part in s.split(\";\"): let kv = part.split(\"=\"); fail std.Malformed { at: 0 } unless kv.len() == 2 and kv[1] is non-empty; parse kv[1] digit by digit, failing on a non-digit; add to total. Return total.",
 "    if s.is_empty() { return 0 }\n    let total: u64 = 0\n    for part in s.split(\";\") {\n        let kv = part.split(\"=\")\n        if kv.len() != 2 { fail std.Malformed { at: 0 } }\n        let v = kv[1]\n        if v.is_empty() { fail std.Malformed { at: 0 } }\n        let n: u64 = 0\n        for i in 0..v.len() {\n            let c = v.byte(i)\n            if c < '0' || c > '9' { fail std.Malformed { at: i } }\n            n = n * 10 + (c - '0').to_u64()\n        }\n        total += n\n    }\n    total\n}\n",
 D('assert sum_values("a=1;b=22")? == 23', 'assert sum_values("")? == 0', 'assert (try sum_values("a")).is_err()'),
 S("""    for a in 0..40 { for b in 0..40 { let x = a * 13
        assert sum_values("k=$x;yy=$b")? == x + b
        assert sum_values("z=$x")? == x
        assert sum_values("p=1;q=$x;r=$b")? == 1 + x + b } }
    assert (try sum_values("a=")).is_err()
    assert (try sum_values("a=1;b")).is_err()
    assert (try sum_values("a=x")).is_err()
    assert (try sum_values("a=1x")).is_err()
    assert (try sum_values("a=-1")).is_err()
    assert (try sum_values("abc")).is_err()
    assert (try sum_values("a=1;b=2;c=?")).is_err()"""))

add("format_hms", "pub fn format_hms(secs: u64) -> str",
 "Format seconds as H:MM:SS, e.g. 3661 -> \"1:01:01\". Minutes and seconds are always two digits.",
 "h = secs / 3600; m = secs % 3600 / 60; s = secs % 60. let pm = if m < 10 { \"0$m\" } else { \"$m\" }; same for seconds as ps. Return \"$h:$pm:$ps\".",
 "    let h = secs / 3600\n    let m = secs % 3600 / 60\n    let s = secs % 60\n    let pm = if m < 10 { \"0$m\" } else { \"$m\" }\n    let ps = if s < 10 { \"0$s\" } else { \"$s\" }\n    \"$h:$pm:$ps\"\n}\n",
 D('assert format_hms(3661) == "1:01:01"', 'assert format_hms(0) == "0:00:00"', 'assert format_hms(59) == "0:00:59"'),
 S("""    for h in 0..13 { for m in 0..60 { for s in 0..60 {
        if (s % 7 == 0 || s == 10 || s == 9 || s == 59) {
        let mt = m / 10
        let mo = m % 10
        let st = s / 10
        let so = s % 10
        assert format_hms(h * 3600 + m * 60 + s) == "$h:$mt$mo:$st$so" } } } }"""))

add("caesar", "pub fn caesar(s: str, k: u64) -> Vec<u8>",
 "Caesar cipher: shift each lowercase letter a-z forward by k (wrapping around); all other bytes are unchanged.",
 "let out: Vec<u8> = []. For each i: let c = s.byte(i). If c >= 'a' and c <= 'z', push ('a' + ((c - 'a').to_u64() + k % 26) % 26 converted with .to_u8()); else push c. Return out.",
 "    let out: Vec<u8> = []\n    for i in 0..s.len() {\n        let c = s.byte(i)\n        if c >= 'a' && c <= 'z' {\n            let off = ((c - 'a').to_u64() + k % 26) % 26\n            out.push('a' + off.to_u8())\n        } else {\n            out.push(c)\n        }\n    }\n    out\n}\n",
 D("assert caesar(\"abc\", 1).view_of() == ['b','c','d']", "assert caesar(\"z!\", 1).view_of() == ['a','!']", "assert caesar(\"\", 5).len() == 0"),
 S("""    let abc = "abcdefghijklmnopqrstuvwxyz"
    let other = "AZ 09`{!~"
    for k in 0..80 { let g = caesar(abc, k)
        assert g.len() == 26
        for i in 0..26 { assert g[i] == abc.byte((i + k) % 26) }
        let o = caesar(other, k)
        assert o.len() == other.len()
        for i in 0..other.len() { assert o[i] == other.byte(i) } }
    let big = caesar("a", 18446744073709551615)
    assert big[0] == abc.byte(18446744073709551615 % 26)"""))

add("roman", "pub fn roman(s: str) -> u64",
 "Value of a valid Roman numeral (letters I V X L C D M), with subtractive pairs such as IV = 4 and CM = 900.",
 "Use the helper digit(c). Loop i over 0..s.len(): v = digit(s.byte(i)); if i + 1 < s.len() and v < digit(s.byte(i + 1)) then subtract v from total, else add v. Keep total as i64-free: collect pos and neg separately and return pos - neg.",
 "    let pos: u64 = 0\n    let neg: u64 = 0\n    for i in 0..s.len() {\n        let v = digit(s.byte(i))\n        if i + 1 < s.len() && v < digit(s.byte(i + 1)) { neg += v } else { pos += v }\n    }\n    pos - neg\n}\n",
 D('assert roman("III") == 3', 'assert roman("IV") == 4', 'assert roman("XII") == 12'),
 S("""    let ones = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]
    let tens = ["", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC"]
    let hund = ["", "C", "CC", "CCC", "CD", "D", "DC", "DCC", "DCCC", "CM"]
    let thou = ["", "M", "MM", "MMM"]
    for n in 0..4000 { let s = ""
        s.push(thou[n / 1000])
        s.push(hund[n / 100 % 10])
        s.push(tens[n / 10 % 10])
        s.push(ones[n % 10])
        assert roman(s) == n }"""),
 pre="pub fn digit(c: u8) -> u64 {\n    if c == 'I' { 1 } else if c == 'V' { 5 } else if c == 'X' { 10 } else if c == 'L' { 50 } else if c == 'C' { 100 } else if c == 'D' { 500 } else { 1000 }\n}\n\n")

add("day_of_year", "pub fn day_of_year(y: u64, m: u64, d: u64) -> u64",
 "Ordinal day of the year for date y-m-d (1 January is 1), using is_leap and days_in_month.",
 "total = d; for each month k from 1 up to but not including m, add days_in_month(y, k). Return total.",
 "    let t = d\n    for k in 1..m {\n        t += days_in_month(y, k)\n    }\n    t\n}\n",
 D("assert day_of_year(2023, 1, 1) == 1", "assert day_of_year(2023, 3, 1) == 60", "assert day_of_year(2024, 3, 1) == 61"),
 S("""    let lens = [31u64, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    for y in 1896..2105 { let n: u64 = 0
        let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)
        for m in 1..13 { let len = lens[m - 1] + (if m == 2 && leap { 1 } else { 0 })
            for d in 1..len + 1 { n += 1
                assert day_of_year(y, m, d) == n } } }"""),
 pre="pub fn is_leap(y: u64) -> bool {\n    y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)\n}\n\npub fn days_in_month(y: u64, m: u64) -> u64 {\n    if m == 2 {\n        if is_leap(y) { 29 } else { 28 }\n    } else if m == 4 || m == 6 || m == 9 || m == 11 {\n        30\n    } else {\n        31\n    }\n}\n\n")

add("brackets_ok", "pub fn brackets_ok(s: str) -> bool",
 "True if the brackets () [] {} in s are correctly matched and nested; other bytes are ignored.",
 "let st: Vec<u8> = []. For each byte c: on '(' push ')', on '[' push ']', on '{' push '}'. On a closing bracket: if st.is_empty() or st[st.len() - 1] != c return false, else remove the top with let top = st.pop() ?? 0. At the end return st.is_empty().",
 "    let st: Vec<u8> = []\n    for i in 0..s.len() {\n        let c = s.byte(i)\n        if c == '(' { st.push(')') }\n        if c == '[' { st.push(']') }\n        if c == '{' { st.push('}') }\n        if c == ')' || c == ']' || c == '}' {\n            if st.is_empty() || st[st.len() - 1] != c { return false }\n            let top = st.pop() ?? 0\n        }\n    }\n    st.is_empty()\n}\n",
 D('assert brackets_ok("([]{})")', 'assert !brackets_ok("(]")', 'assert !brackets_ok("(")', 'assert brackets_ok("")'),
 S("""    for len in 0..7 { let total: u64 = 1
        for i in 0..len { total = total * 7 }
        for code in 0..total { let s = ""
            let c = code
            for i in 0..len { let d = c % 7
                s.push("()[]{}a"[d..d+1])
                c = c / 7 }
            let t = s.replace("a", "")
            for i in 0..4 { t = t.replace("()", "").replace("[]", "").replace("{}", "") }
            assert brackets_ok(s) == t.is_empty() } }"""))

add("rle_decode", "pub fn rle_decode(s: str) -> str",
 "Decode run-length text made of (letter, single digit) pairs: \"a3b1\" -> \"aaab\".",
 "let out = \"\"; let i: u64 = 0. While i + 1 < s.len(): let n = (s.byte(i + 1) - '0').to_u64(); push s[i..i+1] n times; i += 2. Return out.",
 "    let out = \"\"\n    let i: u64 = 0\n    while i + 1 < s.len() {\n        let n = (s.byte(i + 1) - '0').to_u64()\n        for k in 0..n {\n            out.push(s[i..i + 1])\n        }\n        i += 2\n    }\n    out\n}\n",
 D('assert rle_decode("a3b1") == "aaab"', 'assert rle_decode("") == ""', 'assert rle_decode("z2") == "zz"'),
 S("""    for a in 0..10 { for b in 0..10 { for c in 0..10 {
        let w = ""
        for i in 0..a { w.push("x") }
        for i in 0..b { w.push("y") }
        for i in 0..c { w.push("x") }
        assert rle_decode("x${a}y${b}x${c}") == w } } }"""))

def prompt(n, style):
    t = N[n]
    doc = f"/// {t['doc']}\n" + (f"/// {t['spec']}\n" if style == "spec" else "")
    return "namespace sandbox\n\n" + t["pre"] + doc + t["sig"] + " {\n"
