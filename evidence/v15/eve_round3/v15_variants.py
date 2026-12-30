V = {}
def D(*a): return 'test "dev" {\n' + "".join(f"    {x}\n" for x in a) + "}\n"
def S(body): return 'test "strong" {\n' + body + '\n}\n'
XS = "    for n in 0..30 { for seed in 0..12 { let xs: Vec<u64> = []\n        for i in 0..n { xs.push((i * 7919 + seed * 31 + i * i * seed) % 23) }\n"
def add(n, sig, doc, ref, dev, strong): V[n] = dict(sig=sig, doc=doc, ref=ref, dev=dev, strong=strong)
add("sum_odd", "pub fn sum_odd(xs: [u64]) -> u64", "Sum of all odd numbers in xs.",
 "    let s: u64 = 0\n    for x in xs { if x % 2 == 1 { s += x } }\n    s\n}\n",
 D("assert sum_odd([1,2,3,4,11]) == 15", "assert sum_odd([]) == 0", "assert sum_odd([2,4]) == 0"),
 S(XS + "        let w: u64 = 0\n        for i in 0..xs.len() { if xs[i] % 2 == 1 { w += xs[i] } }\n        assert sum_odd(xs) == w\n    } }"))
add("count_greater", "pub fn count_greater(xs: [u64], k: u64) -> u64", "Number of elements of xs that are strictly greater than k.",
 "    let n: u64 = 0\n    for x in xs { if x > k { n += 1 } }\n    n\n}\n",
 D("assert count_greater([1,5,9,5], 5) == 1", "assert count_greater([], 0) == 0", "assert count_greater([3,4], 0) == 2"),
 S(XS + "        for k in 0..25 { let w: u64 = 0\n            for i in 0..xs.len() { if xs[i] > k { w += 1 } }\n            assert count_greater(xs, k) == w }\n    } }"))
add("min_of", "pub fn min_of(xs: [u64]) -> Option<u64>", "The smallest element of xs, or .None if xs is empty.",
 "    if xs.is_empty() { return .None }\n    let b = xs[0]\n    for x in xs { if x < b { b = x } }\n    .Some(b)\n}\n",
 D("assert min_of([3,1,2]) == .Some(1)", "assert min_of([]) == .None", "assert min_of([7]) == .Some(7)"),
 S(XS + "        let got = min_of(xs)\n        if n == 0 { assert got == .None } else { let w = xs[0]\n            for i in 0..xs.len() { if xs[i] < w { w = xs[i] } }\n            assert got == .Some(w) }\n    } }"))
add("last_index_of", "pub fn last_index_of(xs: [u64], q: u64) -> Option<u64>", "The index of the last occurrence of q in xs, or .None if q does not occur.",
 "    let r: Option<u64> = .None\n    for i in 0..xs.len() { if xs[i] == q { r = .Some(i) } }\n    r\n}\n",
 D("assert last_index_of([5,6,5], 5) == .Some(2)", "assert last_index_of([5,6], 7) == .None", "assert last_index_of([], 0) == .None"),
 S(XS + "        for q in 0..25 { let got = last_index_of(xs, q)\n            let found = false\n            let w: u64 = 0\n            for i in 0..xs.len() { if xs[i] == q { found = true\n                    w = i } }\n            if found { assert got == .Some(w) } else { assert got == .None } }\n    } }"))
add("parity", "pub fn parity(x: u64) -> u64", "1 if x has an odd number of set bits, otherwise 0.",
 "    let p: u64 = 0\n    let v = x\n    while v != 0 { p = p ^ (v & 1)\n        v = v >> 1 }\n    p\n}\n",
 D("assert parity(0) == 0", "assert parity(7) == 1", "assert parity(3) == 0", "assert parity(8) == 1"),
 S("""    for x in 0..5000 { let w: u64 = 0
        let v = x
        while v > 0 { w += v % 2
            v = v / 2 }
        assert parity(x) == w % 2 }"""))
add("lcm", "pub fn lcm(a: u64, b: u64) -> u64", "Least common multiple of a and b (0 if either is 0).",
 "    if a == 0 || b == 0 { return 0 }\n    let x = a\n    let y = b\n    while y != 0 { let t = x % y\n        x = y\n        y = t }\n    a / x * b\n}\n",
 D("assert lcm(4, 6) == 12", "assert lcm(0, 5) == 0", "assert lcm(7, 3) == 21", "assert lcm(8, 8) == 8"),
 S("""    for a in 0..40 { for b in 0..40 { let got = lcm(a, b)
        if a == 0 || b == 0 { assert got == 0 } else { assert got > 0 && got % a == 0 && got % b == 0
            for m in 1..got { assert !(m % a == 0 && m % b == 0) } } } }"""))
add("is_pow4", "pub fn is_pow4(x: u64) -> bool", "True if x is a power of four (1, 4, 16, 64, ...).",
 "    if x == 0 { return false }\n    let v = x\n    while v % 4 == 0 { v = v / 4 }\n    v == 1\n}\n",
 D("assert is_pow4(1)", "assert is_pow4(16)", "assert !is_pow4(8)", "assert !is_pow4(0)", "assert !is_pow4(12)"),
 S("""    let p: u64 = 1
    for x in 0..5000 { assert is_pow4(x) == (x == p)
        if x == p { p = p * 4 } }"""))
add("bgr565", "pub fn bgr565(r: u64, g: u64, b: u64) -> u64", "Pack an 8-bit-per-channel color into BGR565: blue in the top 5 bits, green in the middle 6, red in the low 5.",
 "    ((b >> 3) << 11) | ((g >> 2) << 5) | (r >> 3)\n}\n",
 D("assert bgr565(255, 255, 255) == 65535", "assert bgr565(0, 0, 0) == 0", "assert bgr565(255, 0, 0) == 31", "assert bgr565(0, 0, 255) == 63488"),
 S("""    for r in 0..16 { for g in 0..16 { for b in 0..16 { let x = r * 17
        let y = g * 17
        let z = b * 17
        assert bgr565(x, y, z) == (z / 8) * 2048 + (y / 4) * 32 + x / 8 } } }"""))
add("rgb555", "pub fn rgb555(r: u64, g: u64, b: u64) -> u64", "Pack an 8-bit-per-channel color into RGB555: the top 5 bits of each channel, red highest.",
 "    ((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3)\n}\n",
 D("assert rgb555(255, 255, 255) == 32767", "assert rgb555(0, 0, 0) == 0", "assert rgb555(255, 0, 0) == 31744", "assert rgb555(0, 255, 0) == 992"),
 S("""    for r in 0..16 { for g in 0..16 { for b in 0..16 { let x = r * 17
        let y = g * 17
        let z = b * 17
        assert rgb555(x, y, z) == (x / 8) * 1024 + (y / 8) * 32 + z / 8 } } }"""))
add("square_ok", "pub fn square_ok(s: str) -> bool", "True if the square brackets [ and ] in s are balanced. Other characters are ignored.",
 "    let d: u64 = 0\n    for i in 0..s.len() { let c = s.byte(i)\n        if c == '[' { d += 1 }\n        if c == ']' { if d == 0 { return false }\n            d -= 1 } }\n    d == 0\n}\n",
 D('assert square_ok("[a[b]]")', 'assert !square_ok("][")', 'assert !square_ok("[[")', 'assert square_ok("")'),
 S("""    for len in 0..8 { let total: u64 = 1
        for i in 0..len { total = total * 3 }
        for code in 0..total { let s = ""
            let c = code
            for i in 0..len { let d = c % 3
                s.push("[]a"[d..d+1])
                c = c / 3 }
            let d: i64 = 0
            let ok = true
            for i in 0..len { if s.byte(i) == '[' { d += 1 }
                if s.byte(i) == ']' { d -= 1 }
                if d < 0 { ok = false } }
            assert square_ok(s) == (ok && d == 0) } }"""))
add("has_duplicate", "pub fn has_duplicate(xs: [u64]) -> bool", "True if some value occurs more than once in xs.",
 "    for i in 0..xs.len() { for j in 0..i { if xs[i] == xs[j] { return true } } }\n    false\n}\n",
 D("assert has_duplicate([1,2,1])", "assert !has_duplicate([1,2,3])", "assert !has_duplicate([])"),
 S(XS + "        let w = false\n        for i in 0..xs.len() { for j in 0..xs.len() { if i != j && xs[i] == xs[j] { w = true } } }\n        assert has_duplicate(xs) == w\n    } }"))
add("count_spaces", "pub fn count_spaces(s: str) -> u64", "Number of space characters in s.",
 "    let n: u64 = 0\n    for i in 0..s.len() { if s.byte(i) == ' ' { n += 1 } }\n    n\n}\n",
 D('assert count_spaces("a b c") == 2', 'assert count_spaces("") == 0', 'assert count_spaces("  x") == 2'),
 S("""    let s = ""
    let w: u64 = 0
    for i in 0..300 { assert count_spaces(s) == w
        let p = (i * i + 3 * i) % 3
        s.push("a b"[p..p+1])
        if p == 1 { w += 1 } }"""))
