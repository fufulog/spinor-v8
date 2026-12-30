# held-out exhaustive tests + reference bodies for every old task name
def T(body, helpers=""): return helpers + 'test "strong" {\n' + body + '\n}\n'
XS = "    for n in 0..30 { for seed in 0..12 { let xs: Vec<u64> = []\n        for i in 0..n { xs.push((i * 7919 + seed * 31 + i * i * seed) % 23) }\n"
END = "\n    } }"
def over(body): return XS + body + END
S = {}
def A(n, ref, tests): S[n] = (ref, tests)
def loopref(init, step, ret="s"): return f"    let s: u64 = {init}\n    for x in xs {{ {step} }}\n    {ret}\n}}\n"
def acc(n, name, cond, val="x", init=0, op="+="):
    A(n, loopref(init, f"if {cond} {{ s {op} {val} }}"), T(over(f"        let w: u64 = {init}\n        for i in 0..xs.len() {{ let x = xs[i]\n            if {cond} {{ w {op} {val} }} }}\n        assert {name}(xs) == w")))
acc("sum_even","sum_even","x % 2 == 0")
acc("sum_squares","sum_squares","true","x * x")
A("count_byte", "    let n: u64 = 0\n    for i in 0..s.len() { if s.byte(i) == b { n += 1 } }\n    n\n}\n", T("""    let s = ""
    for i in 0..200 { let k: u64 = 0
        for q in 0..5 { let c = "ab ,z"[q..q+1]
            let w: u64 = 0
            for j in 0..s.len() { if s.byte(j) == c.byte(0) { w += 1 } }
            assert count_byte(s, c.byte(0)) == w }
        assert count_byte(s, 0u8) == 0
        let p = (i * i + 3 * i) % 5
        s.push("ab ,z"[p..p+1]) }"""))
PAL = "    let n = s.len()\n    for i in 0..n { if s.byte(i) != s.byte(n - 1 - i) { return false } }\n    true\n}\n"
def strgen(alpha, maxlen, body):
    k = len(alpha)
    return f"""    for len in 0..{maxlen} {{ let total: u64 = 1
        for i in 0..len {{ total = total * {k} }}
        for code in 0..total {{ let s = ""
            let c = code
            for i in 0..len {{ let d = c % {k}
                s.push("{alpha}"[d..d+1])
                c = c / {k} }}
{body}
        }} }}"""
A("is_palindrome", PAL, T(strgen("abc", 7, "            let w = true\n            for i in 0..len { for j in 0..len { if i + j + 1 == len && s.byte(i) != s.byte(j) { w = false } } }\n            assert is_palindrome(s) == w")))
BAL = "    let d: u64 = 0\n    for i in 0..s.len() { let c = s.byte(i)\n        if c == '(' { d += 1 }\n        if c == ')' { if d == 0 { return false }\n            d -= 1 } }\n    d == 0\n}\n"
A("balanced", BAL, T(strgen("()a", 8, "            let d: i64 = 0\n            let ok = true\n            for i in 0..len { if s.byte(i) == '(' { d += 1 }\n                if s.byte(i) == ')' { d -= 1 }\n                if d < 0 { ok = false } }\n            assert is_balanced(s) == (ok && d == 0)")))
A("popcount", "    let n: u64 = 0\n    let v = x\n    while v != 0 { n += v & 1\n        v = v >> 1 }\n    n\n}\n", T("""    for x in 0..5000 { let w: u64 = 0
        let v = x
        while v > 0 { if v % 2 == 1 { w += 1 }
            v = v / 2 }
        assert popcount(x) == w }
    let p: u64 = 1
    for i in 0..63 { assert popcount(p) == 1
        assert popcount(p - 1) == i
        p = p * 2 }
    assert popcount(p) == 1
    assert popcount(18446744073709551615) == 64"""))
A("gcd", "    let x = a\n    let y = b\n    while y != 0 { let t = x % y\n        x = y\n        y = t }\n    x\n}\n", T("""    for a in 0..80 { for b in 0..80 { let g = gcd(a, b)
        if a == 0 && b == 0 { assert g == 0 } else { assert g > 0 && a % g == 0 && b % g == 0
            for d in 1..160 { if a % d == 0 && b % d == 0 { assert d <= g } } } } }"""))
A("fib", "    let a: u64 = 0\n    let b: u64 = 1\n    for i in 0..n { let t = a + b\n        a = b\n        b = t }\n    a\n}\n", T("""    let a: u64 = 0
    let b: u64 = 1
    for n in 0..91 { assert fib(n) == a
        let t = a + b
        a = b
        b = t }"""))
A("max_of", "    if xs.is_empty() { return .None }\n    let b = xs[0]\n    for x in xs { if x > b { b = x } }\n    .Some(b)\n}\n", T(over("""        let got = max_of(xs)
        if n == 0 { assert got == .None } else { let w = xs[0]
            for i in 0..xs.len() { if xs[i] > w { w = xs[i] } }
            assert got == .Some(w) }""")))
A("min_of_h", "    if xs.is_empty() { return .None }\n    let b = xs[0]\n    for x in xs { if x < b { b = x } }\n    .Some(b)\n}\n", T(over("""        let got = min_of(xs)
        if n == 0 { assert got == .None } else { let w = xs[0]
            for i in 0..xs.len() { if xs[i] < w { w = xs[i] } }
            assert got == .Some(w) }""")))
A("index_of", "    for i in 0..xs.len() { if xs[i] == target { return .Some(i) } }\n    .None\n}\n", T(over("""        for q in 0..25 { let w: u64 = 999
            let i: u64 = 0
            while i < xs.len() { if xs[i] == q && w == 999 { w = i }
                i += 1 }
            if w == 999 { assert index_of(xs, q) == .None } else { assert index_of(xs, q) == .Some(w) } }""")))
A("binary_search", "    let lo: u64 = 0\n    let hi = xs.len()\n    while lo < hi { let m = lo + (hi - lo) / 2\n        if xs[m] == target { return .Some(m) }\n        if xs[m] < target { lo = m + 1 } else { hi = m } }\n    .None\n}\n", T("""    for n in 0..40 { let xs: Vec<u64> = []
        for i in 0..n { xs.push(i * 3 + 1) }
        for q in 0..130 { let r = binary_search(xs, q)
            if q % 3 == 1 && q / 3 < n { assert r == .Some(q / 3) } else { assert r == .None } } }"""))
A("is_pow2", "    x != 0 && x & (x - 1) == 0\n}\n", T("""    let p: u64 = 1
    for x in 1..5000 { assert is_power_of_two(x) == (x == p)
        if x == p { p = p * 2 } }
    assert !is_power_of_two(0)
    let q: u64 = 1
    for i in 0..63 { q = q * 2
        assert is_power_of_two(q)
        if q > 2 { assert !is_power_of_two(q - 1)
            assert !is_power_of_two(q + 1) } }
    assert !is_power_of_two(18446744073709551615)"""))
A("next_pow2", "    let p: u64 = 1\n    while p < x { p = p * 2 }\n    p\n}\n", T("""    let p: u64 = 1
    for x in 0..5000 { if x > p { p = p * 2 }
        assert next_power_of_two(x) == p }"""))
A("reverse_bits", "    let r: u32 = 0\n    let v = x\n    for i in 0..32 { r = (r << 1) | (v & 1)\n        v = v >> 1 }\n    r\n}\n", T("""    let p: u32 = 1
    let q: u32 = 2147483648
    for i in 0..32 { assert reverse_bits(p) == q
        assert reverse_bits(q) == p
        if i < 31 { p = p * 2
            q = q / 2 } }
    assert reverse_bits(0) == 0
    assert reverse_bits(5) == 2684354560
    assert reverse_bits(4294967295) == 4294967295
    assert reverse_bits(4294901760) == 65535"""))
A("dedup", "    let out: Vec<u64> = []\n    for i in 0..xs.len() { if i == 0 || xs[i] != xs[i - 1] { out.push(xs[i]) } }\n    out\n}\n", T("""    for n in 0..30 { for st in 1..6 { let xs: Vec<u64> = []
        let w: Vec<u64> = []
        let v: u64 = 0
        for i in 0..n { if i % st == 0 { v += 1 + i % 3 }
            xs.push(v)
            if i % st == 0 { w.push(v) } }
        let got = dedup_sorted(xs)
        assert got.len() == w.len()
        for i in 0..w.len() { assert got[i] == w[i] } } }"""))
def filt(n, fname, cond):
    A(n, f"    let out: Vec<u64> = []\n    for x in xs {{ if {cond} {{ out.push(x) }} }}\n    out\n}}\n", T(over(f"""        let w: Vec<u64> = []
        for i in 0..xs.len() {{ let x = xs[i]
            if {cond} {{ w.push(x) }} }}
        let got = {fname}(xs)
        assert got.len() == w.len()
        for i in 0..w.len() {{ assert got[i] == w[i] }}""")))
filt("evens","evens","x % 2 == 0")
A("parse_digits", "    if s.is_empty() { fail std.Malformed { at: 0 } }\n    let n: u64 = 0\n    for i in 0..s.len() { let c = s.byte(i)\n        if c < '0' || c > '9' { fail std.Malformed { at: i } }\n        n = n * 10 + (c - '0').to_u64() }\n    n\n}\n", T("""    for x in 0..3000 { assert parse_digits("$x")? == x }
    assert parse_digits("007")? == 7
    assert parse_digits("123456789012345")? == 123456789012345
    assert (try parse_digits("")).is_err()
    let bad = "a-+ /:.x"
    for i in 0..bad.len() { let c = bad[i..i+1]
        assert (try parse_digits("$c")).is_err()
        assert (try parse_digits("1${c}2")).is_err()
        assert (try parse_digits("12$c")).is_err() }"""))
A("collatz", "    let x = n\n    let c: u64 = 0\n    while x != 1 { if x % 2 == 0 { x = x / 2 } else { x = 3 * x + 1 }\n        c += 1 }\n    c\n}\n", T("""    for n in 1..3000 { let x = n
        let c: u64 = 0
        while x > 1 { c += 1
            x = if x % 2 == 0 { x / 2 } else { x * 3 + 1 } }
        assert collatz_steps(n) == c }"""))
A("count_primes", "    let c: u64 = 0\n    for i in 2..n { if is_prime(i) { c += 1 } }\n    c\n}\n", T("""    let w: u64 = 0
    for n in 0..600 { assert count_primes(n) == w
        let p = n >= 2
        for d in 2..n { if n % d == 0 { p = false } }
        if p { w += 1 } }"""))
acc("count_odd_h","count_odd","x % 2 != 0","1")
acc("product_h","product","true","x % 3 + 1" , 1, "*=")
# product: use small factors to avoid overflow
S["product_h"] = ("    let s: u64 = 1\n    for x in xs { s *= x }\n    s\n}\n", T("""    for n in 0..16 { for seed in 0..10 { let xs: Vec<u64> = []
        let w: u64 = 1
        for i in 0..n { let v = (i * 5 + seed) % 7 + (if seed > 2 { 1 } else { 0 })
            xs.push(v)
            w = w * v }
        assert product(xs) == w } }"""))
A("sub_h", "    a - b\n}\n", T("    for a in 0..80 { for b in 0..a+1 { assert sub(a, b) + b == a } }"))
A("area_h", "    2 * (w + h)\n}\n", T("    for w in 0..60 { for h in 0..60 { assert perimeter(w, h) == w + w + h + h } }"))
A("leb128", "    let out: Vec<u8> = []\n    let v = x\n    loop { let b = (v & 127).to_u8()\n        v = v >> 7\n        if v == 0 { out.push(b)\n            break }\n        out.push(b | 128) }\n    out\n}\n", T("""    for i in 0..3000 { check(i)
        check(i * i * i * 1009 + i) }
    check(18446744073709551615)""", """fn check(x: u64) {
    let got = leb128(x)
    let v: u64 = 0
    let m: u64 = 1
    for i in 0..got.len() { let b = got[i].to_u64()
        if i + 1 < got.len() { assert b >= 128 } else { assert b < 128
            if got.len() > 1 { assert b != 0 } }
        v += (b % 128) * m
        if i + 1 < got.len() { m = m * 128 } }
    assert got.len() > 0
    assert v == x
}
"""))
A("rle", "    let out = \"\"\n    let i: u64 = 0\n    while i < s.len() { let j = i\n        while j < s.len() && s.byte(j) == s.byte(i) { j += 1 }\n        out.push(s[i..i+1])\n        let n = j - i\n        out.push(\"$n\")\n        i = j }\n    out\n}\n", T("""    assert rle("") == ""
    for a in 1..14 { for b in 1..14 { for c in 1..4 { let s = ""
        for i in 0..a { s.push("x") }
        for i in 0..b { s.push("y") }
        for i in 0..c { s.push("x") }
        assert rle(s) == "x${a}y${b}x${c}" } } }"""))
A("clamp", "    if x < lo { lo } else if x > hi { hi } else { x }\n}\n", T("""    for x in 0..30 { for lo in 0..15 { for hi in lo..25 { let r = clamp_u64(x, lo, hi)
        assert r >= lo && r <= hi
        if x >= lo && x <= hi { assert r == x } else if x < lo { assert r == lo } else { assert r == hi } } } }"""))
A("abs_diff", "    if a > b { a - b } else { b - a }\n}\n", T("""    for a in 0..80 { for b in 0..80 { if a >= b { assert abs_diff(a, b) + b == a } else { assert abs_diff(a, b) + a == b } } }
    assert abs_diff(18446744073709551615, 0) == 18446744073709551615"""))
A("safe_div", "    if b == 0 { fail std.Malformed { at: 0 } }\n    a / b\n}\n", T("""    for a in 0..100 { assert (try safe_div(a, 0)).is_err()
        for b in 1..40 { let q = safe_div(a, b)?
            assert q * b <= a && a < (q + 1) * b } }"""))
A("unwrap_sum", "    (a ?? 0) + (b ?? 0)\n}\n", T("""    assert opt_sum(.None, .None) == 0
    for x in 0..40 { assert opt_sum(.Some(x), .None) == x
        assert opt_sum(.None, .Some(x)) == x
        for y in 0..40 { assert opt_sum(.Some(x), .Some(y)) == x + y } }"""))
A("shout", '    "hello, $name!"\n}\n', T("""    let s = ""
    for i in 0..60 { let g = greet(s)
        assert g.len() == s.len() + 8
        assert g.starts_with("hello, ")
        assert g.ends_with("!")
        assert g[7..7 + s.len()] == s
        s.push("abc XY"[i % 6..i % 6 + 1]) }"""))
