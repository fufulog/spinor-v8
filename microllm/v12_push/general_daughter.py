"""Generalized token-level Edit-or-Copy Daughter (V12.5).

Extends frozen V12's narrow single-byte grammar along three axes while preserving
strict fail-closed behavior on ordinary Blood code:
  1. Real Blood lexer supporting multi-byte operators (<<, >>, <=, >=, ==, !=, &&, ||)
     and scope-aware parameter alpha-renaming between sibling and target signatures.
  2. Compositional unigram+bigram lexical model (fit strictly on V12 train.json) with
     an OOV-modifier abstention guard (fixes unigram 'exclusive OR' false positives
     without hardcoding any unseen word).
  3. Token-aligned spec-diff transfer for multi-occurrence / multi-slot expressions
     (e.g. Rule 150 -> Rule 30 where '^' occurs twice in the example body).
"""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import re
from pathlib import Path

TWO_CHAR_OPS = {"<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "->"}
ONE_CHAR_OPS = set("+-*/%^&|<>=")
ALL_OPS = (TWO_CHAR_OPS - {"->"}) | (ONE_CHAR_OPS - {"="})

TOK_RE = re.compile(
    r'"(?:\\.|[^"\\])*"'          # string literal
    r"|'(?:\\.|[^'\\])*'"         # char literal
    r"|//[^\n]*"                  # line comment
    r"|\b\d+(?:\.\d+)?(?:f32|f64|u64|i64|u32|i32|u8|usize)?\b"  # number
    r"|[A-Za-z_][A-Za-z0-9_]*"    # identifier
    r"|<<|>>|<=|>=|==|!=|&&|\|\||->"  # 2-char op
    r"|[+\-*/%^&|<>=(){}\[\],;:.]"    # 1-char op / punct
    r"|\s+"                       # whitespace
)
WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
FN_HDR_RE = re.compile(
    r"(?m)^pub fn ([A-Za-z_][A-Za-z0-9_]*)\(([^)\n]*)\)\s*->\s*([A-Za-z0-9_<>\[\] ]+?)\s*\{\n"
)


class Decline(ValueError):
    """Raised whenever a prompt lies outside verified structural transfer."""


@dataclass(frozen=True)
class Tok:
    kind: str   # "ws", "id", "op", "num", "str", "punct", "comment"
    text: str
    start: int
    end: int


def lex_blood(code):
    toks = []
    pos = 0
    for m in TOK_RE.finditer(code):
        if m.start() != pos:
            toks.append(Tok("other", code[pos:m.start()], pos, m.start()))
        s = m.group(0)
        if s[0].isspace():
            k = "ws"
        elif s.startswith("//"):
            k = "comment"
        elif s[0] in ('"', "'"):
            k = "str"
        elif s[0].isdigit():
            k = "num"
        elif s[0].isalpha() or s[0] == "_":
            k = "id"
        elif s in ALL_OPS:
            k = "op"
        else:
            k = "punct"
        toks.append(Tok(k, s, m.start(), m.end()))
        pos = m.end()
    if pos < len(code):
        toks.append(Tok("other", code[pos:], pos, len(code)))
    return toks


def parse_params(param_str):
    params = []
    s = param_str.strip()
    if not s:
        return params
    for part in s.split(","):
        p = part.strip()
        if ":" not in p:
            raise Decline("untyped parameter")
        lhs, typ = p.split(":", 1)
        # Handle optional mut/move prefix
        name = lhs.strip().split()[-1]
        params.append((name, typ.strip()))
    return params


@dataclass(frozen=True)
class FnItem:
    name: str
    params: tuple       # ((name, type), ...)
    ret: str
    docs: tuple         # preceding /// lines (stripped of '/// ')
    body: str           # None for the final incomplete function
    header_start: int


def parse_prompt_fns(prompt):
    if not prompt.startswith("namespace sandbox\n\n") or not prompt.endswith("{\n"):
        raise Decline("not a sandbox function-completion prompt")
    lines = prompt.splitlines(keepends=True)
    # Track byte offset of each line
    line_starts = []
    off = 0
    for l in lines:
        line_starts.append(off)
        off += len(l)

    matches = list(FN_HDR_RE.finditer(prompt))
    if len(matches) < 2:
        raise Decline("need at least one completed sibling function")
    if matches[-1].end() != len(prompt):
        raise Decline("prompt must end right after target function header")

    # File-level heading: leading /// lines right after 'namespace sandbox\n\n'
    file_heading = []
    for l in lines[2:]:
        if l.startswith("/// "):
            file_heading.append(l[4:].strip())
        else:
            break

    items = []
    for idx, m in enumerate(matches):
        # Collect immediately preceding /// lines
        hstart = m.start()
        # Find line index of hstart
        li = 0
        for k, ls in enumerate(line_starts):
            if ls == hstart:
                li = k
                break
        doc_lines = []
        j = li - 1
        while j >= 0 and lines[j].startswith("/// "):
            doc_lines.append(lines[j][4:].strip())
            j -= 1
        doc_lines.reverse()

        params = tuple(parse_params(m.group(2)))
        ret = m.group(3).strip()
        if idx < len(matches) - 1:
            # Extract body until matching closing brace at col 0: "\n}\n"
            rest = prompt[m.end():matches[idx + 1].start()]
            if "\n}\n" not in rest:
                raise Decline("malformed completed function body")
            body = rest.split("\n}\n", 1)[0] + "\n}"
        else:
            body = None
        items.append(FnItem(m.group(1), params, ret, tuple(doc_lines), body, hstart))
    return tuple(file_heading), items


def alpha_rename_body(body, src_params, dst_params):
    """Rename parameter identifiers from sibling to target, respecting field access & local let shadows."""
    if [t for _, t in src_params] != [t for _, t in dst_params]:
        raise Decline("parameter type mismatch")
    mapping = {s: d for (s, _), (d, _) in zip(src_params, dst_params) if s != d}
    if not mapping:
        return body
    toks = lex_blood(body)
    shadowed = set()
    out = []
    prev_nonws = None
    for i, tok in enumerate(toks):
        text = tok.text
        if tok.kind == "id":
            if prev_nonws == "let":
                shadowed.add(text)
            elif prev_nonws != "." and text in mapping and text not in shadowed:
                # Also skip if immediately followed by '(' (function call name, unless param is fn)
                nxt = next((t.text for t in toks[i + 1:] if t.kind != "ws"), None)
                if nxt != "(":
                    text = mapping[text]
        out.append(text)
        if tok.kind != "ws":
            prev_nonws = tok.text
    return "".join(out)


def terms(line):
    return WORD_RE.findall(line.lower())


def extract_two_ops(heading_line):
    """Extract an unordered pair of distinct Blood operators (1-char or 2-char) from a heading line."""
    # Tokenize whitespace-separated words, strip trailing punctuation like '.' or ','
    ops = []
    for raw in heading_line.replace(",", " ").split():
        w = raw.rstrip(".;:")
        if w in ALL_OPS:
            ops.append(w)
    if len(ops) == 2 and len(set(ops)) == 2:
        return tuple(ops)
    return None


def find_op_slots(body, ops):
    toks = lex_blood(body)
    slots = [t for t in toks if t.kind == "op" and t.text in ops]
    return toks, slots


def fit_v2(examples, l1=0.5, l2=0.25):
    """Fit compositional unigram+bigram logistic model strictly on V12 train examples."""
    cols = defaultdict(list)
    y = []
    train_vocab = set()
    for prompt, body in examples:
        file_hdr, items = parse_prompt_fns(prompt)
        sib, tgt = items[-2], items[-1]
        if len(sib.docs) < 2 or len(tgt.docs) < 1:
            raise ValueError("bad train example")
        ops = extract_two_ops(sib.docs[0])
        draft = alpha_rename_body(sib.body, sib.params, tgt.params)
        _, slots = find_op_slots(draft, ops)
        assert len(slots) == 1
        sl = slots[0]
        old = sl.text
        other = next(o for o in ops if o != old)
        heading_w = set(terms(sib.docs[0]))
        demo_w = terms(sib.docs[-1])
        query_w = terms(tgt.docs[-1])
        train_vocab.update(query_w)

        def shared(ws):
            return next((s for s in reversed(ws) if s in heading_w), None)

        d, q = shared(demo_w), shared(query_w)
        rel = (1 if d == q else -1) if d and q else 0

        gold = body.rstrip("\n")
        kind = int(gold != draft)
        assert gold == (draft[:sl.start] + other + draft[sl.end:] if kind else draft)

        feats = {}
        if rel:
            feats["relation"] = float(rel)
        # Unigrams + adjacent bigrams
        cues = list(dict.fromkeys(query_w))
        bigrams = [f"{query_w[i]}_{query_w[i+1]}" for i in range(len(query_w) - 1)]
        for tok in cues + list(dict.fromkeys(bigrams)):
            feats[other + "|" + tok] = 1.0
            feats[old + "|" + tok] = -1.0
        for k, v in feats.items():
            cols[k].append((len(y), v))
        y.append(kind)

    def sigm(z):
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))

    logits = [0.0] * len(y)
    weights = {k: 0.0 for k in cols}
    for _ in range(256):
        largest = 0.0
        for k, xy in cols.items():
            prev = weights[k]
            target = sum(x * y[i] for i, x in xy)
            grad0 = sum(x * sigm(logits[i] - x * prev) for i, x in xy) - target
            if abs(grad0) <= l1:
                new = 0.0
            else:
                direction = 1.0 if grad0 < 0 else -1.0
                new = 0.0
                for _ in range(30):
                    g = l2 * new - target + direction * l1
                    h = l2
                    for i, x in xy:
                        p = sigm(logits[i] + x * (new - prev))
                        g += x * p
                        h += x * x * p * (1.0 - p)
                    if abs(g) < 1e-9:
                        break
                    new -= g / h
            diff = new - prev
            if diff:
                weights[k] = new
                for i, x in xy:
                    logits[i] += x * diff
                largest = max(largest, abs(diff))
        if largest < 1e-7:
            break
    else:
        raise RuntimeError("did not converge")
    nonzero = {k: round(v, 7) for k, v in sorted(weights.items()) if abs(v) > 1e-6}
    return dict(weights=nonzero, vocab=sorted(train_vocab))


def _strip_doc_expr(doc_line):
    """Extract Blood expression tokens from a spec doc like 'Returns x & (y | z).' or '/// a * a - b * b'."""
    s = doc_line.strip()
    if s.endswith("."):
        s = s[:-1].strip()
    for prefix in ("Returns ", "Return ", "Computes ", "Compute ", "Formula: ", "Expression: "):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
            break
    toks = [t for t in lex_blood(s) if t.kind != "ws"]
    return toks


def _try_spec_diff(sib, tgt, draft, in_scope_fns=()):
    """Channel 2: exact token-aligned expression diff between sibling doc and target doc."""
    if not sib.docs or not tgt.docs:
        return None
    sib_doc_toks = _strip_doc_expr(sib.docs[-1])
    tgt_doc_toks = _strip_doc_expr(tgt.docs[-1])
    if len(sib_doc_toks) < 3 or len(sib_doc_toks) != len(tgt_doc_toks):
        return None
    # Alpha-rename sibling doc tokens to target parameter space
    sib_doc_str = alpha_rename_body(sib.docs[-1], sib.params, tgt.params)
    sib_doc_toks = _strip_doc_expr(sib_doc_str)
    if len(sib_doc_toks) != len(tgt_doc_toks):
        return None
    # Verify draft body (non-ws tokens) matches sib_doc_toks (either full body or final expression line)
    draft_toks = lex_blood(draft)
    # Strip trailing closing brace and leading/trailing ws
    code_toks = [t for t in draft_toks if t.kind != "ws"]
    if not code_toks or code_toks[-1].text != "}":
        return None
    body_core = code_toks[:-1]
    if len(body_core) != len(sib_doc_toks):
        return None
    if any(a.text != b.text for a, b in zip(body_core, sib_doc_toks)):
        return None
    # Scope & basic type safety checks (caught by blind Eve play!):
    # Every target identifier must be in-scope (target param, local/preceding fn, or bool literal).
    allowed_ids = {p for p, _ in tgt.params} | set(in_scope_fns) | {"true", "false"}
    param_types = {t for _, t in tgt.params}
    arith_ops = {"+", "-", "*", "/", "%"}
    # Require every differing token to be a valid operator or literal/ident of matching kind
    diffs = []
    for bt, st, tt in zip(body_core, sib_doc_toks, tgt_doc_toks):
        if st.text != tt.text:
            if bt.kind != tt.kind or bt.kind not in ("op", "num", "id"):
                return None
            if tt.kind == "id" and tt.text not in allowed_ids:
                return None
            if tt.kind == "op" and tt.text in arith_ops and param_types == {"bool"}:
                return None
            diffs.append((bt, tt.text))
    # Apply all verified token edits in reverse span order
    out = draft
    for bt, repl in reversed(diffs):
        out = out[:bt.start] + repl + out[bt.end:]
    return dict(channel="spec_diff", body=out, n_edits=len(diffs), margin=10.0, abstained=False)


def predict_general(prompt, state, oov_guard=True):
    """Attempt verified structural transfer; raise Decline on unsupported prompts."""
    file_hdr, items = parse_prompt_fns(prompt)
    tgt = items[-1]
    # Find matching-type sibling functions (preferring the closest preceding one with best doc match)
    candidates = [
        fn for fn in items[:-1]
        if [t for _, t in fn.params] == [t for _, t in tgt.params] and fn.ret == tgt.ret
    ]
    if not candidates:
        raise Decline("no sibling function with matching typed signature")
    sib = candidates[-1]
    draft = alpha_rename_body(sib.body, sib.params, tgt.params)

    # First try Channel 2 (exact token-aligned spec-diff — handles multi-occurrence & multi-slot!)
    sd = _try_spec_diff(sib, tgt, draft, in_scope_fns=[fn.name for fn in items[:-1]])
    if sd is not None:
        return sd

    # Next try Channel 1 (multi-byte operator choice + local binding / compositional lexical gate)
    # Heading may be either sib.docs[0] (when sib has 2+ doc lines) or file_hdr[0]
    heading_line = sib.docs[0] if len(sib.docs) >= 2 else (file_hdr[0] if file_hdr else None)
    if not heading_line or not sib.docs or not tgt.docs:
        raise Decline("no structured heading or instructions")
    ops = extract_two_ops(heading_line)
    if ops is None:
        raise Decline("heading does not expose exactly two legal operators")
    _, slots = find_op_slots(draft, ops)
    if len(slots) != 1:
        raise Decline(f"expected 1 candidate operator slot, found {len(slots)}")

    sl = slots[0]
    old = sl.text
    other = next(o for o in ops if o != old)

    heading_w = set(terms(heading_line))
    demo_w = terms(sib.docs[-1])
    query_w = terms(tgt.docs[-1])

    def shared(ws):
        return next((s for s in reversed(ws) if s in heading_w), None)

    d, q = shared(demo_w), shared(query_w)
    rel = (1 if d == q else -1) if d and q else 0

    weights = state["weights"]
    vocab = set(state["vocab"])
    z_rel = rel * weights.get("relation", 0.0)

    # Compositional unigram + bigram score with general OOV-modifier guard
    z_lex = 0.0
    oov_modified = False
    seen_u = set()
    for idx, w in enumerate(query_w):
        if w in seen_u:
            continue
        seen_u.add(w)
        wu = weights.get(other + "|" + w, 0.0) - weights.get(old + "|" + w, 0.0)
        if wu != 0.0:
            # Check if immediately preceded by an OOV content word (modifier never seen in train!)
            if oov_guard and idx > 0 and query_w[idx - 1] not in vocab:
                # An unseen qualifier modifies a known cue word (e.g. 'exclusive' before 'or') -> abstain!
                oov_modified = True
                continue
            z_lex += wu
    seen_b = set()
    for idx in range(len(query_w) - 1):
        bg = f"{query_w[idx]}_{query_w[idx+1]}"
        if bg in seen_b:
            continue
        seen_b.add(bg)
        z_lex += weights.get(other + "|" + bg, 0.0) - weights.get(old + "|" + bg, 0.0)

    z = z_rel + z_lex
    edit = z > 0.0
    body = draft[:sl.start] + other + draft[sl.end:] if edit else draft
    return dict(
        channel="binding_or_lex",
        body=body,
        draft=draft,
        edited=draft[:sl.start] + other + draft[sl.end:],
        slot_start=sl.start,
        old=old,
        other=other,
        margin=z,
        abstained=abs(z) < math.log(4.0),
        oov_modified=oov_modified,
    )
