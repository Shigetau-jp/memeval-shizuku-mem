"""shizuku-mem: a standalone make.fun entry (main.py).

Memory-retrieval system written for the make.fun memory-systems
bounty. The program runs once per case, in a fresh process, under the
kit's file-in / file-out contract (RULES.txt): /input holds exactly
one file <id>.in holding {"events": [...], "request": {...}}; the
program writes /output/<id>.out holding one JSON array of at most
top_k evidence ids (or [] when no event supports the query). 0.9 s
wall cap per case, 1 CPU, no network.

Design:
- Pure standard library. No I/O besides the one input and one output
  file, no randomness, no clock, no network. Output order is a stable
  sort by descending score, so repeated runs on the same input write
  identical bytes.
- Input discovery: with two argv entries they are the input/output
  paths (local testing); otherwise the single *.in file under /input
  is read and /output/<id>.out is written.

Scoring logic:
- BM25 over content + canonical_name + aliases (K1=1.5, B=0.75).
- Eligibility hygiene: only the querying user's events; dead memories
  (superseded/archived, superseded_by, resolved_at) excluded; scope
  filter (no scope, user:universal, or intersecting request scope).
- Fuzzy expansion of out-of-vocabulary query terms (OSA distance <= 1
  or prefix relation, half weight).
- Abstention: best score below 2.25 -> [].
- Relative cutoff: drop items below 0.15 * top score.
- Recency weighting retained but default 0.0 (measured harmful on the
  public suite).
"""
import json
import math
import os
import re
import sys

STOP_WORDS = set(
    "a an the is are was were be been to of for from in on at and or as by with "
    "my me i we our you your it this that these those how what why when where "
    "should would can could do does did about any all so use using us its into "
    "has have had tell give please".split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+|[㐀-鿿]")
K1 = 1.5
B = 0.75

ABSTAIN_THRESHOLD = 2.25
RECENCY_ALPHA = 0.0
REL_CUTOFF = 0.15
SCOPE_FILTER = True
DEAD_FILTER = True
FUZZY = True


def tokens(s):
    s = (s or "").replace("İ", "i̇")
    return [x for x in _TOKEN_RE.findall(s.lower()) if x not in STOP_WORDS]


def doc_text(event):
    attrs = event.get("attributes") or {}
    cn = attrs.get("canonical_name")
    cn = cn.replace("_", " ") if isinstance(cn, str) else ""
    parts = [event.get("content", ""), cn]
    aliases = attrs.get("aliases")
    if isinstance(aliases, list):
        parts += [a for a in aliases if isinstance(a, str)]
    return " ".join(parts)


def _truthy(v):
    if v is None or v is False:
        return False
    if isinstance(v, str):
        return v != ""
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return True


def _is_dead(event):
    attrs = event.get("attributes") or {}
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return True
    return _truthy(attrs.get("superseded_by")) or _truthy(attrs.get("resolved_at"))


def _scope_ok(event, req_scope):
    attrs = event.get("attributes") or {}
    scopes = attrs.get("scope")
    if not isinstance(scopes, list) or not scopes:
        return True
    if "user:universal" in scopes:
        return True
    return bool(set(scopes) & set(req_scope or []))


def _osa_distance(a, b, limit=1):
    """Optimal string alignment distance, early-exit above limit."""
    la, lb = len(a), len(b)
    if abs(la - lb) > limit:
        return limit + 1
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        best = cur[0]
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (prev2 is not None and j > 1 and a[i - 1] == b[j - 2]
                    and a[i - 2] == b[j - 1]):
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
            best = min(best, v)
        if best > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[lb]


def _query_terms(query, df):
    """Unique query terms with weights; fuzzy expansion for OOV terms."""
    terms = {}
    for t in tokens(query):
        terms[t] = 1.0
    if FUZZY:
        for t in list(terms):
            if t in df or len(t) < 4:
                continue
            cands = []
            for v, d in df.items():
                if len(v) < 4:
                    continue
                if (_osa_distance(t, v, 1) <= 1
                        or v.startswith(t) or t.startswith(v)):
                    cands.append((d, v))
            cands.sort(reverse=True)
            for _, v in cands[:3]:
                terms.setdefault(v, 0.5)
    return terms


def retrieve(events, req):
    """Ranked evidence ids for one case."""
    query = req.get("query") or ""
    if not query.strip():
        return []
    eligible = []
    for e in events:
        if e.get("owner") != req.get("user"):
            continue
        if DEAD_FILTER and _is_dead(e):
            continue
        if SCOPE_FILTER and not _scope_ok(e, req.get("scope")):
            continue
        eligible.append(e)
    if not eligible:
        return []
    docs = [tokens(doc_text(e)) for e in eligible]
    counts = []
    df = {}
    total_len = 0
    for d in docs:
        total_len += len(d)
        c = {}
        for w in d:
            c[w] = c.get(w, 0) + 1
        counts.append(c)
        for w in c:
            df[w] = df.get(w, 0) + 1
    avg = total_len / len(docs) if docs else 1
    if avg == 0:
        avg = 1
    n = float(len(docs))
    terms = _query_terms(query, df)
    seqs = [e.get("sequence", i) for i, e in enumerate(eligible)]
    max_seq = max(seqs) if seqs else 0
    scored = []
    for i, doc in enumerate(docs):
        s = 0.0
        for t, w in terms.items():
            tf = float(counts[i].get(t, 0))
            if tf > 0:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += w * idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(doc) / avg))
        if s > 0:
            if RECENCY_ALPHA and max_seq > 0:
                s *= 1 + RECENCY_ALPHA * (seqs[i] / max_seq)
            scored.append((i, s))
    if not scored:
        return []
    scored.sort(key=lambda x: -x[1])
    top = scored[0][1]
    if top < ABSTAIN_THRESHOLD:
        return []
    floor = REL_CUTOFF * top if REL_CUTOFF else 0.0
    budget = req.get("budget") or {}
    k = int(budget.get("top_k", 10))
    cap = int(budget.get("max_context_chars", 100000))
    used = 0
    out = []
    for i, s in scored:
        if s < floor:
            break
        if len(out) >= k:
            break
        e = eligible[i]
        n_chars = len(e.get("content") or "")
        if used + n_chars <= cap:
            out.append(e["id"])
            used += n_chars
    return out


def find_input():
    """Return (case_id, input_path, output_path)."""
    if len(sys.argv) >= 3:
        in_path = sys.argv[1]
        out_path = sys.argv[2]
        case_id = os.path.basename(in_path)
        if case_id.endswith(".in"):
            case_id = case_id[:-3]
        return case_id, in_path, out_path
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file under %s" % in_dir)
    name = names[0]
    return name[:-3], os.path.join(in_dir, name), os.path.join(out_dir, name[:-3] + ".out")


def main():
    _case_id, in_path, out_path = find_input()
    with open(in_path, "r", encoding="utf-8") as f:
        case = json.load(f)
    ids = retrieve(case.get("events") or [], case.get("request") or {})
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(ids, ensure_ascii=False))
        f.write("\n")


if __name__ == "__main__":
    main()
