"""shizuku-mem v5 (hardened, slim): memory retrieval for the make.fun
memeval bounty. Reads one case file, writes the ranked evidence ids."""
import json
import math
import os
import re
import sys
import unicodedata

STOP_WORDS = frozenset(
    "a an the is are was were be been to of for from in on at and or as by with "
    "my me i we our you your it this that these those how what why when where "
    "should would can could do does did about any all so use using us its into "
    "has have had tell give please".split()
)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[㐀-鿿ぁ-んァ-ヶ]+")

BM25_K1 = 1.5
BM25_B = 0.75
ABSTAIN_C = 0.9
RECENCY_WEIGHT = 0.0
APPLY_SCOPE_FILTER = True
APPLY_DEAD_FILTER = True
APPLY_FUZZY = True
FUZZY_MIN_LENGTH = 5
FUZZY_EXPANSION_LIMIT = 32

DEAD_STATUSES = ("superseded", "archived", "deprecated", "retracted",
                 "obsolete", "invalidated", "revoked")
UNSETTLED_STATUSES = ("exploratory", "inferred", "speculative", "tentative",
                      "hypothetical", "unverified", "proposed")
DISQUALIFYING_STATUSES = DEAD_STATUSES + UNSETTLED_STATUSES

ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)

def tokenize(text):
    if not isinstance(text, str):
        return []
    cleaned = unicodedata.normalize("NFKC", text).translate(ZERO_WIDTH)
    cleaned = cleaned.replace("İ", "i̇").lower()
    cleaned = (cleaned.replace("c++", "cpp").replace("c#", "csharp")
               .replace("f#", "fsharp"))
    cleaned = re.sub(r"(?<![a-z0-9])\.net(?![a-z0-9])", "dotnet", cleaned)
    out = []
    for run in TOKEN_PATTERN.findall(cleaned):
        if run[0].isascii():
            if run not in STOP_WORDS:
                out.append(run)
        elif len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return out

def snake_key(key):
    if not isinstance(key, str):
        return key
    return re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower()

def normalize_keys(mapping):
    out = {}
    for key, value in mapping.items():
        out.setdefault(snake_key(key), value)
    return out

def attributes_of(event):
    attrs = event.get("attributes")
    return normalize_keys(attrs) if isinstance(attrs, dict) else {}

def document_text(event):
    attrs = attributes_of(event)
    raw_name = attrs.get("canonical_name")
    name = raw_name.replace("_", " ") if isinstance(raw_name, str) else ""
    content = event.get("content")
    pieces = [content if isinstance(content, str) else "", name]
    alias_list = attrs.get("aliases")
    if isinstance(alias_list, list):
        pieces.extend(a for a in alias_list if isinstance(a, str))
    return " ".join(pieces)

NULLISH_STRINGS = ("", "null", "none", "n/a", "na", "nil", "undefined")

def value_present(value):
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in NULLISH_STRINGS
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True

def normalize_label(value):
    return value.strip().lower().replace("-", "_")

def memory_retired(event):
    attrs = attributes_of(event)
    status = attrs.get("epistemic_status")
    candidates = status if isinstance(status, list) else [status]
    for entry in candidates:
        if isinstance(entry, str) and normalize_label(entry) in DISQUALIFYING_STATUSES:
            return True
    return value_present(attrs.get("superseded_by")) or value_present(attrs.get("resolved_at"))

def scope_list(value):
    if isinstance(value, str):
        value = [value]
    if isinstance(value, list):
        return [s.strip().lower() for s in value
                if isinstance(s, str) and s.strip()]
    return []

def is_universal(event):
    attrs = attributes_of(event)
    return scope_list(attrs.get("scope")) == ["user:universal"]

def scope_permits(event, request_scope):
    attrs = attributes_of(event)
    scopes = scope_list(attrs.get("scope"))
    if len(scopes) == 0:
        return True
    if "user:universal" in scopes:
        return True
    wanted = scope_list(request_scope)
    if len(wanted) == 0:
        return True
    return any(s in wanted for s in scopes)

def edit_distance_osa(a, b, limit=1):
    len_a, len_b = len(a), len(b)
    if abs(len_a - len_b) > limit:
        return limit + 1
    row_before_prev = None
    prev_row = list(range(len_b + 1))
    for i in range(1, len_a + 1):
        row = [i] + [0] * len_b
        row_min = row[0]
        for j in range(1, len_b + 1):
            sub_cost = 0 if a[i - 1] == b[j - 1] else 1
            cell = min(prev_row[j] + 1, row[j - 1] + 1, prev_row[j - 1] + sub_cost)
            if (row_before_prev is not None and j > 1
                    and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]):
                cell = min(cell, row_before_prev[j - 2] + 1)
            row[j] = cell
            row_min = min(row_min, cell)
        if row_min > limit:
            return limit + 1
        row_before_prev, prev_row = prev_row, row
    return prev_row[len_b]

def build_query_terms(query, doc_freq):
    weights = {}
    for word in tokenize(query):
        weights[word] = 1.0
    if APPLY_FUZZY:
        expanded = 0
        for word in list(weights):
            if word in doc_freq or len(word) < FUZZY_MIN_LENGTH:
                continue
            if expanded >= FUZZY_EXPANSION_LIMIT:
                break
            expanded += 1
            matches = []
            for vocab, freq in doc_freq.items():
                if len(vocab) < FUZZY_MIN_LENGTH:
                    continue
                near = edit_distance_osa(word, vocab, 1) <= 1
                if near or vocab.startswith(word) or word.startswith(vocab):
                    matches.append((freq, vocab))
            matches.sort(reverse=True)
            for _freq, vocab in matches[:3]:
                weights.setdefault(vocab, 0.5)
    return weights

def term_frequencies(doc):
    freq = {}
    for word in doc:
        freq[word] = freq.get(word, 0) + 1
    return freq

def budget_int(budget, key, default):
    try:
        value = int(budget.get(key))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default

def search_evidence(events, request):
    if not isinstance(request, dict):
        request = {}
    if not isinstance(events, list):
        return []
    query = request.get("query")
    if not isinstance(query, str) or not query.strip():
        return []

    any_owned = any(
        isinstance(event, dict)
        and value_present(normalize_keys(event).get("owner"))
        for event in events)
    pool = []
    for event in events:
        if not isinstance(event, dict):
            continue
        event = normalize_keys(event)
        if any_owned and event.get("owner") != request.get("user"):
            continue
        if APPLY_DEAD_FILTER and memory_retired(event):
            continue
        if APPLY_SCOPE_FILTER and not scope_permits(event, request.get("scope")):
            continue
        pool.append(event)
    if not pool:
        return []

    docs = [tokenize(document_text(event)) for event in pool]
    per_doc_freq = [term_frequencies(doc) for doc in docs]
    doc_freq = {}
    total_tokens = 0
    for freq in per_doc_freq:
        total_tokens += sum(freq.values())
        for word in freq:
            doc_freq[word] = doc_freq.get(word, 0) + 1
    avg_len = total_tokens / len(docs) if docs else 1
    if avg_len == 0:
        avg_len = 1
    doc_count = float(len(docs))
    weights = build_query_terms(query, doc_freq)
    sequences = []
    for idx, event in enumerate(pool):
        seq = event.get("sequence")
        sequences.append(seq if isinstance(seq, (int, float)) and not isinstance(seq, bool) else idx)
    max_sequence = max(sequences) if sequences else 0

    postings = {}
    for idx, freq in enumerate(per_doc_freq):
        for word, count in freq.items():
            postings.setdefault(word, []).append((idx, count))
    doc_lens = [len(doc) for doc in docs]
    scores = [0.0] * len(docs)
    for word, weight in weights.items():
        hits = postings.get(word)
        if not hits:
            continue
        df = doc_freq[word]
        idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
        for idx, count in hits:
            term_count = float(count)
            denom = term_count + BM25_K1 * (1 - BM25_B + BM25_B * doc_lens[idx] / avg_len)
            scores[idx] += weight * idf * term_count * (BM25_K1 + 1) / denom
    ranked = []
    for idx, score in enumerate(scores):
        if score > 0:
            if RECENCY_WEIGHT and max_sequence > 0:
                score *= 1 + RECENCY_WEIGHT * (sequences[idx] / max_sequence)
            ranked.append((idx, score))
    if not ranked:
        return []

    ranked.sort(key=lambda pair: -pair[1])
    best = ranked[0][1]
    abstain_bar = ABSTAIN_C * math.log(1 + (doc_count - 0.5) / 1.5)
    if best < abstain_bar:
        return []
    budget = request.get("budget")
    if not isinstance(budget, dict):
        budget = {}
    top_k = budget_int(budget, "top_k", 10)
    answer = []
    for idx, _score in ranked:
        if len(answer) >= top_k:
            break
        event_id = pool[idx].get("id")
        if isinstance(event_id, str) and event_id:
            answer.append(event_id)
    universal_ids = {event.get("id") for event in pool if is_universal(event)}
    kept = [event_id for event_id in answer if event_id not in universal_ids]
    seen = set()
    unique = []
    for event_id in kept:
        if event_id not in seen:
            seen.add(event_id)
            unique.append(event_id)
    return unique

def locate_case_files():
    if len(sys.argv) >= 3:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        case_id = os.path.basename(input_path)
        if case_id.endswith(".in"):
            case_id = case_id[:-3]
        return case_id, input_path, output_path
    input_dir = os.environ.get("INPUT_DIR", "/input")
    output_dir = os.environ.get("OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".in"))
    if not names:
        raise SystemExit("no .in file under %s" % input_dir)
    first = names[0]
    return first[:-3], os.path.join(input_dir, first), os.path.join(output_dir, first[:-3] + ".out")

def entrypoint():
    _case_id, input_path, output_path = locate_case_files()
    try:
        with open(input_path, "r", encoding="utf-8-sig") as handle:
            case = json.load(handle)
        if not isinstance(case, dict):
            case = {}
        found = search_evidence(case.get("events") or [], case.get("request") or {})
    except Exception:
        found = []
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(found, ensure_ascii=False))
        handle.write("\n")

if __name__ == "__main__":
    entrypoint()
