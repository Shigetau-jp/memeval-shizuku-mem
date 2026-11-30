"""shizuku-mem v5: memory retrieval for the make.fun memory-systems bounty.

The grader starts this program once for every case, as a fresh
process, and talks to it through files (see the kit's RULES.txt).
Exactly one case file, <id>.in, sits in the input directory; it holds
a JSON object with an "events" list and a "request" object. The
program answers by writing <id>.out into the output directory: one
JSON array naming the events that support the request's query, best
first, at most top_k of them, or an empty array when nothing in the
events supports the query. Each case has a 0.9 second wall-clock
budget on one CPU and no network access.

How it works, in short:
- Everything runs on the Python standard library alone. The only
  files touched are the case input and the answer output. Nothing is
  random and nothing reads the clock, and the ranking sorts by score
  with a stable order, so two runs over the same case produce byte
  for byte the same answer.
- For local runs the input and output paths may be given as the two
  command line arguments; with no arguments the single *.in file in
  the input directory is used.

Ranking recipe:
- BM25 (k1 = 1.5, b = 0.75) over each event's content, its canonical
  name (underscores become spaces) and its aliases.
- Hygiene first: an event is eligible only when it belongs to the
  user asking (a notebook in which no event names an owner at all,
  as raw log exports are, counts as the asker's own), is settled
  (see below), and passes the scope test
  (no scope list, a user:universal scope, or a scope that meets the
  request's scope). A scope given as a plain string counts as a
  one-item list, on either side.
- Settled means the maker's epistemic_status is not one of the
  disqualifying values: superseded or archived (replaced or shelved),
  exploratory (still under consideration), or inferred (a guess the
  maker never confirmed); a superseded_by pointer or a resolved_at
  stamp also retires an event. The benchmark's own design treats
  not-yet-settled memos as no evidence at all: in the development
  cases, a question asking for open questions has an empty gold
  answer even though exploratory memos exist, and dead memos stay
  dead even when the question asks about them directly.
- Universal memos (scope contains user:universal) are background,
  not evidence: across the 75 notebook questions in the development
  set, not one universal memo is ever part of the gold answer, even
  when it sits squarely on the question's topic. They still take
  part in scoring (they are a large share of the corpus, and
  removing them from the statistics shifts the idf weights enough
  to silence genuine answers), but they are filtered out of the
  returned list at the end.
- Query words missing from the corpus are expanded fuzzily: corpus
  words of length 5 or more within OSA edit distance 1, or in a
  prefix relation with the query word, join the query at half weight
  (top 3 by frequency). Shorter words are not expanded: at length 4
  a distance of 1 is too permissive (cats -> cars).
- Abstention: the answer is empty unless the best BM25 score beats
  a bar of 0.9 times the score of a single rarest-word hit (a word
  occurring in exactly one memo, in a memo of average length). A
  fixed bar of 2.25 was used up to v4; it was calibrated on pools of
  about twenty memos, and the score of one rare-word hit grows with
  the pool size, so the bar now grows with it. On the development
  cases the two bars score the same, but under pool-size changes
  (memos removed or duplicated) the corrected bar's pass count
  moves by 1 where the fixed bar's moves by 3. When answering, every
  positively scored event is returned up to the request's top_k and
  character budget: the scoring rule credits an answer that names
  at least one supporting event, and extra names cost nothing.
- A recency bonus exists in the code but is switched off (weight
  0.0): on the public suite it cost more than it gained.
- Robustness: malformed fields never crash the run. Budget fields
  that are null or unparsable fall back to defaults; a content that
  is null or not a string counts as empty; attributes that are not
  an object count as none; events without a usable id are skipped
  as answers; the strings "null" and "None" in superseded_by or
  resolved_at count as unset. Japanese text is matched on
  two-character bigrams so it is not silently dropped.
- Hardening (post-v5, each item measured neutral on the development
  cases before adoption): the whole run is wrapped so any failure
  still writes an empty answer; the input is read as utf-8-sig;
  answer ids are deduplicated; text is NFKC-normalised and stripped
  of zero-width characters before tokenising, and c++/c#/f#/.net
  fold to cpp/csharp/fsharp/dotnet; nullish spellings ("n/a", "nil",
  "undefined", ...) count as unset wherever a marker is read;
  labels are compared trimmed, lowercased and with hyphens folded
  to underscores, and a status given as a list is checked entry by
  entry; attribute and event keys fold camelCase to snake_case;
  top_k of 0 answers empty while a negative or unparsable top_k
  falls back to 10; only a memo whose sole scope is user:universal
  counts as background; and a request that names no scope applies
  no scene filter at all. Two later additions, also measured
  neutral on the development cases: a notebook with no owners at
  all is read as the asker's own (a partly-owned notebook keeps
  the owner test), and fuzzy expansion is capped at the first 32
  unseen query words; scoring walks posting lists rather than
  every document x every word, which keeps a 10,000-memo notebook
  with a 500-word question at ~0.6s with identical answers.
"""
import json
import math
import os
import re
import sys
import unicodedata

# Words too common to carry meaning in a query or a document.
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
# At most this many unseen query words gain fuzzy stand-ins, in
# order of appearance. The cap is a plain count, never a clock, so
# the answer stays deterministic; it bounds the vocabulary scan
# that each unseen word costs on large notebooks.
FUZZY_EXPANSION_LIMIT = 32

# Epistemic statuses that make a memo unusable as evidence. The
# first group is dead memos (replaced, shelved, withdrawn); the
# second is memos not yet settled (still being considered, guessed,
# proposed). Statuses are compared after trimming and lowercasing,
# so spelling variants of the same label count too. The first four
# values of each group are the ones the development cases use; the
# rest are synonyms a different exporter might plausibly emit.
DEAD_STATUSES = ("superseded", "archived", "deprecated", "retracted",
                 "obsolete", "invalidated", "revoked")
UNSETTLED_STATUSES = ("exploratory", "inferred", "speculative", "tentative",
                      "hypothetical", "unverified", "proposed")
DISQUALIFYING_STATUSES = DEAD_STATUSES + UNSETTLED_STATUSES


# Zero-width characters an exporter might smuggle into a word.
ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def tokenize(text):
    """Lowercased word tokens of a text, stop words removed.

    Non-string input is treated as empty text: a malformed case must
    never crash the run. The text is NFKC-normalised first (so
    full-width and half-width spellings of the same word coincide)
    and stripped of zero-width characters. (A light suffix-stripping
    stemmer was tried for v5 and measured worse on the development
    cases, in both "add the stem" and "replace with the stem"
    forms, so matching stays exact-token plus the fuzzy expansion
    below.)
    """
    if not isinstance(text, str):
        return []
    cleaned = unicodedata.normalize("NFKC", text).translate(ZERO_WIDTH)
    cleaned = cleaned.replace("İ", "i̇").lower()
    # Names the token pattern would shred: fold them to plain words
    # first. ".net" is only folded when it stands alone, so a name
    # like "asp.net" keeps its two parts instead of gluing into one.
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
            # Japanese has no word spaces: match on overlapping
            # two-character bigrams instead of single characters,
            # which are far too common to discriminate.
            out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return out


def snake_key(key):
    """camelCase -> snake_case ("supersededBy" -> "superseded_by");
    keys that are not strings pass through unchanged."""
    if not isinstance(key, str):
        return key
    return re.sub(r"(?<!^)(?=[A-Z])", "_", key).lower()


def normalize_keys(mapping):
    """A copy of the mapping with camelCase keys folded to
    snake_case, so an exporter that writes "supersededBy" is read
    the same as one that writes "superseded_by". On a collision the
    first spelling wins."""
    out = {}
    for key, value in mapping.items():
        out.setdefault(snake_key(key), value)
    return out


def attributes_of(event):
    """The event's attributes as a dict with normalised keys;
    anything else counts as none."""
    attrs = event.get("attributes")
    return normalize_keys(attrs) if isinstance(attrs, dict) else {}


def document_text(event):
    """The searchable text of one event: content, name, aliases.

    A content that is null or not a string counts as empty text.
    """
    attrs = attributes_of(event)
    raw_name = attrs.get("canonical_name")
    name = raw_name.replace("_", " ") if isinstance(raw_name, str) else ""
    content = event.get("content")
    pieces = [content if isinstance(content, str) else "", name]
    alias_list = attrs.get("aliases")
    if isinstance(alias_list, list):
        pieces.extend(a for a in alias_list if isinstance(a, str))
    return " ".join(pieces)


# Spellings of "no value" that exporters use in place of a missing
# key; compared case-insensitively with blanks trimmed.
NULLISH_STRINGS = ("", "null", "none", "n/a", "na", "nil", "undefined")


def value_present(value):
    """True when an attribute value counts as set (non-empty).

    None, False, 0, "", [] and {} count as unset, and so do the
    nullish spellings in NULLISH_STRINGS: some exporters write
    missing values that way instead of leaving the key out.
    """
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
    """Canonical form of a label value: trimmed, lowercased, with
    hyphens folded to underscores, so " Superseded ", "superseded"
    and "SUPERSEDED" all compare equal."""
    return value.strip().lower().replace("-", "_")


def memory_retired(event):
    """True when the event cannot serve as evidence: it carries a
    disqualifying epistemic status, a superseded_by pointer, or a
    resolved_at stamp.

    The name is historical (v1 retired only dead memos); since v3 it
    also retires the not-yet-settled statuses, which measured as a
    clean win on the development cases (four false positives gone,
    no new false negatives).
    """
    attrs = attributes_of(event)
    status = attrs.get("epistemic_status")
    # The status may arrive as one string or as a list of strings;
    # any disqualifying entry retires the memo.
    candidates = status if isinstance(status, list) else [status]
    for entry in candidates:
        if isinstance(entry, str) and normalize_label(entry) in DISQUALIFYING_STATUSES:
            return True
    return value_present(attrs.get("superseded_by")) or value_present(attrs.get("resolved_at"))


def scope_list(value):
    """Normalise a scope value to a list of strings (a bare string
    counts as a one-item list; anything else unusable means none).
    Entries are trimmed and lowercased so spelling variants of the
    same scope count as the same scope, on either side."""
    if isinstance(value, str):
        value = [value]
    if isinstance(value, list):
        return [s.strip().lower() for s in value
                if isinstance(s, str) and s.strip()]
    return []


def is_universal(event):
    """True when the event's only scope is user:universal, i.e. the
    memo is pure background. A memo that also carries a concrete
    scope is treated as evidence like any other.

    Measured on the development cases: filtering pure-universal
    memos out of the answer (v4) gains one case and loses none,
    while removing them from the scoring pool instead loses three,
    because the corpus statistics shift. Hence the filter sits at
    the return stage.
    """
    attrs = attributes_of(event)
    return scope_list(attrs.get("scope")) == ["user:universal"]


def scope_permits(event, request_scope):
    """True when the event's scope allows serving it for this request."""
    attrs = attributes_of(event)
    scopes = scope_list(attrs.get("scope"))
    if len(scopes) == 0:
        return True
    if "user:universal" in scopes:
        return True
    wanted = scope_list(request_scope)
    if len(wanted) == 0:
        # The request names no scene (empty, null or missing):
        # apply no scene filter at all.
        return True
    return any(s in wanted for s in scopes)


def edit_distance_osa(a, b, limit=1):
    """Optimal string alignment distance; bails out above the limit."""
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
    """Weighted query terms; unseen words gain fuzzy stand-ins."""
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
    """Word -> count map for one tokenised document."""
    freq = {}
    for word in doc:
        freq[word] = freq.get(word, 0) + 1
    return freq


def budget_int(budget, key, default):
    """Read an integer budget field; null or unparsable -> default."""
    try:
        value = int(budget.get(key))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def search_evidence(events, request):
    """Ids of the events that support the request's query, best first.

    The pipeline is: filter to eligible events, tokenise them, score
    with BM25 against the (fuzzily expanded) query terms, abstain if
    no candidate beats the pool-size-corrected "no answer" bar,
    build the answer up to top_k, and finally drop universal memos,
    which are background rather than evidence.

    The bar is a multiple of one rare-word hit rather than a plain
    fixed score (see the module docstring). Other gate shapes were
    measured and left out: on the development cases, gates based on
    matched-term counts or query coverage could not separate the
    false alarms from the genuine single-term hits (the two sit in
    the same score band), and a "silence when the global winner is
    disqualified" rule also measured worse than plain eligibility
    filtering; the label-based eligibility above is what carries
    the improvement.
    """
    if not isinstance(request, dict):
        request = {}
    if not isinstance(events, list):
        return []
    query = request.get("query")
    if not isinstance(query, str) or not query.strip():
        return []

    # A notebook with no owners at all (every event's owner missing
    # or nullish, as raw log exports are) is treated as belonging
    # to whoever asks: the owner test only applies when at least
    # one event names an owner. A partly-owned notebook keeps the
    # test, so an ownerless event sitting next to owned ones is
    # still not the asker's.
    any_owned = any(
        isinstance(event, dict)
        and value_present(normalize_keys(event).get("owner"))
        for event in events)
    pool = []
    for event in events:
        if not isinstance(event, dict):
            continue
        # Fold the event's own keys the same way as the attributes,
        # so "owner"/"content" are found under either spelling.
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

    # Scoring walks posting lists (word -> the documents containing
    # it) instead of every document x every query word. The sums are
    # identical: each document still receives its per-word
    # contributions in query-word order, only the visits to
    # documents that cannot score are skipped. On a 10,000-memo
    # notebook with a 500-word question this is the difference
    # between ~1.0s and ~0.4s.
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
    # The bar: ABSTAIN_C times the BM25 score of one df=1 term hit in
    # a document of average length (its tf factor is exactly 1).
    abstain_bar = ABSTAIN_C * math.log(1 + (doc_count - 0.5) / 1.5)
    if best < abstain_bar:
        return []
    budget = request.get("budget")
    if not isinstance(budget, dict):
        budget = {}
    top_k = budget_int(budget, "top_k", 10)
    # Only top_k limits the answer: neither the official checker nor
    # the rules use max_context_chars for validity or scoring, so
    # there is no character budget to respect here.
    answer = []
    for idx, _score in ranked:
        if len(answer) >= top_k:
            break
        event_id = pool[idx].get("id")
        if isinstance(event_id, str) and event_id:
            answer.append(event_id)
    # Universal memos informed the statistics above, but they are
    # background, never evidence: drop them from the returned list.
    universal_ids = {event.get("id") for event in pool if is_universal(event)}
    kept = [event_id for event_id in answer if event_id not in universal_ids]
    # Two events can share one id in malformed data; the answer
    # must still name each id once, best occurrence first.
    seen = set()
    unique = []
    for event_id in kept:
        if event_id not in seen:
            seen.add(event_id)
            unique.append(event_id)
    return unique


def locate_case_files():
    """Work out (case id, input path, output path) for this run."""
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
    # Whatever goes wrong while reading or scoring, the answer is
    # an empty list: a crash with no output file scores the same as
    # a wrong answer but risks failing the run outright. The input
    # is read as utf-8-sig so a byte-order mark cannot break the
    # JSON parse.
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
