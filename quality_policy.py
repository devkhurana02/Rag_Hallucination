"""Fixed English heuristics for deciding when an extractive revision can be offered."""

import re
from revision_policy import DEPENDENT, COMPLETE, validate_candidate
from hhem_predict import text_hash

STOP = set(
    """a an the by on is in of to was were been be are from as can had has have that this there their its it they he she what when where how why which who whom these those not into and then so about for other also if with or are did doing does do being his her at during out given passage evidence according answer because due fact explained explains known""".split()
)
REFUSE = re.compile(
    r"unable to answer|cannot (?:be (?:determined|answered)|answer)|(?:information|evidence|context) is insufficient|insufficient (?:information|evidence)|(?:text|passage|evidence|context).{0,45}(?:does not|doesn't|fails to|do not|is not|no information)|not (?:explicitly |directly )?(?:stated|provided|mentioned|specified) in|no information (?:is|about)",
    re.I,
)
VAGUE = re.compile(
    r"\b(?:various|multiple|many|several|different|a (?:number|variety) of) (?:ways|means|reasons|factors|methods|aspects|causes|mechanisms|steps|strategies|approaches|things)[.!?]?$|\b(?:as follows|the following|below|these reasons|a combination of factors)[.!?]?$",
    re.I,
)
DEGREE = re.compile(
    r"\b(?:primarily|mainly|predominantly|solely|exclusively|only|entirely|always|never|every|all|most|least|very|extremely|significantly|greatly|highly|high|highest|lowest|largest|first|best|worst|led directly to|guaranteed|certainly|undoubtedly|particularly)\b",
    re.I,
)
GAP = re.compile(
    r"^(?:in response|later|in turn|in particular|further|by doing so|for this reason|as mentioned|in other words|in fact|likewise|the latter|such|another|in doing so|specifically|conversely)\b",
    re.I,
)
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*%?")


def terms(t):
    return set(re.findall(r"[a-z0-9]+", t.lower())) - STOP


def explicit_refusal(t):
    return bool(
        REFUSE.search(t)
        and (
            len(t.split()) <= 12
            or re.match(
                r"^(?:sorry|unable to answer|i cannot|the (?:given )?(?:passage|evidence|context) (?:does not|doesn't))",
                t.strip(),
                re.I,
            )
        )
    )


def unsafe(t, context):
    if REFUSE.search(t):
        return "refusal_or_missing_evidence"
    if VAGUE.search(t):
        return "empty_lead_in"
    if not COMPLETE.search(t) or len(t.split()) < 4:
        return "fragment"
    if set(NUMBER.findall(t)) - set(NUMBER.findall(context)):
        return "new_number"
    if set(DEGREE.findall(t.lower())) - set(DEGREE.findall(context.lower())):
        return "unanchored_degree"
    return None


def verified(ld, hh):
    return ld <= 0.5 and hh < 0.5


def options(text, units):
    """Candidate spans are Unicode offsets in the untouched draft."""
    if len(units) < 2:
        return []
    starts = [(0,)] + [(0, j) for j in range(1, len(units))]
    out = []
    for ids in starts:
        if len(ids) >= len(units):
            continue
        ranges = [[units[i]["start"], units[i]["end"]] for i in ids]
        proposal, _ = validate_candidate(text, ranges)
        if proposal:
            out.append(dict(**proposal, indices=list(ids)))
    return out


def assess(src, units, candidate, cosine):
    """Return a reason for exclusion plus a reproducible semantic score where available."""
    text = src["response"]
    context = src["context"]
    q = src["question"]
    i = candidate["indices"][-1]
    x = [text[units[j]["start"] : units[j]["end"]] for j in candidate["indices"]]
    for j, t in zip(candidate["indices"], x, strict=True):
        if units[j]["suspect"]:
            return "sentence_flag", None
        reason = unsafe(t, context)
        if reason:
            return reason, None
    if DEPENDENT.match(x[0]) and re.match(
        r"^(?:but|however|additionally|also|furthermore|therefore|moreover|in addition|which|thus|this means)\b",
        x[0],
        re.I,
    ):
        return "dangling_start", None
    extra = terms(x[0]) - terms(q)
    if len(extra) < 2 or not extra & terms(context):
        return "low_information", None
    if cosine(q, x[0]) < 0.32 or cosine(context, x[0]) < 0.22:
        return "low_relevance", None
    if i == 0:
        return "eligible", cosine(q, x[0])
    if i > 1 and (DEPENDENT.match(x[1]) or GAP.match(x[1])):
        return "orphan_reference", None
    if len((terms(x[1]) - terms(x[0])) & terms(context)) < 2:
        return "little_new_evidence", None
    link = cosine(x[0], x[1])
    relevance = cosine(q, x[1])
    evidence = cosine(context, x[1])
    if link > 0.90:
        return "repetition", None
    if link < 0.30 or relevance < 0.20 or evidence < 0.22:
        return "topic_change", None
    return "eligible", 0.4 * relevance + 0.3 * link + 0.2 * evidence + 0.1 * (
        1 - units[i]["hhem"]
    )


def choose(candidates, method):
    passed = [p for p in candidates if verified(p["lettuce"], p["hhem"])]
    if method == "first":
        return next((p for p in passed if len(p["indices"]) == 1), None)
    if method != "quality":
        raise ValueError(method)
    return max(
        (p for p in passed if p["quality_check"] == "eligible"),
        key=lambda p: (len(p["indices"]), p["relevance_score"], -p["indices"][-1]),
        default=None,
    )


def select(rows):
    """Decide without outcomes. Compare equal-size cohorts within each generator."""
    for m in ["qwen", "mistral"]:
        group = [r for r in rows if r["model"] == m]
        base = {r["id"] for r in group if r["base"]}
        pool = [r for r in group if not r["base"] and not r["refusal"]]
        ranks = sorted(pool, key=lambda r: (r["risk"], r["id"]))
        proposed = {
            k: sorted(
                [r for r in pool if r[k] is not None],
                key=lambda r: (r[k]["hhem"], r[k]["lettuce"], r["id"]),
            )
            for k in ["quality", "first"]
        }
        n = min(map(len, proposed.values()))
        controls = {
            "frozen": [],
            "ranked": ranks[:n],
            "ranked_natural": ranks[: len(proposed["quality"])],
        }
        for k, rr in proposed.items():
            controls[k] = rr[:n]
            controls[k + "_natural"] = rr
            controls[k + "_length_gate"] = [r for r in rr if r[k]["length_gate"]]
        for name, rr in controls.items():
            selected = {r["id"] for r in rr}
            for r in group:
                if r["id"] in base:
                    r["policies"][name] = "original"
                elif r["id"] in selected:
                    r["policies"][name] = (
                        name.split("_")[0]
                        if name.startswith(("first", "quality"))
                        else "original"
                    )
                else:
                    r["policies"][name] = None
