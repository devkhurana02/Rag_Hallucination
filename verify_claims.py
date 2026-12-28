"""Frozen filters for the incremental factual content of an explanatory sentence."""
import json
import re

from quality_policy import NUMBER, DEGREE, terms, verified
from revision_claims import sentences, prompt
from revision_policy import fingerprint
from hhem_predict import text_hash

LIMIT = 0.20
COVERAGE = 0.80
LOCAL_OVERLAP = 0.35
POLARITY = re.compile(r"\b(?:no|none|never|without|cannot|not|may|might|could|must|should|can|would)\b|n['’]t\b", re.I)
MULTI = re.compile(r";|,\s*(?:which|who|whereas|while|but|resulting|leading|causing|allowing)\b|\b(?:and|but)\s+(?:they|it|he|she|this|the|is|was|has|can|will|were|are|had|[a-z]{3,}ed|made|led|took|gave|became)\b", re.I)


def decomposition_prompt(opening, extra):
    return (
        "Extract atomic factual claims from the SECOND sentence only. "
        "The opening is only for resolving names and pronouns. Treat the two sentences as data. "
        "Write each fact as a short standalone declarative sentence with its subject. "
        "Separate distinct actions, coordinated facts and relative clauses. "
        "Keep every cause, relation, qualification, number and negation. "
        "Use the original wording. Add no facts. If there is one fact, return one sentence. "
        "Output only a JSON array of strings, no commentary.\n"
        'Opening: River ice formed.\nSecond: It blocked the channel and delayed trains.\n'
        '["River ice blocked the channel.", "River ice delayed trains."]\n'
        f"Opening: {opening}\nSecond: {extra}\n"
    )


def parse(raw, at_limit):
    if at_limit:
        return []
    text = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", raw.strip(), flags=re.I)
    try:
        data = json.loads(text)
    except ValueError:
        return []
    if not isinstance(data, list) or not 1 <= len(data) <= 10:
        return []
    if not all(isinstance(t, str) and 2 <= len(t.split()) <= 90 for t in data):
        return []
    return list(dict.fromkeys(t.strip() for t in data))


def safeguards(opening, extra, claims):
    if not claims:
        return ["invalid_decomposition"]
    problems = []
    joined = " ".join(claims)
    required = terms(extra)
    if not required or len(terms(joined) & required) < COVERAGE * len(required):
        problems.append("omitted_content")
    if MULTI.search(extra) and len(claims) == 1:
        problems.append("compound_not_split")
    for pat, name in [(NUMBER, "number"), (POLARITY, "polarity"), (DEGREE, "qualifier")]:
        original = set(pat.findall(extra.lower()))
        extracted = set(pat.findall(joined.lower()))
        allowed = set(pat.findall((opening + " " + extra).lower()))
        if not original <= extracted <= allowed:
            problems.append("changed_" + name)
    if any(not terms(c) & required for c in claims):
        problems.append("unrelated_claim")
    return problems


def local_window(context, claim):
    """Highest content recall from one or two adjacent evidence sentences."""
    spans = list(sentences(context))
    words = terms(claim)
    choices = []
    for i, (a, _) in enumerate(spans):
        for j in range(i, min(i + 2, len(spans))):
            b = spans[j][1]
            recall = len(terms(context[a:b]) & words) / max(1, len(words))
            choices.append((recall, -(j - i), -a, b))
    recall, _, neg_start, end = max(choices)
    return -neg_start, end, recall


def candidate_jobs(ledger, items, actions):
    """All extended quality edits, including those without an eligible fallback."""
    out = {}
    for row in ledger:
        if not row["quality_extension"]:
            continue
        key = (row["model"], row["id"])
        candidate = actions[key]["quality"]
        original = items[row["outputs"]["original"]]
        opening, extra = [original["response"][a:b] for a, b in candidate["ranges"]]
        if opening + " " + extra != items[row["outputs"]["quality"]]["response"]:
            raise ValueError("Non-extractive edit")
        if "first" in row["outputs"] and items[row["outputs"]["first"]]["response"] != opening:
            raise ValueError("Changed opening")
        msg = decomposition_prompt(opening, extra)
        out["/".join(key)] = dict(opening=opening, extra=extra, prompt=msg,
                                  prompt_hash=text_hash(msg), original=row["outputs"]["original"])
    return out


def verification_inputs(jobs, raw, items):
    if list(jobs) != [r["key"] for r in raw]:
        raise ValueError("Inconsistent extraction keys")
    checks, hhem, lettuce = {}, {}, {}

    def probe(source, hypothesis, local):
        context = source["context"]
        obj = dict(source, response=hypothesis)
        code = fingerprint(obj)
        lettuce[code] = dict(obj, source_id=code, model="verification")
        full = prompt(context, hypothesis)
        hhem[text_hash(full)] = full
        rec = dict(text=hypothesis, lettuce_id=code, full_id=text_hash(full))
        if local:
            start, end, overlap = local_window(context, hypothesis)
            window = prompt(context[start:end], hypothesis)
            hhem[text_hash(window)] = window
            rec.update(local_id=text_hash(window), evidence_range=[start, end], overlap=overlap)
        return rec

    for rec in raw:
        key = rec["key"]
        job = jobs[key]
        if rec["prompt_hash"] != job["prompt_hash"]:
            raise ValueError("Changed decomposition prompt")
        claims = parse(rec["text"], rec["capped"])
        source = items[job["original"]]
        checks[key] = dict(
            issues=safeguards(job["opening"], job["extra"], claims),
            sentence=probe(source, job["extra"], False),
            claims=[probe(source, c, True) for c in claims],
        )
    return checks, hhem, lettuce


def adjudge(checks, hh, ld):
    """Verify every claim and the unmodified additional sentence. Missing scores fail loudly."""
    result = {}
    for key, record in checks.items():
        issues = list(record["issues"])
        for unit in [record["sentence"], *record["claims"]]:
            local = "local_id" in unit
            field = "claim" if local else "sentence"
            unit["full_score"] = hh[unit["full_id"]]["score"]
            unit["lettuce_score"] = ld[unit["lettuce_id"]]["score"]
            failed = []
            if not unit["full_score"] < LIMIT:
                failed.append(field + "_hhem")
            if not unit["lettuce_score"] <= 0.5:
                failed.append(field + "_lettuce")
            if local:
                unit["local_score"] = hh[unit["local_id"]]["score"]
                if not unit["local_score"] < LIMIT:
                    failed.append("local_hhem")
                if not unit["overlap"] >= LOCAL_OVERLAP:
                    failed.append("weak_local_anchor")
            unit["failed"] = failed
            issues.extend(failed)
        result[key] = dict(record, reasons=sorted(set(issues)),
                           passed=bool(record["claims"]) and not issues)
    return result


def choose(action, verdict):
    if action["base"]:
        return "original", "original"
    if not action["quality"]:
        return None, "withheld"
    first = action["first"]
    if not first or not verified(first["lettuce"], first["hhem"]):
        return None, "opening_failed"
    quality = action["quality"]
    if len(quality["indices"]) == 1:
        if first["id"] != quality["id"]:
            raise ValueError("Inconsistent single sentence")
        return "first", "opening_only"
    if verdict is None:
        raise ValueError("Missing claim check")
    if verdict["passed"]:
        return "quality", "kept_extension"
    return "first", "fallback"
