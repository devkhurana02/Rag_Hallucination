"""Label-free proposal and release decisions for exact, deletion-only revisions."""

from functools import lru_cache
import json, math, re
from pathlib import Path

from hhem_predict import examples, check, text_hash, lines, load
from revision_snapshot import OUT, REPO
from revision_claims import clauses, prompt, sentences

METHODS = ("selective", "prefix", "first", "clause")
DEPENDENT = re.compile(
    r"""^["'“‘(*\s-]*(?:it|its|this|that|these|those|they|their|them|he|his|she|her|such|as a result|therefore|consequently|thus|however|also|additionally|furthermore|moreover|in addition|for (?:example|instance)|then|but|and|which|both|in contrast|on the other hand|another|instead|hence|finally|similarly|second(?:ly)?|third(?:ly)?)\b""",
    re.I,
)
COMPLETE = re.compile(r"""[.!?]["'”’)]*$""")


@lru_cache
def policies():
    cfg = load(REPO / "configs/confirmatory.json")
    if cfg != load("data/confirm400/frozen/models.json"):
        raise ValueError("Changed fitted policies")
    return cfg["combined"], load(REPO / "configs/live.json")["budgets"]


def rule(p, cut):
    if cut is None or max(1 - p, p) < cut:
        return -1
    return int(p >= 0.5)


def gate(key, score, words):
    if not 0 <= score <= 1 or words <= 0:
        raise ValueError("Invalid policy inputs")
    if key[0] == "benchmark":
        return dict(p=score, decisions={"native": int(score > 0.5)})
    q = min(1 - 1e-6, max(score, 1e-6))
    z = math.log(q / (1 - q))
    spec, shift = policies()
    if key[0] == "shift":
        fit = shift["15"]["policy"]
        logodds = fit["intercept"] + fit["slope"] * z
        cuts = {b: v["policy"]["upper"] for b, v in shift.items()}
    else:
        if key[2] not in ("qwen", "mistral"):
            raise ValueError(key)
        m = int(key[2] == "mistral")
        w = math.log(words)
        fit = spec["fit"]
        logodds = fit["intercept"] + sum(
            a * b for a, b in zip(fit["coef"], [z, w, m, w * m, z * m], strict=True)
        )
        cuts = {
            b: table["cut"] if table else None
            for b, table in spec["rules"]["global"]["all"].items()
        }
    p = 1 / (1 + math.exp(-logodds))
    return dict(p=p, decisions={b: rule(p, c) for b, c in cuts.items()})


def originals():
    """Project the text fields, never the targets bundled in the benchmark."""
    meta = {}
    for r in lines("data/test.jsonl"):
        meta["benchmark", r["id"]] = (
            r["source_id"],
            r["question"],
            r["model"],
            "native",
        )
    for r in lines("data/shift/answers.jsonl"):
        meta["shift", r["source_id"]] = (
            r["source_id"],
            r["question"],
            "qwen",
            r["role"],
        )
    for stage in ["verbosity", "calibration400", "confirm400"]:
        for r in load(Path("data") / stage / "sources.json"):
            for m in ["qwen", "mistral"]:
                for s in ["short", "detailed"]:
                    meta[stage, r["id"], m, s] = (r["id"], r["question"], m, s)
    raw = {}
    for stage, source in [
        ("benchmark", "reports/test_predictions.jsonl"),
        ("shift", "reports/shift_predictions.jsonl"),
    ] + [
        (s, f"data/{s}/detector/predictions.jsonl")
        for s in ["verbosity", "calibration400", "confirm400"]
    ]:
        for r in lines(source):
            key = (stage, r["id"]) if stage == "benchmark" else (stage, r["source_id"])
            if stage not in ("benchmark", "shift"):
                key += r["model"], r["style"]
            if (
                key in raw
                or r["source_id"] != meta[key][0]
                or r["predicted"] != int(r["score"] > 0.5)
                or bool(r["spans"]) != bool(r["predicted"])
            ):
                raise ValueError(key)
            raw[key] = (r["score"], r["spans"])
    if raw.keys() != meta.keys():
        raise ValueError("Wrong key set")
    result = {}
    for key, context, answer in examples():
        sid, question, model, style = meta[key]
        score, spans = raw[key]
        if key in result or any(
            answer[p["start"] : p["end"]] != p["text"] for p in spans
        ):
            raise ValueError(key)
        result[key] = dict(
            source_id=sid,
            model=model,
            style=style,
            context=context,
            question=question,
            response=answer,
            score=score,
            spans=spans,
        )
    if result.keys() != meta.keys():
        raise ValueError("Missing answer")
    return result


def overlaps(text, a, b, spans):
    return any(
        text[max(a, r["start"]) : min(b, r["end"])].strip()
        for r in spans
        if max(a, r["start"]) < min(b, r["end"])
    )


def annotate(row, parts):
    answer = row["response"]
    if list(sentences(answer)) != [(u["start"], u["end"]) for u in parts]:
        raise ValueError("Changed segmentation")
    result = []
    for u in parts:
        a, b = u["start"], u["end"]
        if (
            u["sha256"] != text_hash(prompt(row["context"], answer[a:b]))
            or not 0 <= u["hhem"] <= 1
        ):
            raise ValueError("Changed sentence")
        segments = [
            dict(start=i, end=j, lettuce=overlaps(answer, i, j, row["spans"]))
            for i, j in clauses(answer, a, b)
        ]
        ld = any(c["lettuce"] for c in segments)
        result.append(
            dict(**u, clauses=segments, lettuce=ld, suspect=ld or u["hhem"] >= 0.5)
        )
    return result


def render(text, ranges):
    pieces = [text[a:b] for a, b in ranges]
    # Only the clause arm uses a separate range for the original final stop.
    if len(pieces) > 1 and pieces[-1] == "." and ranges[-1][0] > ranges[-2][1]:
        return " ".join(pieces[:-1]) + "."
    return " ".join(pieces)


def trim_modifier(text, unit):
    """Try a narrower edit at the first suspect sentence, without rewriting."""
    a, b = unit["start"], unit["end"]
    segments = unit["clauses"]
    if not unit["lettuce"] or text[b - 1] != ".":
        return None
    first = next(i for i, c in enumerate(segments) if c["lettuce"])
    if not first:
        return None
    split = segments[first]["start"]
    end = len(text[:split].rstrip())
    core = text[a : end - 1]
    if text[end - 1] not in ",;" or len(core.split()) < 4 or not core[-1].isalnum():
        return None
    if text[end - 1] == "," and not re.match(
        r"(?:which|who|where|leading|making|resulting|allowing|providing|ensuring|suggesting|including|indicating)\b",
        text[split:b],
    ):
        return None
    # Do not intentionally delete an explicit qualification or contrast.
    if re.search(
        r"\b(?:except|but|unless|though|if|only|however|although|rather|instead|not)\b",
        text[split:b],
        re.I,
    ):
        return None
    return [[a, end - 1], [b - 1, b]]


def propose(text, units, method):
    if method not in METHODS:
        raise ValueError(method)
    if method == "clause":
        kept = []
        for u in units:
            if not u["suspect"]:
                kept.append([u["start"], u["end"]])
                continue
            core = trim_modifier(text, u)
            if core is None:
                return propose(text, units, "prefix")
            kept.extend(core)
            return validate_candidate(text, kept, core=render(text, core))
        return None, "no_trigger"
    if len(units) < 2:
        return None, "single"
    if method != "first":
        if units[0]["suspect"]:
            return None, "opening_suspect"
        if not any(u["suspect"] for u in units):
            return None, "no_trigger"
    kept = []
    for i, u in enumerate(units):
        a, b = u["start"], u["end"]
        if method == "first" and i:
            break
        if method != "first" and u["suspect"]:
            if method == "prefix":
                break
            continue
        if len(kept) < i and DEPENDENT.match(text[a:b]):
            continue
        kept.append([a, b])
    return validate_candidate(text, kept)


def validate_candidate(text, kept, **extra):
    candidate = render(text, kept)
    if (
        not COMPLETE.search(candidate)
        or not any(c.isalnum() for c in candidate)
        or len(candidate.split()) >= len(text.split())
    ):
        return None, "fragment"
    if (
        any(
            candidate.count(l) != candidate.count(r)
            for l, r in [("(", ")"), ("[", "]"), ("“", "”")]
        )
        or candidate.count('"') % 2
    ):
        return None, "punctuation"
    return dict(ranges=kept, response=candidate, **extra), "proposed"


def fingerprint(r):
    return text_hash(
        json.dumps(
            [r[k] for k in ("context", "question", "response")], ensure_ascii=False
        )
    )


def build():
    check(load(OUT / "units.lock.json"))
    data = originals()
    todo = {}
    drafts = {}
    for r in load(OUT / "units.json"):
        key = tuple(r["key"])
        src = data[key]
        words = len(src["response"].split())
        old = gate(key, src["score"], words)
        parts = annotate(src, r["units"])
        proposals = {}
        for method in METHODS:
            if not any(old["decisions"].values()):
                proposals[method] = dict(reason="always_released")
                continue
            item, reason = propose(src["response"], parts, method)
            if item:
                args = {
                    k: src[k] for k in ("model", "source_id", "context", "question")
                }
                args["response"] = item["response"]
                h = fingerprint(args)
                todo[h] = args
                proposals[method] = dict(**item, reason=reason, sha256=h)
            else:
                proposals[method] = dict(reason=reason)
        if key in drafts:
            raise ValueError("Duplicate key")
        drafts[key] = dict(
            key=key,
            original=dict(
                **old, words=words, score=src["score"], sha256=fingerprint(src)
            ),
            units=parts,
            proposals=proposals,
        )
    if drafts.keys() != data.keys():
        raise ValueError("Missing units")
    return drafts, todo


def disposition(original, proposal, budget, fixed_length=False):
    if original["decisions"][budget] == 0:
        return "unchanged"
    if proposal["reason"] != "proposed":
        return proposal["reason"]
    if (
        proposal["lettuce"] > 0.5
        or proposal["hhem"] >= 0.5
        or proposal.get("core_hhem", 0) >= 0.5
    ):
        return "failed_recheck"
    table = proposal["fixed_length" if fixed_length else "updated"]
    return "revised" if table["decisions"][budget] == 0 else "policy_withheld"
