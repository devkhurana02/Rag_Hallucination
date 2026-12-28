"""Replay saved predictions and export final text without exposing labels or rejected drafts."""

from collections import Counter
import json
from hhem_predict import digest, load, save, lines, check
from revision_snapshot import OUT, verify
from revision_claims import cache, get_cache
from revision_policy import build, gate, disposition, originals
from revision_recheck import DECISIONS, FREEZE
from revision_evaluate import EVAL


def audit():
    verify()
    check(load(FREEZE)["hashes"])
    check(load(EVAL / "checksums.json"))
    scores = {**cache(), **get_cache("sentences"), **get_cache("candidates")}
    raw = {r["sha256"]: r["score"] for r in lines(OUT / "lettuce.jsonl")}
    drafts, todo = build()
    src = originals()
    if raw.keys() != todo.keys():
        raise ValueError("Reverification cache mismatch")
    rows = {}
    for r in lines(DECISIONS):
        k = tuple(r["key"])
        original = r["original"]
        if (
            k in rows
            or original != drafts[k]["original"]
            or r["units"] != drafts[k]["units"]
        ):
            raise ValueError("Input drift")
        for u in r["units"]:
            if u["hhem"] != scores[u["sha256"]]["score"]:
                raise ValueError("Sentence mismatch")
        for m, p in r["proposals"].items():
            if any(p[f] != v for f, v in drafts[k]["proposals"][m].items()):
                raise ValueError("Changed proposal")
            if p["reason"] == "proposed":
                s = raw[p["sha256"]]
                if s != p["lettuce"] or scores[p["hhem_sha256"]]["score"] != p["hhem"]:
                    raise ValueError("Wrong recheck score")
                if "core" in p and scores[p["core_sha256"]]["score"] != p["core_hhem"]:
                    raise ValueError("Wrong clause score")
                if (
                    gate(k, s, p["words"]) != p["updated"]
                    or gate(k, s, original["words"]) != p["fixed_length"]
                ):
                    raise ValueError("Threshold replay failed")
            for b in original["decisions"]:
                if p["actions"][b] != disposition(original, p, b) or (
                    m == "selective"
                    and p["fixed_actions"][b] != disposition(original, p, b, True)
                ):
                    raise ValueError("Wrong action")
        rows[k] = r
    if rows.keys() != src.keys():
        raise ValueError("Missing predictions")
    records = []
    for v in lines(EVAL / "outcomes.jsonl"):
        k = tuple(v["key"])
        p = rows[k]["proposals"]["selective"]
        action = p["actions"][v["budget"]]
        text = {"unchanged": src[k]["response"], "revised": p.get("response")}.get(
            action
        )
        if (
            action != v["action"]
            or bool(text) != bool(v["take"])
            or len((text or "").split()) != v["out_words"]
        ):
            raise ValueError("Release mismatch")
        records.append(
            dict(
                key=k,
                budget=v["budget"],
                status=action if text else "withheld",
                reason=action,
                answer=text,
            )
        )
    if len(records) != 900 + 4 * (2051 - 900) or len(
        {(r["key"], r["budget"]) for r in records}
    ) != len(records):
        raise ValueError("Missing or duplicate records")
    dest = OUT / "selective_answers.jsonl"
    with dest.open("x") as f:
        for r in records:
            print(json.dumps(r, allow_nan=False), file=f)
    verify()
    result = dict(
        original_files_unchanged=len(load(OUT / "original_hashes.json")),
        answers=len(rows),
        rechecked=len(todo),
        sentences=sum(len(r["units"]) for r in rows.values()),
        clauses=sum(len(u["clauses"]) for r in rows.values() for u in r["units"]),
        counts_by_answer_and_budget=Counter(r["status"] for r in records),
        hashes={str(p): digest(p) for p in (dest, FREEZE, EVAL / "checksums.json")},
    )
    save(OUT / "audit.json", result)
    print(result)


if __name__ == "__main__":
    audit()
