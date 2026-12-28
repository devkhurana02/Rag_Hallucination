"""Apply a verification decision to the old candidates without changing their text."""
from collections import Counter
from statistics import median

from verify_claims import choose

ARMS = ("verified", "quality", "first", "ranked")


def key(row):
    return row["model"], row["id"]


def compare(ledger, actions, verdicts):
    changes = {}
    rows = []
    for row in ledger:
        k = key(row)
        name, status = choose(actions[k], verdicts.get("/".join(k)))
        changes[k] = name
        offered = dict(row["decisions"])
        offered["verified_natural"] = row["outputs"][name] if name else None
        offered["verified_length_gate"] = (
            offered["verified_natural"] if name and (name == "original" or actions[k][name]["length_gate"])
            else None
        )
        if status == "fallback" and not row["quality_extension"]:
            raise ValueError("Invalid fallback")
        rows.append(dict(row, decisions=offered, verification=status))

    for model in ("qwen", "mistral"):
        group = [r for r in rows if r["model"] == model]
        pool = [r for r in group if not r["base"] and not r["refusal"]]
        if not group or not pool:
            raise ValueError("Incomplete cohort")
        order = {}
        for arm in ("quality", "verified", "first"):
            def score(r):
                name = changes[key(r)] if arm == "verified" else arm
                info = actions[key(r)][name]
                return info["hhem"], info["lettuce"], r["id"]

            order[arm] = sorted(
                (r for r in pool if r["decisions"][arm + "_natural"]), key=score
            )
        order["ranked"] = sorted(pool, key=lambda r: (r["risk"], r["id"]))
        n = min(map(len, order.values()))
        for arm in ARMS:
            chosen = {r["id"] for r in order[arm][:n]}
            for r in group:
                decisions = r["decisions"]
                if r["base"]:
                    decisions[arm] = r["outputs"]["original"]
                elif r["id"] not in chosen:
                    decisions[arm] = None
                elif arm == "ranked":
                    decisions[arm] = r["outputs"]["original"]
                else:
                    decisions[arm] = decisions[arm + "_natural"]
        counts = [sum(bool(r["decisions"][name]) for r in group) for name in ARMS]
        if len(set(counts)) != 1:
            raise ValueError("Mismatched coverage")

    for r in rows:
        chosen = {v for v in r["decisions"].values() if v}
        if not chosen.issubset(r["outputs"].values()) or (r["refusal"] and chosen):
            raise ValueError("Changed answer or released refusal")
        if r["base"] and set(r["decisions"].values()) != {r["outputs"]["original"]}:
            raise ValueError("Changed frozen decision")
        if r["decisions"]["verified_natural"] and not r["decisions"]["quality_natural"]:
            raise ValueError("Added unrelated output")
    return rows


def summarize(rows, items, checks):
    coverage, trace, overlap = [], {}, []
    for g in ("all", "qwen", "mistral"):
        group = [r for r in rows if g == "all" or r["model"] == g]
        for name in group[0]["decisions"]:
            released = [r for r in group if r["decisions"][name]]
            words = [len(items[r["decisions"][name]]["response"].split()) for r in released]
            coverage.append(dict(
                group=g, policy=name, inputs=len(group), returned=len(words),
                coverage=len(words) / len(group), abstained=len(group) - len(words),
                distinct_questions=len(set(r["id"] for r in released)),
                originals=sum(r["decisions"][name] == r["outputs"]["original"] for r in released),
                extensions=sum(r["quality_extension"] and
                               r["outputs"]["quality"] == r["decisions"][name] for r in released),
                median_words=median(words) if words else None,
                requested_length=sum(70 <= n <= 100 for n in words),
            ))
        for suffix in ("", "_natural"):
            for other in ARMS[1:]:
                pairs = [(r["decisions"]["verified" + suffix], r["decisions"][other + suffix])
                         for r in group]
                overlap.append(dict(group=g, policy="verified" + suffix, comparison=other + suffix,
                    same=sum(bool(a) and a == b for a, b in pairs),
                    different=sum(bool(a and b) and a != b for a, b in pairs),
                    only_verified=sum(bool(a) and not b for a, b in pairs),
                    only_comparison=sum(bool(b) and not a for a, b in pairs),
                    neither=sum(not (a or b) for a, b in pairs)))
        subset = [checks["/".join(key(r))] for r in group if r["quality_extension"]]
        trace[g] = dict(
            inputs=len(group), base=sum(r["base"] for r in group),
            refusals=sum(r["refusal"] for r in group), capped=sum(r["at_limit"] for r in group),
            attempted_extensions=len(subset), claims=sum(len(c["claims"]) for c in subset),
            multi_claim=sum(len(c["claims"]) > 1 for c in subset),
            decomposition_empty=sum(not c["claims"] for c in subset),
            passed_extension_checks=sum(c["passed"] for c in subset),
            intact_pass_claim_check_failed=sum(not c["sentence"]["failed"] and
                                               any(t["failed"] for t in c["claims"]) for c in subset),
            status=dict(Counter(r["verification"] for r in group)),
            failure_counts=dict(Counter(t for c in subset for t in c["reasons"])),
        )
    return coverage, trace, overlap
