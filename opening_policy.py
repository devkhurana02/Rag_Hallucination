"""Frozen routing and matching. No outcomes or reference answers are read."""
from verify_policy import compare, key
from revision_policy import gate

ARMS = ("adaptive", "verified", "quality", "first", "ranked")
CUTS = {"15": .72, "10": .84}


def caution(verdict):
    """Check margins across the intact sentence and its individual hypotheses."""
    if not verdict["passed"] or not verdict["claims"]:
        raise ValueError("Cannot estimate margin on a rejected sentence")
    signals = set()
    for x in [verdict["sentence"], *verdict["claims"]]:
        if max(x["full_score"], x.get("local_score", 0)) >= .10:
            signals.add("hhem")
        if x["lettuce_score"] >= .25:
            signals.add("lettuce")
        if x.get("overlap", 1) < .50:
            signals.add("anchor")
    return signals


def risk(row, text, ld):
    fitted = gate(("opening",row["id"],row["model"],"detailed"), ld, len(text.split()))
    return fitted["p"]


def release(opening, full, stage, opening_risk, full_risk, first, later, whole_ok):
    """Only previously offered inputs can be returned. Failed openings always abstain."""
    outcome = dict(opening_only_check=None, claims_only=None, fixed=None, strict=None, adaptive_natural=None)
    trace = dict(stage=stage, opening_risk=opening_risk, full_risk=full_risk,
                 opening_passed=first["passed"], later_passed=all(x["passed"] for x in later),
                 whole_ok=whole_ok, opening_flags=[], full_flags=[])
    if full is None:
        return outcome, dict(trace, action="prior_withheld")
    if not first["passed"]:
        return outcome, dict(trace, action="opening_rejected")
    outcome["opening_only_check"] = full
    flags = caution(first)
    trace["opening_flags"] = sorted(flags)
    accepted = whole_ok and trace["later_passed"]
    full_flags = set(flags)
    if accepted:
        for ext in later:
            full_flags.update(caution(ext))
    trace["full_flags"] = sorted(full_flags)
    outcome["claims_only"] = full if accepted else opening

    def route(adapt, default):
        full_cut = CUTS["10"] if adapt and full_flags else default
        first_cut = CUTS["10"] if adapt and flags else default
        if accepted and 1-full_risk >= full_cut:
            return full
        if 1-opening_risk >= first_cut:
            return opening
        return None

    outcome["fixed"] = route(False, CUTS["15"])
    outcome["strict"] = route(False, CUTS["10"])
    final = outcome["adaptive_natural"] = route(True, CUTS["15"])
    trace["opening_cut"] = CUTS["10" if flags else "15"]
    trace["full_cut"] = CUTS["10" if full_flags else "15"]
    if final is None:
        action = "low_confidence"
    elif full != opening and final == opening:
        action = "confidence_fallback" if accepted else "support_fallback"
    elif full == opening:
        action = "opening"
    else:
        action = "intact" if stage == "original" else "extension"
    return outcome, dict(trace, action=action)


def choose_all(baseline, actions, extras, openings, tails, items, first_ids, kinds):
    rows = compare(baseline, actions, extras)
    for r in rows:
        k = "/".join(key(r))
        original = r["outputs"]["original"]
        offer = r["decisions"]["verified_natural"]
        opening = first_ids[k]
        r["opening_id"] = opening
        r["question_family"] = kinds[r["id"]]
        first = openings[k]
        active = []
        info = actions[key(r)]
        if offer is not None:
            if r["base"]:
                active = [tails[k+"/"+str(i)] for i in range(1,len(info["units"]))]
                ld, hh = info["lettuce"], info["hhem"]
            else:
                candidate = info["quality"] if offer != opening else info["first"]
                if not candidate or candidate["id"] != offer:
                    raise ValueError("Changed revision")
                ld, hh = candidate["lettuce"], candidate["hhem"]
                if offer != opening:
                    active = [extras[k]]
        if offer and not items[offer]["response"].startswith(items[opening]["response"]):
            raise ValueError("Fallback text changed")
        p = risk(r,items[opening]["response"],first["sentence"]["lettuce_score"])
        q = risk(r,items[offer]["response"],ld) if offer else None
        decisions, trace = release(opening,offer,r["verification"],p,q,first,active,
                                   bool(offer and ld<=.5 and hh<.5))
        r["route"] = trace
        r["decisions"].update(decisions)
        if offer and (not r["base"] and not first["passed"]) and decisions["adaptive_natural"]:
            raise ValueError("Unchecked opening")
        if r["refusal"] and any(r["decisions"].values()):
            raise ValueError("Refusal released")

    # The new policy may withhold old acceptances. Give each comparator its
    # own original priority order and the same number of slots per generator.
    for model in ("qwen","mistral"):
        group = [r for r in rows if r["model"]==model]
        count = sum(bool(r["decisions"]["adaptive_natural"]) for r in group)
        for r in group:
            r["decisions"]["adaptive"] = r["decisions"]["adaptive_natural"]
        for arm in ARMS[1:]:
            def priority(r):
                if r["base"] or arm=="ranked":
                    return (int(not r["base"]),r["risk"],0,r["id"])
                target = r["decisions"][arm+"_natural"]
                a = actions[key(r)]
                c = a["first"] if a["first"] and a["first"]["id"]==target else a["quality"]
                if c["id"]!=target:
                    raise ValueError("Missing baseline candidate")
                return (1,c["hhem"],c["lettuce"],r["id"])
            pool = sorted([r for r in group if r["decisions"][arm+"_natural"]],key=priority)
            if len(pool)<count:
                raise ValueError("Not enough baseline outputs")
            selected={r["id"] for r in pool[:count]}
            for r in group:
                d=r["decisions"]
                d[arm]=d[arm+"_natural"] if r["id"] in selected else None
        if any(sum(bool(r["decisions"][m]) for r in group)!=count for m in ARMS):
            raise ValueError("Unequal selection")
    return rows
