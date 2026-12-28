"""Decompose the confirmation result into localization, information loss and rechecks."""

from collections import Counter
from statistics import median
from revision_evaluate import join, compare, overlaps, table, EVAL
from revision_snapshot import OUT
from hhem_predict import check, digest, load, save

D = OUT / "diagnostics"


def localization(rows, data):
    pairs = []
    for r in rows:
        t = data[r["key"]]["response"]
        for i, u in enumerate(r["units"]):
            hit = overlaps(t, u["start"], u["end"], r["marks"])
            pairs.append(
                dict(
                    y=hit,
                    opening=i == 0,
                    lettuce=u["lettuce"],
                    hhem=u["hhem"] >= 0.5,
                    either=u["suspect"],
                )
            )
    result = []
    for where in ["all", "opening", "later"]:
        group = [
            r for r in pairs if where == "all" or r["opening"] == (where == "opening")
        ]
        for detector in ["lettuce", "hhem", "either"]:
            tp = sum(r["y"] and r[detector] for r in group)
            pos = sum(r["y"] for r in group)
            flagged = sum(r[detector] for r in group)
            result.append(
                dict(
                    location=where,
                    detector=detector,
                    n=len(group),
                    marked=pos,
                    flagged=flagged,
                    tp=tp,
                    precision=tp / flagged if flagged else None,
                    recall=tp / pos if pos else None,
                )
            )
    return result


def cost(arm):
    original = sum(r["words"] for r in arm)
    kept = sum(r["out_words"] for r in arm)
    unmarked = sum(r["unmarked"] for r in arm)
    left = sum(r["kept"] for r in arm)
    return dict(
        n=len(arm),
        original_words=original,
        released_words=kept,
        unmarked_words=unmarked,
        retained_unmarked=left,
        retained_share=left / unmarked if unmarked else None,
        originally_bad=sum(r["y"] for r in arm),
        residual=sum(r["residual"] for r in arm),
    )


def diagnostics():
    check(load(EVAL / "checksums.json"))
    cohorts, data = join()
    rows = cohorts["confirm400"]
    arms = compare(rows, "15")
    locations = []
    for model in ["all", "qwen", "mistral"]:
        for style in ["all", "short", "detailed"]:
            rr = [
                r
                for r in rows
                if (model == "all" or r["model"] == model)
                and (style == "all" or r["style"] == style)
            ]
            locations.extend(
                dict(model=model, style=style, **r) for r in localization(rr, data)
            )
    shared = []
    for other in ["first", "prefix", "fixed_length", "clause"]:
        a, b = arms["selective"], arms[other]
        idx = [i for i in range(len(rows)) if a[i]["edit"] and b[i]["edit"]]
        for method, arm in [("selective", a), (other, b)]:
            shared.append(
                dict(
                    comparator=other,
                    method=method,
                    exclusive=sum(v["edit"] for v in arm) - len(idx),
                    **cost([arm[i] for i in idx])
                )
            )
    cases = []
    details = []
    for model in ["all", "qwen", "mistral"]:
        edits = []
        acts = Counter()
        count = Counter()
        for r, v in zip(rows, arms["selective"], strict=True):
            if model != "all" and v["model"] != model or v["style"] != "detailed":
                continue
            text = data[r["key"]]["response"]
            u = r["units"][0]
            p = r["proposals"]["selective"]
            acts[v["action"]] += 1
            count["n"] += 1
            count["unsupported"] += v["y"]
            if v["y"] and not overlaps(text, u["start"], u["end"], r["marks"]):
                count["first_unmarked"] += 1
                count["first_unmarked_revised"] += v["edit"]
            if v["decision"] == 0:
                count["original_bad_released"] += v["y"]
            if v["edit"]:
                edits.append(v)
                count["multi_sentence"] += int(len(p["ranges"]) > 1)
                count["unchanged_length_pass"] += int(
                    p["fixed_actions"]["15"] == "revised"
                )
                count["non_prefix"] += int(not text.strip().startswith(p["response"]))
                if model == "all":
                    src = data[r["key"]]
                    cases.append(
                        dict(
                            key=r["key"],
                            question=src["question"],
                            evidence=src["context"],
                            original=text,
                            revision=p["response"],
                            old_marks=r["marks"],
                            ranges=p["ranges"],
                            residual=v["residual"],
                            words=v["words"],
                            out_words=v["out_words"],
                            old_p=r["original"]["p"],
                            new_p=p["updated"]["p"],
                            fixed_length_p=p["fixed_length"]["p"],
                        )
                    )
        details.append(
            dict(
                model=model,
                flow=acts,
                counts=count,
                edits=cost(edits),
                median_before=median(r["words"] for r in edits) if edits else None,
                median_after=median(r["out_words"] for r in edits) if edits else None,
            )
        )
    D.mkdir()
    table(D / "localization.csv", locations)
    table(D / "shared_edits.csv", shared)
    save(D / "detailed.json", details)
    save(D / "detailed_cases.json", cases)
    save(D / "checksums.json", {str(p): digest(p) for p in sorted(D.iterdir())})
    print(details[0])


if __name__ == "__main__":
    diagnostics()
