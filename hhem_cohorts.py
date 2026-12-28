"""Verify original inputs and reconstruct paired cohorts, without changing archives."""

from pathlib import Path
from collections import Counter
import calibration400 as cal
import calibration_predict
import confirm_predict
import confirm_adjudicate
import verbosity_eval
import predict_shift
import evaluate_shift as shift
from hhem_predict import check, load, lines, OUT, LOCK, RAW, verify, digest

DEV = Path("reports/calibration400/development")
TEST = Path("reports/confirm400/evaluation")
SHIFT = Path("reports/shift_final")
DETECTORS = ("lettuce", "hhem")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original():
    check(load(OUT / "original_hashes.json"))


def predictions():
    check(load(LOCK)["hashes"])
    return verify(RAW)


def paired(key, cluster, y, det, hh, **fields):
    extra = {} if hh is None else {"hhem": hh[key]["score"]}
    require(y in (0, 1) and det["predicted"] == int(det["score"] > 0.5), str(key))
    return dict(
        key=key,
        cluster=cluster,
        target=int(y),
        lettuce=det["score"],
        **extra,
        **fields,
    )


def controlled(hh, stage):
    root = Path("data") / stage
    report = Path("reports") / stage
    sources = {s["id"]: s for s in load(root / "sources.json")}
    if stage == "verbosity":
        raw = verbosity_eval.integrity()
        # Resolve the local exports by their original digests. Stored
        # pilot verdicts also support replay if no external copies exist.
        saved = load("reports/length_aware/evaluation/decisions.json")["pilot"]
        targets = {(r["id"], *r["arm"].split()): r for r in saved}
        labels = {
            k: "Unsupported" if r["y"] else "Supported" for k, r in targets.items()
        }
        refs = load("reports/length_aware/evaluation/checksums.json")
        paths = [
            next(Path(p) for p in refs if Path(p).name == f"review-{s}.json")
            for s in "AB"
        ]
        if all(p.exists() for p in paths):
            check({str(p): refs[str(p)] for p in paths})
            gold, _, pending = verbosity_eval.reviews(
                paths, verbosity_eval.inputs(), report / "resolved.json"
            )
            require(
                not pending and {k: r["label"] for k, r in gold.items()} == labels,
                "Pilot review mismatch",
            )
    else:
        paths = [report / f"{stage}-{s}.json" for s in "AB"]
        resolved = report / f"{stage}-resolved.json"
        if stage == "calibration400":
            raw = calibration_predict.frozen()
            check(load(DEV / "provenance.json"))
            gold, _, pending = cal.reconcile(
                paths, calibration_predict.validate_sources(), resolved
            )
            saved = load(DEV / "held_out.json")
        elif stage == "confirm400":
            raw = confirm_predict.frozen()
            check(load(TEST / "provenance.json"))
            gold, _, pending = confirm_adjudicate.reconcile(paths, resolved)
            saved = load(TEST / "responses.json") + load(TEST / "refusals.json")
        else:
            raise ValueError(stage)
        require(not pending, "Unresolved disagreement")
        labels = {k: r["label"] for k, r in gold.items()}
        targets = {(r["id"], r["model"], r["style"]): r for r in saved}
    require(
        labels.keys() == raw.keys() == targets.keys(), "Review or detector key mismatch"
    )
    answers = {
        (r["id"], r["model"], r["style"]): r for r in load(root / "responses.json")
    }
    require(answers.keys() == raw.keys(), "Missing answers")
    out = []
    for k, item in targets.items():
        label = labels[k]
        src = sources[k[0]]
        words = len(answers[k]["response"].split())
        require(
            item["words"] == words
            and raw[k]["score"] == item["score"]
            and src["article"] == item.get("article", src["article"]),
            "Input mismatch",
        )
        if "label" in item:
            require(item["label"] == label, "Label changed")
        if "target" in item:
            require(item["target"] == int(label == "Unsupported"), "Label changed")
        if label == "Refusal":
            continue
        require(label in ("Supported", "Unsupported"), "Unexpected label")
        out.append(
            paired(
                (stage, *k),
                src["article"],
                int(label == "Unsupported"),
                raw[k],
                hh,
                id=k[0],
                model=k[1],
                style=k[2],
                article=src["article"],
                words=words,
            )
        )
    counts = (len(out), sum(r["target"] for r in out), len({r["article"] for r in out}))
    require(
        counts
        == {
            "verbosity": (128, 60, 32),
            "calibration400": (400, 203, 35),
            "confirm400": (399, 186, 100),
        }[stage],
        counts,
    )
    return out


def shift_inputs():
    prior = load("reports/length_aware/development.json")
    check(prior["hashes"])
    check(
        {
            "reports/length_aware/development.json": load(
                "reports/length_aware/evaluation/checksums.json"
            )["reports/length_aware/development.json"]
        }
    )
    prov = load(SHIFT / "provenance.json")
    for p in [
        predict_shift.INPUT,
        predict_shift.OUTPUT,
        predict_shift.META,
        shift.BASE,
    ]:
        require(digest(p) == prov[p.name], "Changed shift archive")
    meta = load(predict_shift.META)
    require(
        all(
            meta[k] == v for k, v in predict_shift.verify(predict_shift.OUTPUT).items()
        ),
        "Bad shift provenance",
    )
    return prior["development"], {
        r["source_id"]: r for r in lines(predict_shift.OUTPUT)
    }


def shift_rows(hh, role):
    train, raw = shift_inputs()
    gold = (
        train
        if role == "calibration"
        else load("reports/length_aware/evaluation/decisions.json")["ragtruth"]
    )
    expected = load(SHIFT / "metrics.json")[role + "_refusals"]
    keys = [k for k, r in raw.items() if r["role"] == role and k not in expected]
    require(keys == [r["id"] for r in gold], "Wrong fold order or eligibility")
    out = []
    for g in gold:
        k = g["id"]
        require(g["score"] == raw[k]["score"], "Mismatched shift score")
        out.append(paired(("shift", k), k, g["y"], raw[k], hh, source_id=k))
    require(
        (len(out), sum(r["target"] for r in out))
        == ((88, 24) if role == "calibration" else (136, 30)),
        role,
    )
    if role == "evaluation":
        archive = {r["source_id"]: r for r in lines(SHIFT / "decisions.jsonl")}
        require(
            {k for k, r in archive.items() if r["decision"] == "Refusal"}
            == set(expected),
            "Refusal changed",
        )
        for r in out:
            s = archive[r["source_id"]]
            require(
                s["target"] == r["target"] and s["raw"] == r["lettuce"],
                "Label mismatch",
            )
    return out


def originals(hh, qwen):
    questions = {
        r["source_id"]: r
        for r in lines(predict_shift.INPUT)
        if r["role"] == "evaluation"
    }
    all_rows = []
    for r, d in zip(lines("data/test.jsonl"), lines(shift.BASE), strict=True):
        k = r["source_id"]
        require(
            all(r[t] == d[t] for t in ["source_id", "id", "model", "target"]),
            "Benchmark mismatch",
        )
        require(
            all(questions[k][t] == r[t] for t in ["question", "context"]),
            "Changed evidence",
        )
        all_rows.append(
            paired(("benchmark", r["id"]), k, r["target"], d, hh, model=r["model"])
        )
    require(
        Counter(r["cluster"] for r in all_rows) == {k: 6 for k in questions},
        "Incomplete groups",
    )
    groups = {k: [] for k in questions}
    for r in all_rows:
        groups[r["cluster"]].append(r)
    return all_rows, [r for q in qwen for r in groups[q["cluster"]]]


def detector_rows(rows, detector):
    return [
        dict(
            r,
            score=r[detector],
            predicted=int(
                r[detector] > 0.5 if detector == "lettuce" else r[detector] >= 0.5
            ),
        )
        for r in rows
    ]
