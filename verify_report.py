"""Cross-check locked outputs and prepare aggregate-only reporting."""
from collections import Counter
from pathlib import Path
import csv
import json
from tempfile import TemporaryDirectory

from verify_study import OUT, ROOT, REPO, activate
from verify_no_example import BASE, RESULT, CLAIMS, replay
from verify_review import REVIEW, audit
from verify_policy import ARMS
from hhem_predict import load, save, digest, check
from revision_snapshot import verify

SHARE = REPO / "experiments/claim_verify"
NAMES = dict(verified="Claim verification",quality="Quality-aware revision",
             first="First sentence",ranked="Confidence ranking")


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def independent(rows, items, checks):
    from quality_common import guard,verify_stage
    from tests.test_verify_review import exercise
    guard()
    verify()
    verify_stage("clean_results")
    verify_stage("review")
    ensure(len(rows)==200 and len({r["article"] for r in rows})==100,"Wrong study size")
    ensure(len({(r["article"],r["model"]) for r in rows})==200,"Unpaired articles")
    keys = load(REVIEW/"private_key.json")
    audit(items, REVIEW)
    for slot in "AB":
        # The test export stays in memory and is never used for study metrics.
        exercise((REVIEW/f"Reviewer_{slot}.html").read_text(),keys[slot])
    variants = set()
    for row in rows:
        dec = row["decisions"]
        original = items[row["outputs"]["original"]]
        variants.add(row["outputs"]["original"])
        for h in dec.values():
            if h:
                variants.add(h)
                ensure(all(items[h][k] == original[k] for k in ("question","context")),
                       "Changed evidence")
        state = row["verification"]
        if row["quality_extension"]:
            test = checks[row["model"]+"/"+row["id"]]
            ensure(bool(test["passed"]) == (bool(test["claims"]) and
                   not test["issues"] and not test["sentence"]["failed"] and
                   not any(t["failed"] for t in test["claims"])), "Inconsistent support")
        if state == "kept_extension":
            ensure(test["passed"] and dec["verified_natural"]==dec["quality_natural"],
                   "Changed accepted extension")
        if state == "fallback":
            opening = dec["first_natural"]
            ensure(opening and dec["verified_natural"]==opening and not test["passed"],
                   "Invalid fallback")
            ensure(items[dec["quality_natural"]]["response"]==
                   items[opening]["response"]+" "+test["sentence"]["text"],"Non-verbatim opening")
        if state in ("withheld","opening_failed"):
            ensure(dec["verified_natural"] is None,"Unchecked opening")
    ensure(variants==set(items),"Missing review versions")
    for group in ("qwen","mistral"):
        counts = [sum(bool(r["decisions"][a]) for r in rows if r["model"]==group) for a in ARMS]
        ensure(len(set(counts))==1,"Matched coverage")


def report(rows, checks, coverage, counts, review):
    stats=counts["all"]
    status=Counter(stats["status"])
    sample=load(OUT/"study.json")["sampling"]
    selected={(r["group"],r["policy"]):r for r in coverage}
    matched=selected["all","verified"]["returned"]
    passed=sum(not t["failed"] for c in checks.values() for t in c["claims"])
    only=stats["intact_pass_claim_check_failed"]
    # Isolate cases that passed decomposition safeguards and intact sentence checks.
    incremental=sum(not c["sentence"]["failed"] and not c["issues"] and
                    any(t["failed"] for t in c["claims"]) and r["verification"]=="fallback"
                    for r in rows if r["quality_extension"]
                    for c in [checks[r["model"]+"/"+r["id"]]])
    common=[r for r in rows if r["decisions"]["verified"] and r["decisions"]["first"]]
    same=sum(r["decisions"]["verified"]==r["decisions"]["first"] for r in common)
    lines=[
        "# Claim verification with opening-sentence fallback",
        "",
        "**Exploratory automated comparison · Independent human ratings pending**",
        "",
        f"The previous quality-aware method proposed {stats['attempted_extensions']} additional sentences. "
        f"The new policy kept **{status['kept_extension']}**, returned the independently checked opening "
        f"in **{status['fallback']}** cases and withheld **{status['opening_failed']}** edits whose opening did not pass. "
        "These are decisions made by the system. The human evaluation will establish how often they helped.",
        "",
        "### Correction before review",
        "",
        "The first splitter copied a worked example into 72 of 84 outputs. The example was absent from the study data. "
        "That invalid run was archived. Its three retained extensions are excluded from this comparison. "
        f"The corrected prompt used no example. The example appeared in {counts['example_echoes']} corrected outputs. "
        f"The program excluded {counts['opening_echoes_removed']} repeated opening statements from the additional claims. "
        "All drafts, thresholds and detectors stayed fixed. Because the prompt was revised after inspecting automatic outputs, "
        "treat these results as exploratory. See the [correction note](correction.md).",
        "",
        "## Four strategies on the same drafts",
        "",
        f"Each strategy returned {matched} of 200 answers ({matched/200:.1%}) after matching counts separately for each generator. "
        "The methods may answer different questions. The natural counts use all eligible revisions before matching. "
        "Confidence ranking uses the previous quality-aware count as its natural quota.",
        "",
        "| Strategy | Natural returns | Matched Qwen3 | Matched Mistral | Matched extensions | Median words |",
        "|---|---:|---:|---:|---:|---:|"
    ]
    for arm in ARMS:
        r=selected["all",arm]
        lines.append(f"| {NAMES[arm]} | {selected['all',arm+'_natural']['returned']} | "
                     f"{selected['qwen',arm]['returned']} | {selected['mistral',arm]['returned']} | "
                     f"{r['extensions']} | {r['median_words']} |")
    lines.extend([
        "",
        f"All methods preserve {stats['base']} original releases. Explicit refusals ({stats['refusals']}) remain withheld. "
        f"{stats['capped']} drafts reached the token cap. The extension column counts two-sentence edits, excluding unmodified drafts.",
        "",
        f"At matched coverage, verification and first-sentence extraction returned answers for {len(common)} of the same inputs. "
        f"The wording was identical for {same} pairs and different for only {len(common)-same}. "
        "The overall methods can differ both in what they say and in which inputs they answer. "
        "The natural comparison includes every fallback on the same draft, including those dropped to match coverage.",
        "",
        f"Applying the original length-aware confidence rule to edited answers separately would return "
        f"{selected['all','verified_length_gate']['returned']} answers with verification, "
        f"{selected['all','quality_length_gate']['returned']} with prior quality-aware revision and "
        f"{selected['all','first_length_gate']['returned']} with extraction. This sensitivity analysis uses unmatched counts.",
        "",
        "## What changed on the same inputs",
        "",
        "| Generator | Extensions proposed | Kept | Fell back | Opening failed | Opening only from the start |",
        "|---|---:|---:|---:|---:|---:|"
    ])
    for name,title in [("qwen","Qwen3-1.7B"),("mistral","Mistral-7B-Instruct-v0.3"),("all","Both")]:
        x=counts[name]
        actions=Counter(x["status"])
        lines.append(f"| {title} | {x['attempted_extensions']} | {actions['kept_extension']} | "
                     f"{actions['fallback']} | {actions['opening_failed']} | {actions['opening_only']} |")
    lines.extend([
        "",
        f"Qwen3 produced {stats['claims']} diagnostic claims. {stats['multi_claim']} extra sentences yielded multiple distinct claims. "
        f"{stats['decomposition_empty']} yielded no valid list. Of the diagnostic claims, {passed} passed the full and local evidence checks. "
        f"{only} extra sentences passed their own detector checks but contained a proposed claim that failed a check. "
        f"In **{incremental}** cases the opening, intact extra sentence and decomposition safeguards all passed, so the separate claim check alone triggered fallback.",
        "",
        "### Reasons for rejecting extensions",
        "",
        "Counts are per proposed sentence and may overlap. They include checks on proposals whose openings were withheld.",
        "",
        "| Check | Sentences flagged |",
        "|---|---:|",
    ])
    reasons={"claim_hhem":"Claim against the passage (HHEM)", "claim_lettuce":"Claim against the passage (LettuceDetect)",
             "sentence_hhem":"Intact extra sentence (HHEM)", "sentence_lettuce":"Intact extra sentence (LettuceDetect)",
             "local_hhem":"Claim against local evidence (HHEM)", "weak_local_anchor":"Limited overlap with local evidence",
             "omitted_content":"Missing content words", "compound_not_split":"Possible unsplit compound",
             "invalid_decomposition":"No valid claim list", "changed_number":"Changed number",
             "changed_polarity":"Changed polarity or modality", "changed_qualifier":"Changed qualifier",
             "unrelated_claim":"Claim with no shared content words"}
    for label,n in Counter(stats["failure_counts"]).most_common():
        lines.append(f"| {reasons.get(label,label)} | {n} |")
    lines.extend([
        "",
        "## Interpretation and limits",
        "",
        "Only the original, an exact opening or an exact two-sentence extract can be released. "
        "The splitter receives the two sentences without the passage. Each proposed claim must pass HHEM on the full passage and on a one- or two-sentence evidence window, plus LettuceDetect on the full passage. "
        "The untouched extra sentence is checked separately to limit damage from omissions during splitting. "
        "An unchecked opening is never used as a fallback.",
        "",
        "A failed check can reflect a missed paraphrase, a poor local window or an incorrect decomposition. A pass can miss unsupported material. "
        "Some split statements were fragments or repeated information. The same Qwen3 checkpoint generated half of the drafts and split both generators’ edits. "
        "The detectors are reused across stages. These dependencies and lexical safeguards make independent human judgments important. "
        "The original 15% release setting does not guarantee a 15% error rate for these edits.",
        "",
        "## Sample and review",
        "",
        f"The study used 100 fresh SQuAD v1.1 how or why questions from 100 unused training articles, screened against {sample['old_controlled']} earlier controlled questions and {sample['old_ragtruth']} RAGTruth sources. "
        f"{100-sample['shorter_contexts']} contexts met the previous 110–205 word limit. {sample['shorter_contexts']} had 90–109 words. "
        "The generators received identical passages and detailed prompts. Freshness is relative to the project archive.",
        "",
        f"The {review['versions']} original and edited versions reduced to **{review['records']} distinct answers per reviewer**. "
        "Fallback uses an existing opening, so it introduces no duplicate review burden. "
        f"Related versions are separated by at least {min(review['minimum_spacing'].values())} positions. "
        "The two offline forms use different IDs and orders, with model names, policies and predictions hidden.",
        "",
        "The primary endpoint is the number of supported, complete and coherent returns per 200 inputs. "
        "The secondary endpoint also requires useful detail. Unsupported share uses returned answers as its denominator. "
        "Reviewers must complete both forms and adjudicate disagreements before policy accuracy or statistical comparisons are reported.",
        "",
        "[Coverage by generator](coverage.csv) · [Paired overlap](overlap.csv) · [Verification summary](summary.json) · [Study protocol](protocol.md) · [Reproduction](reproduce.md)",
    ])
    return "\n".join(lines)+"\n"


def main():
    rows,checks,coverage,counts,overlap=replay()
    items=load(BASE/"items.json")
    independent(rows,items,checks)
    ensure(rows==load(RESULT/"ledger.json") and counts==load(RESULT/"summary.json") and
           checks==load(RESULT/"checks.json"),"Replay mismatch")
    stats=load(REVIEW/"audit.json")
    doc=report(rows,checks,coverage,counts,stats)
    from quality_compare import csvfile
    with TemporaryDirectory() as tmp:
        for name,data in [("coverage.csv",coverage),("overlap.csv",overlap)]:
            p=Path(tmp)/name
            csvfile(p,data)
            ensure(p.read_bytes()==(RESULT/name).read_bytes(),"Changed CSV")
    artifacts={SHARE/"README.md":doc.encode(),RESULT/"report.md":doc.encode()}
    for f in ("coverage.csv","overlap.csv","summary.json"):
        artifacts[SHARE/f]=(RESULT/f).read_bytes()
    for f in ("protocol.md","reproduce.md","correction.md"):
        artifacts[RESULT/f]=(SHARE/f).read_bytes()
    for p,data in artifacts.items():
        if p.exists():
            ensure(p.read_bytes()==data,"Refusing to replace an existing result")
        else:
            with p.open("xb") as stream:
                stream.write(data)
    manifest=OUT/"completed_checksums.json"
    if not manifest.exists():
        files=[p for folder in (ROOT,OUT,SHARE) for p in folder.rglob("*")
               if p.is_file() and not p.name.startswith(".")]
        files+=list(REPO.glob("verify_*.py"))+list((REPO/"tests").glob("test_verify_*.py"))
        save(manifest,{str(p):digest(p) for p in sorted(files)})
    check(load(manifest))
    print(len(load(manifest)),"files verified")
    print(doc)


if __name__ == "__main__":
    activate()
    main()
