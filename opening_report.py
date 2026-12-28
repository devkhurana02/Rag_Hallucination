"""Pre-review audit and descriptive comparisons. Reads no reviewer responses."""
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from hhem_predict import load, check, save, digest, text_hash
from opening_study import activate, ROOT, OUT, REPO
from opening_pipeline import RESULT, replay
from opening_policy import ARMS, key
from opening_review import REVIEW, audit
from revision_policy import gate, fingerprint

SHARE = REPO / "experiments/opening"
MANIFEST = OUT / "completed_checksums.json"
NAMES = {"adaptive": "Opening verification + adaptive abstention",
         "verified": "Extra-sentence verification",
         "quality": "Quality-aware revision", "first": "First-sentence extraction",
         "ranked": "Confidence ranking"}
GROUPS = ("all", "qwen", "mistral", "how_why", "what")


def require(test, message):
    if not test:
        raise ValueError(message)


def audit_pairs(rows, items):
    from verbosity_generate import prompt
    sources = load(ROOT/"sources.json")
    ledger = {key(r):r for r in rows}
    require(len({s["id"] for s in sources}) == len({s["article"] for s in sources}) == 100,
            "Source mismatch")
    require(len(ledger) == len(rows) == 200, "Unpaired generations")
    for name in GROUPS[1:3]:
        generated = load(ROOT/(name+".json"))
        for s, gen in zip(sources, generated, strict=True):
            require(s["evidence_hash"] == text_hash(s["context"]) == gen["evidence_hash"]
                    and text_hash(prompt(s,"detailed")) == gen["prompt_hash"]
                    and gen["model"] == name and gen["id"] == s["id"]
                    and text_hash(gen["response"]) == gen["response_hash"], "Draft mismatch")
            r = ledger[name,s["id"]]
            require(r["article"] == s["article"] and
                    r["question_family"] == ("how_why" if s["stratum"] < 2 else "what"),
                    "Wrong source group")
            require(items[r["outputs"]["original"]]["response"] == gen["response"],
                    "Original mismatch")
            for h in {r["opening_id"], *r["outputs"].values(), *r["decisions"].values()} - {None}:
                item = items[h]
                require(fingerprint(item) == h and item["context"] == s["context"]
                        and item["question"] == s["question"], "Wrong response assignment")
        arm_counts = [sum(bool(r["decisions"][m]) for r in rows if r["model"] == name) for m in ARMS]
        require(len(set(arm_counts)) == 1, "Unequal comparator coverage")


def audit_routes(rows, items, checks):
    """Recompute support, margins, and threshold choices from the raw score fields."""
    actions = {key(a):a for m in GROUPS[1:3] for a in load(OUT/m/"actions.json")}

    def passed(v):
        return (bool(v["claims"]) and not v["issues"] and
                all(u["full_score"] < .20 and u["lettuce_score"] <= .50
                    for u in [v["sentence"], *v["claims"]]) and
                all(c["overlap"] >= .35 and c["local_score"] < .20 for c in v["claims"]))

    def cutoff(verdicts):
        units = [u for v in verdicts for u in [v["sentence"], *v["claims"]]]
        weak = any(u["full_score"] >= .10 or u["lettuce_score"] >= .25 or
                   u.get("local_score",0) >= .10 or u.get("overlap",1) < .50 for u in units)
        return .84 if weak else .72

    for group in checks.values():
        for v in group.values():
            require(passed(v) == v["passed"], "Invalid support decision")
    for r in rows:
        d = r["decisions"]
        a = actions[key(r)]
        k = "/".join(key(r))
        first = checks["opening"][k]
        h = r["opening_id"]
        offer = d["verified_natural"]
        require(first["sentence"]["text"] == items[h]["response"], "Wrong opening")
        require(d["adaptive"] == d["adaptive_natural"], "Adaptive text changed")
        require(not r["refusal"] or not any(d.values()), "Refusal released")
        if not offer or not passed(first):
            require(all(d[p] is None for p in ("opening_only_check","claims_only","adaptive",
                                               "strict","fixed")), "Unsafe release")
            continue
        require(d["opening_only_check"] == offer, "Opening filter mismatch")
        tail = []
        if r["base"]:
            info = a
            tail = [checks["tail"][k+"/"+str(i)] for i in range(1,len(a["units"]))]
        elif h == offer:
            info = a["first"]
        else:
            info = a["quality"]
            tail = [checks["extension"][k]]
        eligible = (info["lettuce"] <= .5 and info["hhem"] < .5 and all(map(passed,tail)))
        require(d["claims_only"] == (offer if eligible else h), "Later sentence mismatch")

        def confidence(item, score):
            return 1 - gate(("opening",r["id"],r["model"],"detailed"),score,
                            len(items[item]["response"].split()))["p"]

        full_p = confidence(offer,info["lettuce"])
        first_p = confidence(h,first["sentence"]["lettuce_score"])
        for m, rule in (("strict",.84), ("fixed",.72), ("adaptive",None)):
            choice = None
            if first_p >= (rule or cutoff([first])):
                choice = h
            if eligible and full_p >= (rule or cutoff([first,*tail])):
                choice = offer
            require(choice == d[m], "Incorrect threshold or fallback")


def diagnostic(verdicts):
    return dict(sentences=len(verdicts), claims=sum(len(v["claims"]) for v in verdicts),
                passed=sum(v["passed"] for v in verdicts),
                multiple=sum(len(v["claims"])>1 for v in verdicts),
                empty=sum(not v["claims"] for v in verdicts),
                echo_removed=sum(len(v["echoes"]) for v in verdicts),
                decomposition_issue=sum(bool(v["issues"]) for v in verdicts),
                intact_passed=sum(not v["sentence"]["failed"] for v in verdicts),
                intact_only_pass=sum(not v["sentence"]["failed"] and not v["passed"] for v in verdicts),
                exclusive_reasons=dict(Counter(v["reasons"][0] for v in verdicts if len(v["reasons"])==1)),
                reasons=dict(Counter(reason for v in verdicts for reason in v["reasons"])))


def compare(rows, items, checks):
    coverage, overlap, summary = [], [], {}
    for g in GROUPS:
        group = [r for r in rows if g in ("all",r["model"],r["question_family"])]
        for m in group[0]["decisions"]:
            chosen = [(r,r["decisions"][m]) for r in group if r["decisions"][m]]
            lengths = [len(items[h]["response"].split()) for r,h in chosen]
            coverage.append(dict(group=g, policy=m, inputs=len(group), returned=len(chosen),
                coverage=len(chosen)/len(group), withheld=len(group)-len(chosen),
                distinct_questions=len({r["id"] for r,h in chosen}),
                original_text=sum(h==r["outputs"]["original"] for r,h in chosen),
                opening_alone=sum(h==r["opening_id"] for r,h in chosen),
                more_than_opening=sum(h!=r["opening_id"] for r,h in chosen),
                median_words=median(lengths) if chosen else None,
                requested_length=sum(70<=n<=100 for n in lengths)))
            if m in ("adaptive","adaptive_natural"):
                continue
            method = "adaptive" if m in ARMS else "adaptive_natural"
            pairs = [(r["decisions"][method],r["decisions"][m]) for r in group]
            overlap.append(dict(group=g,policy=method,comparison=m,
                same=sum(bool(a) and a==b for a,b in pairs),
                different=sum(bool(a and b) and a!=b for a,b in pairs),
                only_adaptive=sum(bool(a) and not b for a,b in pairs),
                only_comparison=sum(bool(b) and not a for a,b in pairs),
                neither=sum(not (a or b) for a,b in pairs)))
        ids = {"/".join(key(r)) for r in group}
        offered = [r for r in group if r["decisions"]["verified_natural"]]
        tested = [r for r in offered if r["route"]["opening_passed"]]
        primary = [r for r in tested if r["route"]["whole_ok"] and r["route"]["later_passed"]]
        summary[g] = dict(inputs=len(group), questions=len({r["id"] for r in group}),
            draft_median_words=median(r["words"] for r in group),
            drafts_in_range=sum(70<=r["words"]<=100 for r in group),
            refusals=sum(r["refusal"] for r in group), capped=sum(r["at_limit"] for r in group),
            routes=dict(Counter(r["route"]["action"] for r in group)),
            prior=dict(Counter(r["verification"] for r in group)),
            opening=diagnostic([checks["opening"][k] for k in sorted(ids)]),
            offered_opening=diagnostic([checks["opening"]["/".join(key(r))] for r in offered]),
            extension=diagnostic([v for k,v in checks["extension"].items() if k in ids]),
            tail=diagnostic([v for k,v in checks["tail"].items() if k.rsplit("/",1)[0] in ids]),
            opening_thresholds=dict(Counter(str(r["route"]["opening_cut"]) for r in tested)),
            eligible_full_thresholds=dict(Counter(str(r["route"]["full_cut"]) for r in primary)),
            caution_flags=dict(Counter(f for r in tested for f in r["route"]["opening_flags"])),
            changed_vs_fixed=sum(r["decisions"]["fixed"]!=r["decisions"]["adaptive"] for r in group),
            changed_vs_strict=sum(r["decisions"]["strict"]!=r["decisions"]["adaptive"] for r in group))
    return coverage, overlap, summary


def writeup(coverage, overlap, summary, review):
    by = {(c["group"],c["policy"]):c for c in coverage}
    shared = {(c["group"],c["comparison"]):c for c in overlap}
    all_stats = summary["all"]
    offered = all_stats["offered_opening"]
    openings = all_stats["opening"]
    route = Counter(all_stats["routes"])
    a = by["all","adaptive"]
    prev = by["all","verified_natural"]
    fixed = by["all","fixed"]
    strict = by["all","strict"]
    lines = [
        "# Can the system verify the opening before answering?",
        "",
        "**Stage — automatic comparison, before independent review.**",
        "",
        f"The adaptive policy returns **{a['returned']} of {a['inputs']} drafts "
        f"({a['coverage']:.1%})** and abstains on {a['withheld']}. The previous "
        f"extra-sentence verifier offers {prev['returned']}. Among these offers, "
        f"{route['opening_rejected']} fail the new opening checks and {route['low_confidence']} "
        "do not clear the confidence requirement. These decisions do not establish how "
        "many errors the system prevented or how many good answers it withheld.",
        "",
        "## Design",
        "",
        "Each of 100 previously unused SQuAD v1.1 training articles supplies one question "
        "and one passage. Qwen3-1.7B and Mistral-7B-Instruct-v0.3 each received the same "
        "user prompt requesting 70–100 words. There are 100 pairs of drafts. "
        "The number of returned answers counts drafts, so a question can count twice.",
        "",
        f"Median draft length was {summary['qwen']['draft_median_words']:g} words for Qwen3 "
        f"and {summary['mistral']['draft_median_words']:g} for Mistral. The requested length "
        f"was met by {summary['qwen']['drafts_in_range']} of 100 Qwen3 drafts and "
        f"{summary['mistral']['drafts_in_range']} of 100 Mistral drafts. Because length enters "
        "the confidence estimate, generator differences in coverage can reflect both length "
        "and detector scores. We retained all drafts regardless of length.",
        "",
        "We checked exact matches and near duplicates against 432 earlier controlled inputs "
        "and 989 historical RAGTruth sources. Only 31 articles met the earlier wording filter "
        "and the freshness criteria. The sample adds 20 other how questions, 38 explanatory "
        "what questions and 11 broader what questions. Comparisons between experiments can "
        "therefore reflect differences in the questions. Model pretraining exposure is unknown.",
        "",
        "## Coverage under each strategy's own rules",
        "",
        "| Strategy | Qwen3 / 100 | Mistral / 100 | Total / 200 | Coverage | Questions reached / 100 | Opening alone | Longer | Median words | 70–100 words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ARMS:
        policy = name+"_natural"
        r = by["all",policy]
        lines.append(f"| {NAMES[name]} | {by['qwen',policy]['returned']} | {by['mistral',policy]['returned']} "
                     f"| {r['returned']} | {r['coverage']:.1%} | {r['distinct_questions']} | "
                     f"{r['opening_alone']} | {r['more_than_opening']} | {r['median_words'] or '—'} | "
                     f"{r['requested_length']} |")
    lines += ["",
        "Confidence ranking retains unedited drafts at the quality-aware method's count per "
        "generator. It has no independent natural cutoff. Opening alone means exact equality "
        "to the first sentence, including single-sentence originals. All older editing "
        "methods keep previously accepted originals intact, so first-sentence extraction "
        "can also return a longer answer. Length is descriptive. "
        "A short answer may still fully answer the question.",
        "",
        "## Where the decisions change",
        "",
        f"The previous verifier already abstained on {route['prior_withheld']} inputs. "
        f"Of its {offered['sentences']} offers, {offered['passed']} passed all opening checks. "
        f"The intact sentence alone passed on {offered['intact_passed']}, including "
        f"{offered['intact_only_pass']} rejected by decomposition or claim checks. "
        f"{offered['decomposition_issue']} of the {offered['sentences']} offered openings "
        "had a problem with decomposition. A failed split counts as a rejection even if "
        "the answer could be supported.",
        "",
        f"The local HHEM check failed on {offered['reasons'].get('local_hhem',0)} of "
        f"{route['opening_rejected']} rejected openings. For "
        f"{offered['exclusive_reasons'].get('local_hhem',0)} it was the only failed check. "
        "A one- or two-sentence window may omit evidence elsewhere in the passage. "
        "We will examine human ratings on these cases separately as an exploratory diagnostic. "
        "We have kept the decision rules unchanged.",
        "",
        f"Across all {openings['sentences']} openings the splitter produced {openings['claims']} "
        f"claims. It produced multiple claims for {openings['multiple']} openings and no usable "
        f"claims for {openings['empty']}. The pipeline also checked "
        f"{all_stats['extension']['sentences']} proposed extra sentences and "
        f"{all_stats['tail']['sentences']} subsequent sentences from previously accepted originals.",
        "",
        "The policy first checks each sentence and its claims against the passage with "
        "HHEM and LettuceDetect. Each claim must also pass HHEM on a local evidence window "
        "and meet a minimum word overlap. Warnings from either detector or weak local overlap "
        "raise required estimated support from 72% to 84%. The frozen estimate uses the generator, "
        "answer length and LettuceDetect score for the exact candidate. The thresholds carry "
        "no guarantee of error rates on revised text.",
        "",
        f"The stricter threshold applied to {all_stats['opening_thresholds'].get('0.84',0)} "
        f"of {offered['passed']} eligible opening candidates. The system returned just the "
        f"opening in {route['support_fallback']} cases after a failed content check on the "
        f"longer answer and {route['confidence_fallback']} after a failed confidence check. "
        "Each fallback must qualify independently.",
        "",
        "| Decision rule | Qwen3 | Mistral | Total | Coverage |",
        "|---|---:|---:|---:|---:|"]
    for m,label in [("verified_natural","Prior extra-sentence verification"),
                    ("opening_only_check","Add the opening check"),
                    ("claims_only","Check all sentences, allow fallback"),
                    ("fixed","All checks + fixed 72%"),
                    ("strict","All checks + fixed 84%"),
                    ("adaptive","All checks + adaptive 72% or 84%")]:
        lines.append(f"| {label} | {by['qwen',m]['returned']} | {by['mistral',m]['returned']} "
                     f"| {by['all',m]['returned']} | {by['all',m]['coverage']:.1%} |")
    lines += ["",f"Compared with fixed 72%, adaptation changes {all_stats['changed_vs_fixed']} "
              f"decisions and returns {fixed['returned']-a['returned']} fewer answers. "
              f"Compared with fixed 84%, it changes {all_stats['changed_vs_strict']} decisions "
              f"and returns {a['returned']-strict['returned']} more answers. A decision changes "
              "when the selected text changes or only one policy returns an answer.",
              "", "## Like-for-like comparison at matched coverage", "",
              f"Each strategy returns {by['qwen','adaptive']['returned']} Qwen3 drafts and "
              f"{by['mistral','adaptive']['returned']} Mistral drafts. The release counts match "
              "within each generator. The selected questions can differ. The table counts "
              "inputs by what each pair of policies returns.", "",
              "| Compared with adaptive | Same text | Different text | Adaptive only | Comparator only | Both abstain | Longer than opening |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for m in ARMS[1:]:
        r=shared["all",m]
        lines.append(f"| {NAMES[m]} | {r['same']} | {r['different']} | {r['only_adaptive']} | "
                     f"{r['only_comparison']} | {r['neither']} | {by['all',m]['more_than_opening']} |")
    lines += ["", "The last column counts longer responses from the comparator. "
              f"At the same coverage, adaptive returned {a['more_than_opening']} longer responses "
              f"and extra-sentence verification returned {by['all','verified']['more_than_opening']}. "
              "Reviewers will determine whether the shorter answers remain complete and useful. "
              "Small differences between confidence rules involve few drafts, so estimates "
              "of their relative benefit may be imprecise.",
              "","## Breakdown by question type without matching","",
              "| Questions | Drafts | Previous offers | Opening rejected | Confidence rejected | Adaptive returns | Coverage |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for g,label in (("how_why","How or why"), ("what","What")):
        r=by[g,"adaptive"]
        actions=Counter(summary[g]["routes"])
        lines.append(f"| {label} | {r['inputs']} | {by[g,'verified_natural']['returned']} | "
                     f"{actions['opening_rejected']} | {actions['low_confidence']} | {r['returned']} | {r['coverage']:.1%} |")
    lines += ["","## What the human study will test","",
        f"Each reviewer independently rates the same {review['records']} distinct answers "
        "in different orders. Exact repetitions across drafts and policies appear only once. "
        "The review includes every original and standalone opening, even when withheld. "
        "It covers eligible edits as well. Reviewers see the question, passage and answer. "
        "They rate grounding, completeness, coherence and explanatory detail. Keep these "
        "comparisons and the mapping key private until both reviews are complete.",
        "",
        "The primary comparison is adaptive versus extra-sentence verification at equal "
        "coverage. The endpoint counts supported, complete and coherent releases per input. "
        "An abstention contributes zero. Secondary outcomes include the share of returned "
        "answers with unsupported content, useful explanations and the quality of rejected "
        "openings. We will resolve disagreements and uncertainty before scoring, then use "
        "5,000 paired bootstrap samples by article for 95% intervals. Detector scores alone "
        "cannot identify the better strategy.",
        "",
        "See [coverage by policy](coverage.csv), [pairwise overlap](overlap.csv) and "
        "[diagnostics](summary.json). All results here are descriptive. The live application "
        "and earlier experiments remain unchanged.", ""]
    return "\n".join(lines)


def main():
    from quality_common import guard, verify_stage
    from quality_compare import csvfile
    from revision_snapshot import verify
    from tests.test_opening_review import exercise
    guard()
    verify()
    check(load("reports/claim_verify/human-fd0c230e55ef/final/checksums.json"))
    for name in ("results","review"):
        verify_stage(name)
    rows,items,checks = replay()
    for name,data in (("ledger",rows),("items",items),("checks",checks)):
        require(load(RESULT/(name+".json")) == data, "Mismatch on replay")
    audit_pairs(rows,items)
    audit_routes(rows,items,checks)
    review = load(REVIEW/"audit.json")
    expected = audit(items)
    expected["versions_per_question"] = {str(k):v for k,v in expected["versions_per_question"].items()}
    expected["versions"] = sum(len(r["outputs"])+1 for r in rows)
    expected["exact_duplicates"] = expected["versions"] - len(items)
    require(review == expected,"Form audit mismatch")
    for slot in "AB":
        exercise((REVIEW/f"Reviewer_{slot}.html").read_text(),
                 load(REVIEW/"private_key.json")[slot])
    coverage,overlap,summary = compare(rows,items,checks)
    with TemporaryDirectory(dir=OUT) as directory:
        path=Path(directory)
        csvfile(path/"coverage.csv",coverage)
        csvfile(path/"overlap.csv",overlap)
        save(path/"summary.json",summary)
        (path/"report.md").write_text(writeup(coverage,overlap,summary,review))
        for p in sorted(path.iterdir()):
            for target in (RESULT/p.name, SHARE/("README.md" if p.name=="report.md" else p.name)):
                if target.exists():
                    require(p.read_bytes() == target.read_bytes(), f"Refusing to replace {target}")
                else:
                    with target.open("xb") as stream:
                        stream.write(p.read_bytes())
    guard()
    if not MANIFEST.exists():
        files = [f for d in (OUT,ROOT,SHARE) for f in d.rglob("*")
                 if f.is_file() and not any(part.startswith(".") for part in f.relative_to(d).parts)
                 and not any(part.startswith("human-") for part in f.relative_to(d).parts)
                 and not (f.parent==REVIEW and f.name.startswith("opening-"))]
        files += list(REPO.glob("opening_*.py")) + list((REPO/"tests").glob("test_opening*.py"))
        save(MANIFEST,{str(p):digest(p) for p in sorted(files)})
    check(load(MANIFEST))
    print(len(load(MANIFEST)),"files verified",review)
    print(RESULT/"report.md")


if __name__=="__main__":
    activate()
    main()
