"""Build a blind reconciliation packet and cross-check pre-adjudication statistics."""

from collections import Counter
import json
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from calibration400 import REPORT, ROOT, load, reconcile, validate_sources, decode
from verbosity_package import form

DISPLAY = """
 el('issue').textContent=d.reason+' · '+(i+1)+' of '+data.length+' · '+d.source_id;
 el('reviews').replaceChildren();
 for(const [name,v] of [['A',d.review_a],['B',d.review_b]]){
   const box=document.createElement('section'),title=document.createElement('h2'),
     note=document.createElement('p'),use=document.createElement('button'),copy=document.createElement('p');
   title.textContent='Reviewer '+name+' · '+v.label;
   const chars=Array.from(d.response);
   let last=0;
   for(const s of [...v.spans].sort((a,b)=>a.start-b.start)){
     const mark=document.createElement('mark');
     mark.textContent=s.text;
     copy.append(chars.slice(last,s.start).join(''),mark);
     last=s.end;
   }
   copy.append(chars.slice(last).join(''));
   copy.style.whiteSpace='pre-wrap';
   note.textContent=v.notes||'No note provided';
   use.textContent='Use '+name+' verdict and spans';
   use.onclick=()=>{r.label=v.label;r.spans=JSON.parse(JSON.stringify(v.spans));save();show(i)};
   use.disabled=v.label==='Unsure';
   box.append(title,copy,note,use);el('reviews').append(box);
 }
"""


def main():
    paths = [REPORT / f"calibration400-{s}.json" for s in "AB"]
    rows = validate_sources()
    _, stats, task = reconcile(paths, rows)
    assert task == load(
        REPORT
        / (
            "adjudicate-"
            + "-".join(v[:12] for v in task["run"].split("-")[1:])
            + ".json"
        )
    )
    keys = load(ROOT / "private_key.json")
    texts = {k: v["response"] for k, v in rows.items()}
    a, b = [decode(load(p), slot, keys, texts) for p, slot in zip(paths, "AB")]
    x, y = [[d[k]["label"] for k in texts] for d in (a, b)]
    labels = ["Supported", "Unsupported", "Refusal", "Unsure"]
    assert abs(cohen_kappa_score(x, y) - stats["kappa"]) < 1e-12
    assert sum(i == j for i, j in zip(x, y)) / len(x) == stats["raw_agreement"]

    def chars(d):
        return {
            (k, i)
            for k, r in d.items()
            for s in r["spans"]
            for i in range(s["start"], s["end"])
        }

    left, right = chars(a), chars(b)
    assert (
        2 * len(left & right) / (len(left) + len(right)) == stats["character_micro_f1"]
    )
    items = task["records"]
    for r in items:
        u, v = r["review_a"], r["review_b"]
        r["reason"] = (
            "Verdict"
            if u["label"] != v["label"]
            else (
                "Span count" if len(u["spans"]) != len(v["spans"]) else "Span selection"
            )
        )
    priority = ["Verdict", "Span count", "Span selection"]
    items.sort(key=lambda r: priority.index(r["reason"]))
    stats.update(
        run=task["run"],
        labels=labels,
        rows_A_columns_B=confusion_matrix(x, y, labels=labels).tolist(),
        disputed_questions=len({r["question"] for r in items}),
        reasons=Counter(r["reason"] for r in items),
        exact_matches=len(rows) - len(items),
    )
    print(stats["rows_A_columns_B"], stats["reasons"])
    lines = [
        "# Adjudication index",
        "",
        "The order matches [the adjudication form](Adjudicator.html). Compare the evidence with the complete answer before choosing a final verdict. For each unsupported claim, mark the smallest unsupported phrase.",
        "",
        "| Item | Issue | A ID | A verdict | B ID | B verdict | Question |",
        "|---:|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(items, 1):
        u, v = r["review_a"], r["review_b"]
        lines.append(
            f"| {i} | {r['reason']} | {u['source_id']} | {u['label']} | {v['source_id']} | {v['label']} | {r['question']} |"
        )
    html = form(items, "resolved", "TEMP", 31, "calibration400")
    html = (
        html.replace("key='grounding-TEMP'", f"key='{task['run']}'")
        .replace("Evidence review · resolved", "Grounding adjudication")
        .replace(
            "Grounding review · Evidence study", "Calibration study · Adjudication"
        )
    )
    html = (
        html.replace("<option>Unsure</option>", "")
        .replace(
            "Use Unsure for cases needing adjudication.",
            "Resolve all cases before submitting.",
        )
        .replace("!!r.label &&", "!!r.label && r.label!=='Unsure' &&")
    )
    html = html.replace(
        "Work alone. Judge each draft against its passage, even if a question looks familiar.",
        "Read the evidence and answer. Compare both highlighted reviews below. Adopt one or mark your own decision above. Explain your choice in Notes.",
    ).replace(
        "Use a separate browser profile for each reviewer.",
        "Use Resume to load a saved export.",
    )
    html = (
        html.replace('<h1 id="question">', '<h2 id="issue"></h2><h1 id="question">')
        .replace("<footer>", '<main id="reviews"></main><footer>')
        .replace("el('jump').value=i;", "el('jump').value=i;" + DISPLAY)
    )
    html = html.replace(
        "a.download='calibration400-resolved.json';",
        "a.download=records.every(done)?'calibration400-resolved.json':'calibration400-progress.json';",
    )
    assert (
        task["run"] in html
        and "const data=" in html
        and "calibration400-progress.json" in html
    )
    for filename, text in [
        ("Adjudicator.html", html),
        ("disagreements.md", "\n".join(lines) + "\n"),
        ("pre_adjudication.json", json.dumps(stats, indent=2) + "\n"),
    ]:
        path = REPORT / filename
        if path.exists():
            if path.read_text() != text:
                raise FileExistsError(path)
        else:
            with path.open("x") as f:
                f.write(text)


if __name__ == "__main__":
    main()
