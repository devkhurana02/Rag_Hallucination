"""Audit raw generations, then produce two counterbalanced, independent review forms."""

import json
from statistics import median
from collections import Counter
from pathlib import Path
from hashlib import sha256
from verbosity_generate import ROOT, MODELS, LENGTHS, prompt, digest

OUT = Path("reports/verbosity")


def save(path, obj):
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Existing dataset differs at {path}")
    path.write_text(text)


def audit(rows, root=ROOT, size=32):
    sources = {r["id"]: r for r in rows}
    if len(sources) != size or len(rows) != size:
        raise ValueError("Unexpected number of unique questions")
    if size == 32 and len({r["article"] for r in rows}) != 32:
        raise ValueError("Expected 32 distinct articles")
    records = {}
    for name, (model, revision) in MODELS.items():
        folder = root / name
        config = json.loads((folder / "config.json").read_text())
        jobs = [(r, style, prompt(r, style)) for style in LENGTHS for r in rows]
        if (
            config["model"],
            config["revision"],
            config["max_tokens"],
            config["temperature"],
            config["prompts"],
        ) != (model, revision, 256, 0, digest(json.dumps(jobs))):
            raise ValueError("Unexpected configuration")
        batch = [
            item
            for f in sorted(folder.glob("batch_*.json"))
            for item in json.loads(f.read_text())
        ]
        for (source, style, text), item in zip(jobs, batch, strict=True):
            if (
                item["model"],
                item["style"],
                item["id"],
                item["prompt_hash"],
                item["evidence_hash"],
            ) != (name, style, source["id"], digest(text), digest(source["context"])):
                raise ValueError("Prompt or source mismatch")
            if not item["response"].strip() or "<think>" in item["response"]:
                raise ValueError("Empty or unfiltered generation")
            key = (source["id"], name, style)
            records[key] = dict(
                item,
                words=len(item["response"].split()),
                response_hash=digest(item["response"]),
            )
    return records


def summarize(records):
    summary = {}
    for name in MODELS:
        groups = {}
        for style, (low, high) in zip(LENGTHS, [(10, 25), (70, 100)], strict=True):
            rr = [
                r
                for r in records.values()
                if r["model"] == name and r["style"] == style
            ]
            words = [r["words"] for r in rr]
            groups[style] = dict(
                n=len(rr),
                median_words=median(words),
                minimum=min(words),
                maximum=max(words),
                inside_range=sum(low <= n <= high for n in words),
                at_limit=sum(r["at_limit"] for r in rr),
                exact_declines=sum(
                    r["response"].strip().casefold()
                    == "unable to answer based on given passages."
                    for r in rr
                ),
            )
        pairs = [
            (r, records[r["id"], name, "detailed"])
            for r in records.values()
            if r["model"] == name and r["style"] == "short"
        ]
        groups["detailed_longer"] = sum(s["words"] < d["words"] for s, d in pairs)
        groups["same_text"] = sum(s["response"] == d["response"] for s, d in pairs)
        summary[name] = groups
    overlap = {}
    for style in LENGTHS:
        ratios = []
        for key in sorted({k[0] for k in records}):
            counts = [records[key, name, style]["words"] for name in MODELS]
            ratios.append(max(counts) / min(counts))
        overlap[style] = dict(
            median_ratio=median(ratios),
            within_125=sum(r <= 1.25 for r in ratios),
            within_150=sum(r <= 1.5 for r in ratios),
        )
    summary["same_question_length_overlap"] = overlap
    return summary


def form(data, slot, key, size=32, prefix="review"):
    template = Path("review.template.html").read_text()
    template = template.replace("RAGTruth", "Evidence study").replace(
        "<h1>Grounding review</h1>", f"<h1>Evidence review · {slot}</h1>"
    )
    template = template.replace("grounding-review.json", f"{prefix}-{slot}.json")
    template = template.replace(
        "Source '+d.source_id",
        f"Block '+(1+Math.floor(i/{size}))+' of 4 · Item '+d.source_id",
    )
    template = template.replace(
        '<p id="warning">',
        f"""<small>Work alone. Judge each draft against its passage, even if a question looks familiar. Export after each {size}-item block.</small>
<p id="warning">""",
    )
    template = template.replace(
        "<script>",
        """<footer><p><small>Questions and passages selected and reordered from Rajpurkar et al., <a href="https://rajpurkar.github.io/SQuAD-explorer/">SQuAD v1.1</a>, based on Wikipedia, under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. Answers generated for this experiment.</small></p></footer>
<script>""",
    )
    template = template.replace(
        "el('add').onclick",
        "el('add').onmousedown=e=>e.preventDefault();\nel('add').onclick",
    )
    template = template.replace(
        '<span id="progress">',
        '<label>Resume <input id="resume" type="file" accept=".json" style="width:130px"></label><span id="progress">',
    )
    template = template.replace(
        "</script>", Path("verbosity_restore.js").read_text() + "\n</script>"
    )
    return template.replace("RUN_HASH", key).replace(
        "REVIEW_DATA", json.dumps(data).replace("<", "\\u003c")
    )


def package(root=ROOT, out=OUT, size=32, prefix="review", archive=ROOT / "dev-v1.1.json"):
    rows = json.loads((root / "sources.json").read_text())
    records = audit(rows, root, size)
    stats = summarize(records)
    save(root / "responses.json", list(records.values()))
    sources = {r["id"]: r for r in rows}
    keymap = {}
    arms = [(m, v) for m in MODELS for v in LENGTHS]
    for slot in ("A", "B"):
        order = sorted(sources, key=lambda s: digest("order/" + slot + s))
        # Random phase per source is balanced, reversed for the second reviewer.
        phase = {
            s: i % 4
            for i, s in enumerate(sorted(sources, key=lambda s: digest("phase/" + s)))
        }
        items = []
        keys = {}
        for block in range(4):
            counter = Counter()
            for source in order:
                model, style = arms[
                    (phase[source] + (block if slot == "A" else 3 - block)) % 4
                ]
                counter[model, style] += 1
                source_row = sources[source]
                r = records[source, model, style]
                alias = digest(
                    "pilot1/" + slot + "/" + source + "/" + model + "/" + style
                )[:12]
                keys[alias] = [source, model, style]
                items.append(
                    dict(
                        source_id=alias,
                        question=source_row["question"],
                        context=source_row["context"],
                        response=r["response"],
                    )
                )
            assert sorted(counter.values()) == [size // 4] * 4
        assert len(keys) == len(items) == size * 4 and set(map(tuple, keys.values())) == set(
            records
        )
        key = digest(json.dumps(items))
        keymap[slot] = dict(run="grounding-" + key, keys=keys)
        html = form(items, slot, key, size, prefix)
        assert (
            json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])[0] == items
        )
        (out / f"Reviewer_{slot}.html").write_text(html)
    save(root / "private_key.json", keymap)
    save(
        out / "generation_summary.json",
        dict(
            stats=stats,
            source_archive=sha256(archive.read_bytes()).hexdigest(),
            source_manifest=sha256((root / "sources.json").read_bytes()).hexdigest(),
            max_prior_question_similarity=max(
                r["max_question_similarity"] for r in rows
            ),
            max_prior_evidence_similarity=max(
                r["max_context_similarity"] for r in rows
            ),
            models=MODELS,
            answers=sha256((root / "responses.json").read_bytes()).hexdigest(),
        ),
    )
    print(stats)


if __name__ == "__main__":
    package()
