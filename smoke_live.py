import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from live import Pipeline, decide, policies
from pathlib import Path
import json


def main():
    engine = Pipeline()
    print(len(engine.search.docs), flush=True)
    results = []
    for question in [
        "How do ocean waves work?",
        "What is solar power used for?",
        "How do patterned rollers work?",
        "zxqv9871 fzzqxv921",
    ]:
        result = engine.ask(question, lambda stage: print(stage, flush=True))
        print(
            question,
            result["answer"],
            result.get("reason"),
            result.get("score"),
            flush=True,
        )
        result["policies"] = {k: decide(result, p) for k, p in policies().items()}
        results.append(result)
    assert all("score" in r for r in results[:2]) and all(
        not r["answer"] for r in results[2:]
    )
    probe = engine.detect(
        "When was the museum founded?",
        "The museum was founded in 2015.",
        "The museum was founded in 2018.",
    )
    from live import highlight

    marked = highlight("The museum was founded in 2018.", probe["spans"])
    print(marked, flush=True)
    assert "<mark>" in marked
    assert any("score" in r for r in results)
    assert all(
        "failed" not in r.get("reason", "") and "unavailable" not in r.get("reason", "")
        for r in results
    )
    Path("reports/live_smoke.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
