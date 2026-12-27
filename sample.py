"""Select without inspecting answers or labels."""
from hashlib import sha256
import json
from prepare import ROOT, read, Path


def main():
    sources = {r["source_id"]: r["source_info"] for r in read(ROOT / "source_info.jsonl")
               if r["task_type"] == "QA"}
    splits = {r["source_id"]: r["split"] for r in read(ROOT / "response.jsonl")
              if r["source_id"] in sources}
    used = set()
    manifest = []
    for split, role, count in [("test", "evaluation", 150), ("train", "calibration", 100)]:
        keys = [k for k in sources if splits[k] == split]
        for k in sorted(keys, key=lambda x: sha256(f"rag-v1-{x}".encode()).digest()):
            pair = tuple(" ".join(sources[k][field].lower().split()) for field in ("question","passages"))
            if pair in used:
                continue
            used.add(pair)
            manifest.append(dict(source_id=k, split=split, role=role))
            count -= 1
            if not count:
                break
        if count:
            raise ValueError(f"Insufficient unique {role} pairs")
    Path("reports/shift_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
