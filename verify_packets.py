"""Offline audit of blinded display fields and counterbalancing, without annotations."""

import json, subprocess
from verbosity_package import OUT, ROOT, digest
from collections import Counter


def verify(root=ROOT, out=OUT, size=32):
    total = size * 4
    src = {r["id"]: r for r in json.loads((root / "sources.json").read_text())}
    data = {
        (r["id"], r["model"], r["style"]): r
        for r in json.loads((root / "responses.json").read_text())
    }
    mapping = json.loads((root / "private_key.json").read_text())
    all_ids = set()
    packets = []
    for slot in "AB":
        html = (out / f"Reviewer_{slot}.html").read_text()
        js = html.split("<script>")[1].split("</script>")[0]
        subprocess.run(["node", "--check"], input=js, text=True, check=True)
        rows = json.JSONDecoder().raw_decode(js.split("const data=", 1)[1])[0]
        key = mapping[slot]
        assert key["run"] in js and key["run"] == "grounding-" + digest(
            json.dumps(rows)
        )
        assert len(rows) == total
        sequence = []
        for row in rows:
            assert set(row) == {"source_id", "question", "context", "response"}
            alias = row["source_id"]
            assert alias not in all_ids
            all_ids.add(alias)
            triple = tuple(key["keys"][alias])
            sequence.append(triple)
            assert all(row[k] == src[triple[0]][k] for k in ("question", "context"))
            assert row["response"] == data[triple]["response"]
        assert len(set(sequence)) == len(data) == total and set(sequence) == set(data)
        for i in range(0, total, size):
            block = sequence[i : i + size]
            assert len({x[0] for x in block}) == size
            assert set(Counter(x[1:] for x in block).values()) == {size // 4}
        packets.append(sequence)
    assert all(
        packets[0].index(item) // size + packets[1].index(item) // size == 3
        for item in data
    )
    print(
        f"Verified {2*total} display records against {total} unique outputs, distinct aliases and reversed blocks."
    )


if __name__ == "__main__":
    verify()
