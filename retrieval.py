"""Index only the evidence from RAGTruth QA train. No labels or answers."""

import json
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from pathlib import Path
import re
from prepare import read

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
CACHE = Path("data/live_index.npz")


def corpus():
    unique = {}
    for row in read(Path("data/train.jsonl")):
        for n, passage in enumerate(re.split(r"passage [123]:", row["context"])[1:], 1):
            passage = passage.strip()
            if passage:
                unique.setdefault(passage, f'{row["source_id"]}.{n}')
    return list(unique.items())


class Search:
    def __init__(self, rebuild=False):
        import numpy as np
        from sentence_transformers import SentenceTransformer
        from huggingface_hub import snapshot_download

        self.docs = corpus()
        signature = json.dumps([REVISION, self.docs])
        self.encoder = SentenceTransformer(
            snapshot_download(
                ENCODER,
                revision=REVISION,
                allow_patterns=["*.json", "model.safetensors", "vocab.txt"],
                local_files_only=True,
            ),
            device="cpu",
        )
        vectors = None
        if CACHE.exists() and not rebuild:
            with np.load(CACHE, allow_pickle=False) as cached:
                if cached["signature"].item() == signature:
                    vectors = cached["vectors"]
        if vectors is None:
            vectors = self.encoder.encode(
                [text for text, _ in self.docs],
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )
            tmp = CACHE.with_suffix(".tmp.npz")
            np.savez(tmp, signature=signature, vectors=vectors)
            tmp.replace(CACHE)
        import faiss

        faiss.omp_set_num_threads(1)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def find(self, question):
        query = self.encoder.encode([question], normalize_embeddings=True)
        scores, ids = self.index.search(query, 3)
        return [
            dict(text=self.docs[i][0], source=self.docs[i][1], similarity=float(s))
            for s, i in zip(scores[0], ids[0])
            if i >= 0
        ]


if __name__ == "__main__":
    search = Search(True)
    print(len(search.docs), search.find("How do ocean waves work?")[0])
