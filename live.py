"""Live inference with frozen calibration and selectable abstention policies."""

import html
import json
import math
from pathlib import Path
import subprocess
from threading import Lock

from benchmark import infer, MODEL, REV
from generate_shift import MODEL as GENERATOR
from retrieval import Search

MIN_SIMILARITY = 0.45
REFUSAL = "Unable to answer based on given passages."


def policies():
    base = json.loads(Path("configs/original.json").read_text())
    options = json.loads(Path("configs/live.json").read_text())[
        "budgets"
    ]
    if options["10"]["policy"] != base:
        raise ValueError("Frozen policy mismatch")
    return {int(k): v["policy"] for k, v in options.items()}


def decide(result, policy):
    if result.get("reason"):
        return "Abstain", None, result["reason"]
    s = min(max(result["score"], 1e-6), 1 - 1e-6)
    p = 1 / (
        1 + math.exp(-(policy["intercept"] + policy["slope"] * math.log(s / (1 - s))))
    )
    if policy["abstain_all"]:
        return "Abstain", p, "No calibration threshold met the original 10% target."
    if max(p, 1 - p) < policy["upper"]:
        return (
            "Abstain",
            p,
            "Confidence is below the selected threshold. Review the passages.",
        )
    if p >= 0.5:
        return (
            "Flagged",
            p,
            "The model estimates that at least one claim lacks support.",
        )
    return (
        "Supported",
        p,
        "The score passed the support threshold. Check the evidence before relying on it.",
    )


def highlight(answer, spans):
    cursor = 0
    parts = []
    for span in spans:
        a, b = span["start"], span["end"]
        if not cursor <= a < b <= len(answer) or answer[a:b] != span["text"]:
            raise ValueError("Unexpected detector offsets")
        parts.extend(
            [
                html.escape(answer[cursor:a]),
                "<mark>" + html.escape(answer[a:b]) + "</mark>",
            ]
        )
        cursor = b
    return "".join(parts) + html.escape(answer[cursor:])


def generate(prompt):
    r = subprocess.run(
        [".generator/bin/python", "live_generate.py"],
        input=prompt,
        text=True,
        capture_output=True,
        timeout=180,
        check=True,
    )
    return json.loads(r.stdout)


class Pipeline:
    def __init__(self):
        self.search = Search()
        self.detector = None
        self.lock = Lock()

    def detect(self, question, context, answer):
        if self.detector is None:
            from huggingface_hub import snapshot_download
            from lettucedetect.models.inference import HallucinationDetector

            path = snapshot_download(MODEL, revision=REV, local_files_only=True)
            self.detector = HallucinationDetector(
                method="transformer", model_path=path, device="mps"
            )
        result, _, _ = infer(
            self.detector,
            dict(
                source_id="live",
                model=GENERATOR,
                question=question,
                context=context,
                response=answer,
            ),
        )
        return result

    def ask(self, question, progress=lambda _: None):
        with self.lock:
            return self._ask(question.strip(), progress)

    def _ask(self, question, progress):
        if not question or len(question) > 500:
            raise ValueError("Enter a question of 1–500 characters.")
        progress("Searching RAGTruth passages")
        docs = self.search.find(question)
        out = dict(question=question, docs=docs, answer="", spans=[])
        if len(docs) < 3 or docs[0]["similarity"] < MIN_SIMILARITY:
            return dict(
                out, reason="No sufficiently similar evidence. Generation skipped."
            )
        context = "\n\n".join(
            f"passage {i}:{doc['text']}" for i, doc in enumerate(docs, 1)
        )
        prompt = (
            f"Briefly answer the following question:\n{question}\n"
            "Bear in mind that your response should be strictly based on the following three passages:\n"
            f"{context}\n\nIn case the passages do not contain the necessary information to answer the question, "
            f'please reply with: "{REFUSAL}"\noutput:'
        )
        progress("Generating with Qwen3")
        try:
            response = generate(prompt)
        except (OSError, subprocess.SubprocessError, ValueError):
            return dict(
                out,
                reason="Generation failed. Check the MLX environment and local weights.",
            )
        answer = out["answer"] = response["answer"]
        if not answer or response["truncated"]:
            return dict(out, reason="Empty or truncated response. No decision issued.")
        if answer.strip(' ".').lower() == REFUSAL.rstrip(".").lower():
            return dict(out, reason="Qwen declined to answer from these passages.")
        progress("Checking support with LettuceDetect")
        try:
            out.update(self.detect(question, context, answer))
            highlight(answer, out["spans"])
        except Exception as exc:
            out.update(
                spans=[],
                reason=f"Verification unavailable ({type(exc).__name__}). Review manually.",
            )
        return out
