"""Fine-tune the embedding model on this data. Needs a GPU, and in its own environment:
pip install torch transformers numpy onnx onnxruntime. Run: python train.py OUTPUT_FOLDER

Teaches the model that a request and a *different* case about the same diagnosis and treatment belong together, using the
labels California's staff filed each case under. Half the requests are in a patient's words, from write_questions.py. Only cases from before 2025 are used, because evaluate.py tests on newer
ones.
"""
import json
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from evaluate import as_user_would_type
from search import DATA, DB, MODEL

STEPS, BATCH, LEARNING_RATE, TEMPERATURE = 2000, 64, 2e-5, 0.05


def groups():
    """Cases from before 2025 by (diagnosis, treatment), as (clinical request, everyday request or None, report)."""
    everyday = json.loads((DATA / "everyday_training.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(DB)
    rows = db.execute(
        "SELECT id, diagnosis, treatment_sub, request, substr(reasoning, 1, 500) FROM cases"
        " WHERE year < 2025 AND treatment_sub != 'Other'"
        # A few reports open with exactly the same text as a newer one we test on.
        " AND substr(reasoning, 1, 500) NOT IN (SELECT substr(reasoning, 1, 500) FROM cases WHERE year >= 2025)"
    ).fetchall()
    db.close()
    found = defaultdict(list)
    for i, diagnosis, treatment, request, report in rows:
        found[diagnosis, treatment].append((as_user_would_type(request), everyday.get(str(i)), report))
    return {label: cases for label, cases in found.items() if len(cases) > 1}


def batches(found, rng):
    """Each batch has one pair from each of 64 different groups, so every other report in it is a true mismatch."""
    labels = sorted(found)
    # Square root: common treatments come up more often, without crowding out rare ones.
    weights = [len(found[label]) ** 0.5 for label in labels]
    while True:
        chosen = set()
        while len(chosen) < BATCH:
            chosen.update(rng.choices(labels, weights, k=BATCH - len(chosen)))
        # Two different cases, so the model can't score by matching a request to its own report.
        requests, reports = [], []
        for label in sorted(chosen):
            in_everyday_words = [case for case in found[label] if case[1]]
            use_everyday = bool(in_everyday_words) and rng.random() < 0.5
            asker = rng.choice(in_everyday_words if use_everyday else found[label])
            requests.append(asker[1] if use_everyday else asker[0])
            reports.append(rng.choice([case for case in found[label] if case is not asker])[2])
        yield requests, reports


def encode(model, tokenizer, texts, length):
    tokens = tokenizer(texts, padding=True, truncation=True, max_length=length, return_tensors="pt").to(model.device)
    return F.normalize(model(**tokens).last_hidden_state[:, 0].float(), dim=1)


def export(model, tokenizer, folder):
    """Save the model as a 34 MB file that runs without torch or a GPU."""
    folder.mkdir(parents=True, exist_ok=True)
    names = ["input_ids", "attention_mask", "token_type_ids"]

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, *inputs):
            return self.model(**dict(zip(names, inputs))).last_hidden_state

    example = tokenizer(["one", "a longer example"], padding=True, return_tensors="pt")
    full = folder / "full.onnx"
    torch.onnx.export(
        Network().cpu().eval(), tuple(example[n] for n in names), full, input_names=names, output_names=["output"],
        dynamic_axes={n: {0: "batch", 1: "length"} for n in [*names, "output"]}, opset_version=17, dynamo=False,
    )
    # reduce_range keeps results the same on processors without newer 8-bit instructions.
    quantize_dynamic(full, folder / "model.onnx", weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    full.unlink()
    tokenizer.save_pretrained(folder)
    model.config.save_pretrained(folder)


def main(output):
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, attn_implementation="eager").cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    warmup = STEPS // 10
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, (STEPS - step) / (STEPS - warmup))
    )
    source, start, total = batches(groups(), random.Random(0)), time.time(), 0.0
    for step in range(1, STEPS + 1):
        requests, reports = next(source)
        with torch.autocast("cuda", torch.bfloat16):
            a, b = encode(model, tokenizer, requests, 96), encode(model, tokenizer, reports, 160)
        # Row i should match column i and nothing else, reading both ways.
        scores, answer = a @ b.T / TEMPERATURE, torch.arange(BATCH, device="cuda")
        loss = (F.cross_entropy(scores, answer) + F.cross_entropy(scores.T, answer)) / 2
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        total += loss.item()
        if step % 200 == 0:
            print(f"step {step}/{STEPS}, loss {total / 200:.3f}, {time.time() - start:.0f}s", flush=True)
            total = 0.0
    export(model, tokenizer, output)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
