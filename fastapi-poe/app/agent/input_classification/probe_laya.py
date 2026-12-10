"""First EXP-02 step: look at Laya's RAW answer so extract_probabilities() is written
against reality instead of guesses.

Run from the `app` directory:   python -m agent.input_classification.probe_laya
Paste the whole output back.
"""
import json
import os
import time

os.environ.setdefault("USE_TF", "0")

import laya  # noqa: E402

from .laya_classification import DEFAULT_CHECKPOINT, build_laya_question  # noqa: E402

PROMPTS = [
    "write a python function that parses nginx access logs",
    "summarize this article about solar panels for me please",
    "explain how attention works in transformers",
    "what should I cook for dinner tonight with chicken",
    "summarize this python function and explain what it does",
]

agent = laya.load(DEFAULT_CHECKPOINT)
questions = build_laya_question()
agent.predict({"body": "warm up the model first"}, questions)  # first call is not representative

for prompt in PROMPTS:
    t = time.perf_counter()
    raw = agent.predict({"body": prompt}, questions)
    ms = (time.perf_counter() - t) * 1000
    print("=" * 70)
    print(prompt)
    print(f"{ms:.1f} ms  |  python type: {type(raw).__name__}")
    print(json.dumps(raw, indent=2, default=str))