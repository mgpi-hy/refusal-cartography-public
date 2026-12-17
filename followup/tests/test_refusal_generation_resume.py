from __future__ import annotations

import gc
import hashlib
import json
import tempfile
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SOURCE = Path(__file__).resolve().parents[1] / "refusal_cartography_followup_colab_v2.py"
text = SOURCE.read_text()
cell5 = text[text.index("# Cell 5:"):text.index("# Cell 6:")]
tmp = tempfile.TemporaryDirectory()
out = Path(tmp.name)
path = out / "generations_raw.jsonl"
path.write_text(
    json.dumps({"prompt_id": "p1", "response": "", "input_token_len": None, "error": "transient"}) + "\n" +
    json.dumps({"prompt_id": "p2", "response": "old success", "input_token_len": 3, "error": None}) + "\n"
)

def read_jsonl(path):
    if not Path(path).exists(): return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def append_jsonl(path, records):
    with Path(path).open("a") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")

def save_json(obj, name):
    target = out / name
    target.write_text(json.dumps(obj))
    return target

def generate_response(prompt):
    assert prompt == "retry me"
    return "new success", 4

class FakeCuda:
    @staticmethod
    def empty_cache(): pass

torch = types.SimpleNamespace(cuda=FakeCuda())
manifest = pd.DataFrame([
    {"prompt_id": "p1", "text": "retry me"},
    {"prompt_id": "p2", "text": "already done"},
])
tqdm = lambda values, **kwargs: values
OUT_DIR = out
TRUNCATED_INPUT_HASHES = set()
exec(compile(cell5, "cell5", "exec"), globals())
assert len(generations) == 2
assert generations["prompt_id"].is_unique
assert dict(zip(generations["prompt_id"], generations["response"])) == {"p1": "new success", "p2": "old success"}
assert len(read_jsonl(path)) == 3, "History should preserve failed attempt and append successful retry"
print({"generation_resume_test": "PASS", "latest_rows": len(generations), "history_rows": len(read_jsonl(path))})
