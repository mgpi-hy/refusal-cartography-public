from __future__ import annotations

import re
import tempfile
import sys
import types
import importlib.metadata
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "refusal_cartography_followup_colab_v2.py"
text = SOURCE.read_text()
cell2 = text[text.index("# Cell 2:"):text.index("# Cell 3:")]
tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name)
cell2 = cell2.replace('Path("/content/drive/MyDrive/refusal_cartography")', f'Path({str(root / "drive")!r})')
cell2 = cell2.replace('Path("/content")', f'Path({str(root / "content")!r})')

class FakeCuda:
    @staticmethod
    def is_available(): return True
    @staticmethod
    def manual_seed_all(seed): return None
    @staticmethod
    def get_device_name(index): return "Mock L4"
    @staticmethod
    def get_device_properties(index): return types.SimpleNamespace(total_memory=24_000_000_000)
    @staticmethod
    def memory_allocated(): return 0
    @staticmethod
    def memory_reserved(): return 0

fake_torch = types.ModuleType("torch")
fake_torch.__version__ = "mock"
fake_torch.version = types.SimpleNamespace(cuda="mock")
fake_torch.cuda = FakeCuda()
fake_torch.manual_seed = lambda seed: None
fake_torch.Tensor = type("Tensor", (), {})  # scipy array_api_compat probes torch.Tensor on any sys.modules["torch"]
sys.modules["torch"] = fake_torch

google = types.ModuleType("google")
colab = types.ModuleType("google.colab")
class FakeDrive:
    @staticmethod
    def mount(*args, **kwargs):
        raise RuntimeError("credential propagation was unsuccessful")
colab.drive = FakeDrive
google.colab = colab
sys.modules["google"] = google
sys.modules["google.colab"] = colab

real_version = importlib.metadata.version
def safe_mock_version(name):
    try:
        return real_version(name)
    except importlib.metadata.PackageNotFoundError:
        return "mock-not-installed"
importlib.metadata.version = safe_mock_version

g = {"__name__": "__mock_cell2__"}
exec(compile(cell2, "cell2", "exec"), g)
assert g["MODEL_ID"] == "meta-llama/Llama-3.1-8B-Instruct"
assert g["STORAGE_MODE"] == "ephemeral_content"
assert g["OUT_DIR"].parent == root / "content"
assert g["CONFIG"]["drive_mount_error"]
print({"mock_cell2": "PASS", "storage_mode": g["STORAGE_MODE"], "model_id": g["MODEL_ID"]})
