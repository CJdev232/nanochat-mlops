import hashlib
import json
import os
import warnings

import torch
from nanochat.gpt import GPTModel

CHECKPOINT_PATH = "/Users/neo/Code/NANOCHAT_from_scratch_exercise/checkpoints/final_model.pt"
PIN_PATH = os.path.join(os.path.dirname(__file__), "checkpoint_pin.json")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_pin():
    """Refuse to load a checkpoint whose bytes don't match what was pinned.
    Warn (don't block) on torch version drift — observed empirically this session
    to not break inference, unlike a changed checkpoint file."""
    if not os.path.exists(PIN_PATH):
        warnings.warn(f"No checkpoint pin found at {PIN_PATH} — run pin_checkpoint.py to create one.")
        return

    with open(PIN_PATH) as f:
        pin = json.load(f)

    actual_sha256 = _sha256(CHECKPOINT_PATH)
    if actual_sha256 != pin["sha256"]:
        raise RuntimeError(
            f"Checkpoint hash mismatch: {CHECKPOINT_PATH} has changed since it was pinned.\n"
            f"  pinned: {pin['sha256']}\n"
            f"  actual: {actual_sha256}\n"
            f"Re-run pin_checkpoint.py if this change is intentional."
        )

    if torch.__version__ != pin["torch_version"]:
        warnings.warn(
            f"torch version drift: checkpoint was pinned under torch=={pin['torch_version']}, "
            f"currently running torch=={torch.__version__}. Model behavior may differ from "
            f"what was validated at pin time."
        )


def load_model():
    _verify_pin()
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    tokenizer = checkpoint["tokenizer"]
    return model, tokenizer, config
