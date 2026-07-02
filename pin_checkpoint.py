import hashlib
import json
import os
import time

import torch

from model import CHECKPOINT_PATH

PIN_PATH = os.path.join(os.path.dirname(__file__), "checkpoint_pin.json")


def compute_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sha256 = compute_sha256(CHECKPOINT_PATH)
    pin = {
        "path": CHECKPOINT_PATH,
        "sha256": sha256,
        "size_bytes": os.path.getsize(CHECKPOINT_PATH),
        "torch_version": torch.__version__,
        "pinned_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(PIN_PATH, "w") as f:
        json.dump(pin, f, indent=2)
        f.write("\n")
    print(f"Pinned {CHECKPOINT_PATH}")
    print(f"  sha256={sha256}")
    print(f"  torch_version={torch.__version__}")
    print(f"  -> {PIN_PATH}")


if __name__ == "__main__":
    main()
