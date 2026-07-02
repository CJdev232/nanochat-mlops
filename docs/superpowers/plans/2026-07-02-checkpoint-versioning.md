# Checkpoint Versioning — Plan (v1)

**Decisions locked 2026-07-02, executed autonomously while Aurora stepped away.**

**Scope:** Only `final_model.pt` (the checkpoint actually used by Serving) — not the full 20+ file `checkpoints/` directory. Directly closes the gap flagged in `model.py`'s existing comment ("no hash, no version tag").

**Behavior on mismatch:**
- **File hash mismatch** (checkpoint bytes changed since pinned) → hard fail, refuse to start the server. A production deployment should never silently serve an unvalidated model.
- **Environment mismatch** (torch version differs from what was recorded at pin time) → warn only, don't block. Justification: this session already empirically observed torch 2.5.1→2.12.1 drift not breaking `load_state_dict`/inference (see `project_mlops_learning_arc.md` memory) — hard-failing on every torch patch bump would be too strict for what's actually, empirically, a soft risk.

**Files:**
- `pin_checkpoint.py` (new) — standalone script; computes SHA256 of `final_model.pt`, writes `checkpoint_pin.json` with `{path, sha256, size_bytes, torch_version, pinned_at}`.
- `checkpoint_pin.json` (new, generated + committed) — the version record itself.
- `model.py` (modify) — `load_model()` calls a new `_verify_pin()` before `torch.load()`: recomputes the file's SHA256, compares against `checkpoint_pin.json`, raises `RuntimeError` on hash mismatch, `warnings.warn` on torch version mismatch.

**Verification plan:**
1. Run `pin_checkpoint.py`, confirm `checkpoint_pin.json` is created with a real hash.
2. Restart the server, confirm normal startup still succeeds (`/health` OK).
3. Deliberately corrupt the pinned hash value, restart, confirm the server refuses to start with a clear error — then restore the correct value.
4. Commit.
