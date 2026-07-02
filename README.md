# nanochat-mlops

A small, real MLOps exercise: taking a trained model out of a notebook-shaped project and into a served, versioned system.

This wraps [`final_model.pt`](https://github.com/CJdev232/NANOCHAT_from_scratch_exercise) — a char-level GPT (6 layers, `d_model=384`, `vocab_size=65`, trained on Shakespeare/Hamlet-style text) from a separate from-scratch nanochat reimplementation — in a FastAPI service, with the model artifact pinned and hash-verified rather than referenced by a bare path.

## Why this exists

Training a model that works in a notebook and running it in production are different problems. This project works through three of the gaps between them, one at a time:

1. **Serving** — a trained model has to become a long-running process with an HTTP interface, not a script you re-run per request.
2. **Versioning** — "the code runs" isn't the same guarantee as "the code runs *the same way twice*." Training is non-deterministic (weight init, data shuffling, GPU float behavior) and environment-dependent (library version changes alter default behavior), so the model artifact itself needs to be pinned and verified, not just referenced by path.
3. **Monitoring** (not yet built) — a served model's accuracy silently degrades as real input drifts from what it was trained on, with no code change and no crash.

## What's implemented

### Serving — `main.py`, `model.py`

- `GET /health` — liveness check
- `POST /generate` — `{prompt: str, max_tokens: int, on_overflow: "reject"|"clamp"|"truncate"}` → `{text: str}`
  - The model's `max_seq_length` (256) is a hard structural limit — position embeddings only go up to that length. `on_overflow` controls what happens when `prompt_len + max_tokens` would exceed it: reject the request (400), shrink `max_tokens` to fit, or truncate the prompt from the front and keep the end (more relevant context for a continuation model).
  - The length threshold itself is configurable via `MAX_GENERATION_LENGTH`, but capped at the model's real `max_seq_length` — a config value can tighten a hard limit, never loosen it.

### Versioning — `pin_checkpoint.py`, `checkpoint_pin.json`

- `pin_checkpoint.py` computes the checkpoint's SHA256 and records it alongside the `torch` version and a timestamp in `checkpoint_pin.json`.
- On startup, `model.py` recomputes the hash and compares it against the pin **before** loading anything:
  - Hash mismatch (the file changed) → hard fail. A production service should never silently serve an unvalidated model.
  - `torch` version mismatch → warn only, don't block. Verified empirically in this project that a `torch` 2.5.1 → 2.12.1 jump didn't break `load_state_dict` for this model — hard-failing on every environment drift would be stricter than the actual risk warrants.

### Dependency management

The model code (`gpt.py`, `tokenizer.py`) lives in a separate repository and is pulled in as an editable pip install rather than copied, so bug fixes there propagate automatically. The packaging change needed to make that repo installable was made in an isolated git worktree + branch, not on that project's `main` — it has its own unrelated in-progress work that shouldn't be disturbed.

## Not yet built

**Monitoring / drift detection.** The architecture anticipates it (`/health` exists partly for this reason — the standard hook an orchestrator polls), but nothing tracks input distribution or output quality over time yet.

**`clamp`/`truncate` beyond a single request.** Both overflow policies are implemented and tested, including their own unsatisfiable edge cases (e.g. `max_tokens` alone already exceeding the limit).

## Running it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install fastapi uvicorn
pip install -e /path/to/nanochat  # see note below
python pin_checkpoint.py          # generates checkpoint_pin.json
uvicorn main:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "To be or not to", "max_tokens": 50}'
```

**Note:** `model.py`'s `CHECKPOINT_PATH` currently points at an absolute local path to the source project's checkpoint file, and `requirements.txt`'s `nanochat` dependency resolves to a private repository (`CJdev232/NANOCHAT_from_scratch_exercise`, `mlops-packaging` branch). Neither is fetchable by anyone outside this project's author — this repo documents a working system, but isn't yet a `pip install`-and-go reproduction for external readers.

## Design history

Full design rationale, the implementation plan, and the deliberate scope decisions at each stage are in [`docs/superpowers/specs/`](docs/superpowers/specs/) and [`docs/superpowers/plans/`](docs/superpowers/plans/).
