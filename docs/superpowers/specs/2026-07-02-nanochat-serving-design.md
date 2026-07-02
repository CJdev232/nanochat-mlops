# NANOCHAT Model Serving — Design

**Date:** 2026-07-02
**Scope:** First sub-project of the MLOps loop (Checkpoint → **Serving** → Monitoring → Versioning). Only Serving is in scope here; Monitoring and Versioning are separate future specs.

## Goal

Wrap `final_model.pt` from `~/Code/NANOCHAT_from_scratch_exercise` (a char-level GPT trained on Shakespeare/Hamlet-style text: vocab_size=65, 6 layers, 6 heads, d_model=384, max_seq_length=256, no rotary embeddings, no KV cache) in an HTTP service that accepts a text prompt and returns generated text.

## Non-goals (deferred to later sub-projects)

- Drift monitoring
- Checkpoint/data/environment versioning (DVC, hashing)
- Containerization / deployment beyond local `uvicorn`
- Automated tests, CI
- Generation parameters beyond `max_tokens` (e.g. temperature, top_k) — v1 only exposes `max_tokens`

## Dependency approach

`NANOCHAT_from_scratch_exercise` gets a `pyproject.toml` declaring it as an installable package named `nanochat`. `mlops-learning` installs it in editable mode: `pip install -e ~/Code/NANOCHAT_from_scratch_exercise` inside a venv. This keeps a single source of truth for `nanochat.gpt`, `nanochat.tokenizer`, `nanochat.engine` — edits to the original project are picked up immediately, and `pip freeze` captures the dependency (including `torch==2.5.1`) as part of environment versioning.

## Architecture

```
Checkpoint (final_model.pt)
        │  loaded once at startup
        ▼
  Engine (nanochat.engine.Engine)
        │  wraps GPT model + CharTokenizer
        ▼
  FastAPI app (main.py)
   ├─ POST /generate  {prompt: str, max_tokens: int=100} → {text: str}
   └─ GET  /health     → {status: str, model_loaded: bool}
```

## Components

**Model loading (startup, module-level, once):**
`torch.load("final_model.pt")` → reconstruct `GPTConfig` → build `GPT` → load `model_state_dict` → wrap with `CharTokenizer` in an `Engine`. Stored in a module-level variable, reused across all requests (loading per-request would add unacceptable latency).

**`POST /generate`:**
1. FastAPI validates the request body against a Pydantic model (`prompt: str`, `max_tokens: int = 100`) — malformed requests are rejected with 422 before reaching handler code.
2. `ids = tokenizer.encode(prompt)`.
3. Convert API-level `max_tokens` (new tokens wanted) to engine-level `max_length` (total sequence length): `max_length = len(ids) + max_tokens`.
4. **Boundary handling (implemented by Aurora, not scaffolded):** decide and implement what happens when `max_length > config.max_seq_length` (256) — reject with an error, clamp `max_tokens` down, or truncate the prompt. This is a deliberate design choice with real behavioral trade-offs, left as a hands-on exercise.
5. Call `engine.generate(prompt=prompt, max_length=max_length)`, which returns a token-id tensor (prompt + generated).
6. `tokenizer.decode(...)` back to text, return `{"text": text}`.

**`GET /health`:**
Returns whether the model is loaded. Not consumed by anything yet in this sub-project, but it's the standard hook a future orchestrator (k8s liveness probe, etc.) would poll — cheap to add now, and directly anticipates the Monitoring sub-project.

## Testing approach

Manual, via FastAPI's auto-generated `/docs` page (Swagger UI) — no automated test suite at this stage. This is a learning project; correctness is verified by eyeballing generated text, not by CI.

## Open question resolved during design

`Engine.generate()`'s `max_length` parameter is the *total* post-generation sequence length, not "number of new tokens" — this required the explicit conversion step in the component above. Caught by reading `engine.py` directly rather than assuming API shape.
