# NANOCHAT Model Serving — Implementation Plan

> **Execution mode:** Inline, interactive, in the current session — not subagent-driven. This is a personal learning project (see [[project_mlops_learning_arc]] memory); the point is for Aurora to write Task 5 herself with live explanation, not to hand it to a context-free subagent. No automated tests per the approved design spec (`docs/superpowers/specs/2026-07-02-nanochat-serving-design.md`) — verification is manual, via curl / FastAPI's `/docs` page.

**Goal:** Wrap `final_model.pt` (a trained char-level GPT from `~/Code/NANOCHAT_from_scratch_exercise`) in a FastAPI service with `POST /generate` and `GET /health`.

**Architecture:** `nanochat` (the model code in the other project) becomes an editable-installed package. `mlops-learning` has its own venv, a `model.py` that loads the checkpoint into a `GPTModel` + `CharTokenizer`, and a `main.py` FastAPI app that calls `model.generate(input_ids, max_new_tokens=...)` directly (not the incomplete `Engine` wrapper — see design deviation note below).

**Tech stack:** Python 3.12, PyTorch 2.5.1, FastAPI, uvicorn.

**Deviation from the approved design doc:** The design doc said to go through `nanochat.engine.Engine.generate(max_length=...)`. Reading `gpt.py` during planning found `GPTModel.generate(input_ids, max_new_tokens=..., temperature=..., top_k=..., use_cache=True)` is the complete, working implementation (`Engine.generate` is an unfinished prototype — empty `top_k` branch, comments admitting uncertainty). Using `GPTModel.generate` directly is simpler (no `max_length` conversion needed — `max_new_tokens` is already the right unit) and more correct. The `POST /generate` API contract is unchanged.

---

### Task 1: Package `nanochat` as an installable package

**Files:**
- Create: `~/Code/NANOCHAT_from_scratch_exercise/pyproject.toml`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "nanochat"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.5",
    "tiktoken",
]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
packages = ["nanochat"]
```

- [ ] **Step 2: Commit it in the NANOCHAT project**

```bash
cd ~/Code/NANOCHAT_from_scratch_exercise
git add pyproject.toml
git commit -m "Add pyproject.toml so nanochat can be pip-installed (editable) by other projects"
```

---

### Task 2: Set up the `mlops-learning` venv and install dependencies

**Files:**
- Create: `requirements.txt` (generated, not hand-written)
- Create: `.gitignore`

- [ ] **Step 1: Create the venv**

```bash
cd /Users/neo/Code/Practice/mlops-learning
python3 -m venv .venv
source .venv/bin/activate
```

- [ ] **Step 2: Install dependencies**

```bash
pip install fastapi uvicorn
pip install -e ~/Code/NANOCHAT_from_scratch_exercise
```

- [ ] **Step 3: Verify the import works**

```bash
python -c "from nanochat.gpt import GPTModel, GPTConfig; from nanochat.tokenizer import CharTokenizer; print('ok')"
```
Expected: `ok` (this is the payoff of Task 1 — editable install makes `nanochat` importable from anywhere in this venv).

- [ ] **Step 4: Freeze the environment**

```bash
pip freeze > requirements.txt
```
This is environment versioning in practice — the exact library versions this service was built against are now captured in git.

- [ ] **Step 5: `.gitignore` and commit**

```
.venv/
__pycache__/
*.pyc
```

```bash
git add requirements.txt .gitignore
git commit -m "Set up venv, install FastAPI + editable nanochat, freeze requirements"
```

---

### Task 3: `model.py` — load the checkpoint

**Files:**
- Create: `model.py`

- [ ] **Step 1: Write `model.py`**

```python
import torch
from nanochat.gpt import GPTModel

CHECKPOINT_PATH = "/Users/neo/Code/NANOCHAT_from_scratch_exercise/checkpoints/final_model.pt"
# Points directly at another project's checkpoint by absolute path — no hash, no version tag.
# This is exactly the reproducibility gap the future Versioning sub-project will close.


def load_model():
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = GPTModel(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    tokenizer = checkpoint["tokenizer"]
    return model, tokenizer, config
```

`weights_only=False` is required here: the checkpoint dict contains a live `CharTokenizer` object and a `GPTConfig` dataclass, not just tensors — PyTorch 2.5's default `weights_only=True` would refuse to unpickle them.

- [ ] **Step 2: Manual smoke test**

```bash
python -c "
from model import load_model
model, tokenizer, config = load_model()
print('vocab_size:', tokenizer.vocab_size)
print('max_seq_length:', config.max_seq_length)
"
```
Expected: `vocab_size: 65` and `max_seq_length: 256` — confirms the checkpoint loads and matches what we saw when inspecting it earlier.

- [ ] **Step 3: Commit**

```bash
git add model.py
git commit -m "Add model.py to load the NANOCHAT checkpoint into a GPTModel + CharTokenizer"
```

---

### Task 4: `main.py` — FastAPI app (`/health` + `/generate` scaffold)

**Files:**
- Create: `main.py`

- [ ] **Step 1: Write `main.py`**

```python
import torch
from fastapi import FastAPI
from pydantic import BaseModel

from model import load_model

app = FastAPI()
model, tokenizer, config = load_model()


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100


class GenerateResponse(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    prompt_ids = tokenizer.encode(req.prompt)
    prompt_len = len(prompt_ids)
    max_tokens = req.max_tokens

    # TODO(Human): boundary handling
    #
    # config.max_seq_length is 256. Position embeddings are nn.Embedding(max_seq_length, d_model) —
    # a position index >= max_seq_length raises an out-of-range error. So prompt_len + max_tokens
    # must not exceed config.max_seq_length, or generation will crash mid-request.
    #
    # Pick ONE behavior and implement it here (5-10 lines):
    #   (a) reject:  if prompt_len + max_tokens > config.max_seq_length: raise
    #                fastapi.HTTPException(status_code=400, detail="...")
    #   (b) clamp:   max_tokens = min(max_tokens, config.max_seq_length - prompt_len)
    #                (and reject only if prompt_len alone already exceeds max_seq_length)
    #   (c) truncate: keep only the last N prompt tokens so N + max_tokens <= max_seq_length
    #
    # There's no single "correct" answer — each has different UX. Write your choice below,
    # then we'll test it with a request that deliberately exceeds the limit.

    input_ids = torch.tensor(prompt_ids).unsqueeze(0)
    output_ids = model.generate(input_ids, max_new_tokens=max_tokens, temperature=1.0)
    text = tokenizer.decode(output_ids[0].tolist())
    return {"text": text}
```

- [ ] **Step 2: Confirm it starts (will 500 on /generate until Task 5 is done — that's expected)**

```bash
uvicorn main:app --reload
```
Expected: server starts on `http://127.0.0.1:8000`, no import errors. Visit `http://127.0.0.1:8000/docs` in a browser — the Swagger UI should show both endpoints.

- [ ] **Step 3: Test `/health`**

```bash
curl http://127.0.0.1:8000/health
```
Expected: `{"status":"ok","model_loaded":true}`

- [ ] **Step 4: Commit the scaffold (with the TODO still open)**

```bash
git add main.py
git commit -m "Add FastAPI app with /health and /generate scaffold (boundary handling left as TODO)"
```

---

### Task 5: Implement boundary handling (Aurora writes this)

**Files:**
- Modify: `main.py` (the `TODO(Human)` block from Task 4)

- [ ] **Step 1: Pick one of (a)/(b)/(c) above and write the 5-10 lines**

No code provided here — this is the hands-on part. Ask if you want to talk through the trade-offs before writing it (e.g. "reject" is honest but breaks the user's request; "clamp" is forgiving but silently changes what they asked for; "truncate" preserves output length but may cut off context the prompt needed).

- [ ] **Step 2: Restart the server and test the normal case**

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "To be or not to", "max_tokens": 50}'
```
Expected: `{"text": "To be or not to ..."}` with generated characters continuing the prompt.

- [ ] **Step 3: Test the boundary case**

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "To be or not to", "max_tokens": 1000}'
```
Expected: whatever behavior you chose in Step 1 (400 error, clamped output, or truncated-prompt output) — NOT a 500 crash from an out-of-range position embedding index.

- [ ] **Step 4: Commit**

```bash
git add main.py
git commit -m "Implement boundary handling for prompt_len + max_tokens > max_seq_length"
```

---

## Self-review

**Spec coverage:** `/generate` ✓ (Task 4-5), `/health` ✓ (Task 4), model loaded once at startup ✓ (Task 3, called at module level in Task 4), `pip install -e` dependency approach ✓ (Task 1-2), environment versioning via `pip freeze` ✓ (Task 2), boundary handling left to Aurora ✓ (Task 5), manual testing via curl/`/docs` ✓ (Tasks 3-5). No gaps.

**Placeholders:** One deliberate `TODO(Human)` in Task 4/5 — sanctioned by the design spec and the session's learning-mode goal, not an oversight. No other placeholders.

**Type/signature consistency:** `load_model()` return tuple `(model, tokenizer, config)` used consistently in Task 3's test and Task 4's `main.py`. `GenerateRequest`/`GenerateResponse` field names (`prompt`, `max_tokens`, `text`) match the design doc's contract exactly.
