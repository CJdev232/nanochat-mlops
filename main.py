import os

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model import load_model

app = FastAPI()
model, tokenizer, config = load_model()

# Threshold is configurable via env var, but can never exceed the model's actual
# position-embedding capacity (config.max_seq_length) — that part is a hard structural
# limit, not a policy choice.
MAX_ALLOWED_LENGTH = min(
    int(os.environ.get("MAX_GENERATION_LENGTH", config.max_seq_length)),
    config.max_seq_length,
)


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 100
    on_overflow: str = "reject"  # "reject" | "clamp" | "truncate"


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

    if prompt_len + max_tokens > MAX_ALLOWED_LENGTH:
        if req.on_overflow == "reject":
            raise HTTPException(
                status_code=400,
                detail=(
                    f"prompt_len + max_tokens ({prompt_len + max_tokens}) exceeds "
                    f"the limit ({MAX_ALLOWED_LENGTH}); adjust and try again"
                ),
            )
        elif req.on_overflow == "clamp":
            # TODO(Human): shrink max_tokens so prompt_len + max_tokens == MAX_ALLOWED_LENGTH.
            # What should happen if prompt_len alone already exceeds MAX_ALLOWED_LENGTH
            # (i.e. the clamp would make max_tokens negative)? Decide and handle it.
            raise NotImplementedError("clamp overflow policy not implemented yet")
        elif req.on_overflow == "truncate":
            # TODO(Human): shorten the prompt (prompt_ids) so it keeps only as many tokens
            # as fit alongside max_tokens. Keep the START or the END of the prompt?
            # (Hint: for a language model continuing text, which end matters more for context?)
            raise NotImplementedError("truncate overflow policy not implemented yet")
        else:
            raise HTTPException(status_code=400, detail=f"unknown on_overflow value: {req.on_overflow!r}")

    input_ids = torch.tensor(prompt_ids).unsqueeze(0)
    output_ids = model.generate(input_ids, max_new_tokens=max_tokens, temperature=1.0)
    text = tokenizer.decode(output_ids[0].tolist())
    return {"text": text}
