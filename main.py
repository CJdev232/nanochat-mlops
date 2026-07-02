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
            if prompt_len >= MAX_ALLOWED_LENGTH:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"prompt_len ({prompt_len}) alone meets or exceeds the limit "
                        f"({MAX_ALLOWED_LENGTH}); clamping max_tokens can't help"
                    ),
                )
            max_tokens = MAX_ALLOWED_LENGTH - prompt_len
        elif req.on_overflow == "truncate":
            if max_tokens >= MAX_ALLOWED_LENGTH:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"max_tokens ({max_tokens}) alone meets or exceeds the limit "
                        f"({MAX_ALLOWED_LENGTH}); truncating the prompt can't help"
                    ),
                )
            max_prompt_length = MAX_ALLOWED_LENGTH - max_tokens
            prompt_ids = prompt_ids[-max_prompt_length:]
        else:
            raise HTTPException(status_code=400, detail=f"unknown on_overflow value: {req.on_overflow!r}")

    input_ids = torch.tensor(prompt_ids).unsqueeze(0)
    output_ids = model.generate(input_ids, max_new_tokens=max_tokens, temperature=1.0)
    text = tokenizer.decode(output_ids[0].tolist())
    return {"text": text}
