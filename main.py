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
