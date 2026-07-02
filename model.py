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
