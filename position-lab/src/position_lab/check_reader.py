"""Optional independent check: compare every logit with Hugging Face BERT."""
import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import torch
from transformers import BertConfig, BertForQuestionAnswering

from .reader import artifacts, forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/bert"))
    args = parser.parse_args()
    artifacts(args.cache)
    weights = load_file(str(args.cache / "model.safetensors"))
    reference = BertForQuestionAnswering(BertConfig(
        vocab_size=30522, hidden_size=128, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=512, max_position_embeddings=512,
        layer_norm_eps=1e-12, attn_implementation="eager",
    )).eval()
    reference.load_state_dict({
        k: torch.tensor(v) for k, v in weights.items() if not k.startswith("bert.pooler.")
    }, strict=True)
    rng = np.random.default_rng(2027)
    for length in (16, 128, 451, 512):
        ids = rng.integers(999, 30522, size=length).tolist()
        ids[0], ids[8], ids[-1] = 101, 102, 102
        segments = [0] * 9 + [1] * (length - 9)
        with torch.inference_mode():
            result = reference(input_ids=torch.tensor([ids]),
                               token_type_ids=torch.tensor([segments]))
        expected = torch.stack((result.start_logits[0], result.end_logits[0]), dim=1).numpy()
        actual = forward(weights, ids, segments)
        print(f"tokens={length}, max_absolute_error={np.max(np.abs(expected - actual)):.8g}")
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)


if __name__ == "__main__":
    main()
