"""Measure FP32 vs Apollo's CPU INT8 weight-only inference on the same validation data."""
import argparse
import json
from pathlib import Path

import torch

from apollo.model import ApolloConfig, ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from apollo.quantization import compare_fp32_int8
from train import encode_documents, validate_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/corpus")
    parser.add_argument("--validation-data", default="data/validation")
    parser.add_argument("--checkpoint", default="runs/apollo-small/checkpoint.pt")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--out", default="runs/apollo-small/quantization-comparison.json")
    args = parser.parse_args()
    if args.repeats < 1 or args.repeats > 20:
        raise SystemExit("--repeats must be between 1 and 20")
    _, val_docs = validate_split(args.data, args.validation_data)
    checkpoint = Path(args.checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = ApolloConfig(**state["config"])
    tokenizer = ByteBPETokenizer.load(checkpoint.parent / "tokenizer.json")
    encoded = encode_documents(tokenizer, val_docs, config.context, "Validation")
    model = ApolloLM(config)
    model.load_state_dict(state["model"])
    model.eval()
    result = compare_fp32_int8(model, encoded, config.context, config.vocab_size, args.repeats)
    result["checkpoint_step"] = int(state["step"])
    result["parameters"] = sum(parameter.numel() for parameter in model.parameters())
    result["pretrained_weights"] = False
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved comparison: {output}")


if __name__ == "__main__":
    main()
