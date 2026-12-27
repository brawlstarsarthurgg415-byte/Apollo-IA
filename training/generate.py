"""Local Apollo generation from a locally trained, randomly initialized checkpoint."""
import argparse
from pathlib import Path

import torch

from apollo.inference import ApolloInference, NoUsefulResponseError
from apollo.devices import resolve_device_plan, print_device_plan
from apollo.runtime import load_config
from apollo.quantization import Int8WeightLinear, int8_weight_model


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate with a locally trained Apollo checkpoint. No external inference API."
    )
    parser.add_argument("--checkpoint", default="runs/apollo-small/checkpoint.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--gpu-mode", choices=("auto", "one", "two"), default=None)
    parser.add_argument("--gpu-index", type=int, default=None,
                        help="Primary GPU index (e.g. 0 or 1).")
    parser.add_argument(
        "--precision",
        choices=("fp32", "int8-weight-only"),
        default="fp32",
        help="fp32 uses the selected accelerator; int8-weight-only stores eligible Linear weights in INT8 and computes in FP32 on CPU.",
    )
    return parser


def prepare_generation_model(model, precision: str):
    """Return the actual execution model and the number of Linear layers stored as INT8."""
    if precision == "fp32":
        model.eval()
        return model, 0
    if precision != "int8-weight-only":
        raise ValueError(
            f"Unsupported precision {precision!r}; use 'fp32' or 'int8-weight-only'. "
            "'int8-dynamic' is not implemented by Apollo."
        )

    quantized = int8_weight_model(model)
    quantized.eval()
    quantized_layers = sum(isinstance(module, Int8WeightLinear) for module in quantized.modules())
    if quantized_layers < 1:
        raise RuntimeError(
            "INT8 weight-only was requested, but no eligible Linear layer was converted; refusing FP32 fallback."
        )
    for module in quantized.modules():
        if isinstance(module, Int8WeightLinear) and module.qweight.dtype != torch.int8:
            raise RuntimeError("INT8 weight-only verification failed: quantized weights are not torch.int8.")
    return quantized, quantized_layers


def main():
    args = build_parser().parse_args()
    if not 1 <= args.tokens <= 512:
        raise SystemExit("tokens must be between 1 and 512")
    if not 0.0 <= args.temperature <= 2.0:
        raise SystemExit("temperature must be between 0 and 2")

    saved_config = load_config()
    mode = args.gpu_mode or saved_config.get("gpu_mode", "auto")
    gpu_index = args.gpu_index if args.gpu_index is not None else int(saved_config.get("gpu_index", 0))
    checkpoint_path = Path(args.checkpoint).expanduser()

    # Reuse the exact bounded loader used by the interactive chat and agent.
    # It enforces weights_only=True, file/tokenizer caps, config limits and
    # state_dict tensor/shape/element checks before generation.
    inference = ApolloInference(
        checkpoint_path, gpu_mode=mode, gpu_index=gpu_index
    )
    plan = inference.device_plan
    if args.precision == "int8-weight-only":
        print("Precisão solicitada: INT8 weight-only.")
        print("GPUs detectadas: " + ("; ".join(plan.detected) if plan.detected else "nenhuma compatível"))
        print("GPUs em uso: nenhuma; INT8 weight-only é executado em CPU.")
        if plan.warning:
            print("AVISO GPU: " + plan.warning)
        if plan.detected:
            print("AVISO PRECISÃO: não há kernel INT8 CUDA/ROCm/MPS nesta implementação; use --precision fp32 para usar GPU.")
        inference.model = inference.model.to("cpu")
        inference.device = torch.device("cpu")
        inference.model, quantized_layers = prepare_generation_model(
            inference.model, args.precision
        )
        print(
            f"Quantização confirmada: {quantized_layers} camadas Linear armazenam qweight=torch.int8; "
            "o cálculo Linear desquantiza os pesos para FP32 em CPU."
        )
    else:
        print_device_plan(plan, "geração autoregressiva")
        print("Precisão efetiva: FP32.")

    print(f"Checkpoint: {inference.checkpoint_path}")
    print(f"Passo carregado: {inference.checkpoint_step}")
    print(f"Dispositivo de geração: {inference.device}")
    try:
        response = inference.generate(
            args.prompt, max_new_tokens=args.tokens, temperature=args.temperature
        )
    except NoUsefulResponseError as exc:
        print("Sem resposta textual útil: " + str(exc))
        return 2
    print("\nResposta experimental da Apollo (modelo local, sem garantia de qualidade):")
    print(response)
    return 0

if __name__ == "__main__":
    main()
