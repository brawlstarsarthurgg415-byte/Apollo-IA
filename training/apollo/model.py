"""Randomly initialized causal decoder Transformer. No pretrained parameters."""
import torch
from torch import nn


MAX_MODEL_PARAMETERS = 20_000_000


def estimate_unique_parameter_count(vocab_size, context, width, layers):
    """Estimate trainable parameters, counting the tied token/head matrix once."""
    return (
        vocab_size * width
        + context * width
        + layers * (12 * width * width + 13 * width)
        + 2 * width  # final LayerNorm weight and bias
    )


def validate_model_config(vocab_size, context, width, layers, heads, dropout, max_parameters):
    values = {"vocab_size": vocab_size, "context": context, "width": width,
              "layers": layers, "heads": heads}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} precisa ser um inteiro positivo.")
    if not 260 <= vocab_size <= 65_536:
        raise ValueError("vocab_size precisa ficar entre 260 e 65536.")
    if not 1 <= context <= 8192:
        raise ValueError("context precisa ficar entre 1 e 8192.")
    if not 1 <= width <= 4096 or not 1 <= layers <= 64 or not 1 <= heads <= 64:
        raise ValueError("Dimensões do modelo excedem os limites locais permitidos.")
    if width % heads:
        raise ValueError("width must be divisible by heads")
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout < 1:
        raise ValueError("dropout precisa ficar no intervalo [0, 1).")
    estimated = estimate_unique_parameter_count(vocab_size, context, width, layers)
    if estimated > max_parameters:
        raise ValueError(f"Configuração estima {estimated:,} parâmetros; limite local: {max_parameters:,}.")
    return estimated


def count_unique_parameters(model):
    """Count each Parameter object once, including intentionally tied weights."""
    seen = set()
    total = 0
    for parameter in model.parameters():
        identity = id(parameter)
        if identity not in seen:
            seen.add(identity)
            total += parameter.numel()
    return total


class ApolloConfig:
    MAX_PARAMETERS = MAX_MODEL_PARAMETERS

    def __init__(self, vocab_size, context=128, width=128, layers=4, heads=4, dropout=0.1):
        self.vocab_size = vocab_size
        self.context = context
        self.width = width
        self.layers = layers
        self.heads = heads
        self.dropout = dropout
        self.validate()
        self.dropout = float(self.dropout)

    def validate(self):
        """Revalidate mutable config fields before model allocation."""
        return validate_model_config(
            self.vocab_size, self.context, self.width, self.layers,
            self.heads, self.dropout, MAX_MODEL_PARAMETERS
        )

    @property
    def estimated_parameter_count(self):
        return self.validate()

    def to_dict(self):
        return vars(self).copy()


class ApolloLM(nn.Module):
    def __init__(self, config):
        if not isinstance(config, ApolloConfig):
            raise TypeError("config precisa ser uma instância de ApolloConfig.")
        config.validate()
        # Snapshot validated values so later mutations to the caller's object
        # cannot change the architecture contract of an already-built model.
        config = ApolloConfig(
            vocab_size=config.vocab_size,
            context=config.context,
            width=config.width,
            layers=config.layers,
            heads=config.heads,
            dropout=config.dropout,
        )
        super().__init__()
        self.config = config
        self.token = nn.Embedding(config.vocab_size, config.width)
        self.position = nn.Embedding(config.context, config.width)
        layer = nn.TransformerEncoderLayer(
            config.width, config.heads, config.width * 4, config.dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(config.width)
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.head.weight = self.token.weight
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        _, length = ids.shape
        if length > self.config.context:
            raise ValueError("sequence exceeds model context")
        positions = torch.arange(length, device=ids.device).unsqueeze(0)
        values = self.token(ids) + self.position(positions)
        mask = torch.triu(torch.ones(length, length, device=ids.device, dtype=torch.bool), diagonal=1)
        return self.head(self.norm(self.blocks(values, mask=mask)))
