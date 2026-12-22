"""Model catalog and memory footprint calculations for pexo."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

QUANT_BITS: Dict[str, float] = {
    "fp16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.5,
    "q4_k_m": 4.8,
    "q4_0": 4.5,
}


@dataclass(frozen=True)
class ModelCard:
    """Metadata describing an LLM that can be sharded across a pexo cluster."""

    id: str
    family: str
    parameters_b: float
    n_layers: int
    hidden_size: int
    context_length: int
    default_quant: str = "q4_k_m"
    hf_repo: str = ""
    description: str = ""

    def memory_bytes(self, quant: Optional[str] = None) -> int:
        """Estimated VRAM/RAM required for weights + modest KV cache overhead."""
        q = (quant or self.default_quant).lower()
        bits = QUANT_BITS.get(q, 4.8)
        weights_bytes = self.parameters_b * 1e9 * (bits / 8.0)
        # ~15% overhead for activations / KV cache / runtime buffers
        return int(weights_bytes * 1.15)

    def to_dict(self, quant: Optional[str] = None) -> dict:
        d = asdict(self)
        d["estimated_memory_bytes"] = self.memory_bytes(quant)
        return d


MODEL_REGISTRY: Dict[str, ModelCard] = {
    "llama-3.2-1b": ModelCard(
        id="llama-3.2-1b",
        family="llama",
        parameters_b=1.24,
        n_layers=16,
        hidden_size=2048,
        context_length=131072,
        default_quant="q4_k_m",
        hf_repo="bartowski/Llama-3.2-1B-Instruct-GGUF",
        description="Compact Llama 3.2 ideal for phones (Android) and small edge nodes.",
    ),
    "llama-3.2-3b": ModelCard(
        id="llama-3.2-3b",
        family="llama",
        parameters_b=3.21,
        n_layers=28,
        hidden_size=3072,
        context_length=131072,
        default_quant="q4_k_m",
        hf_repo="bartowski/Llama-3.2-3B-Instruct-GGUF",
        description="Balanced Llama 3.2 suitable for single GPUs or Android + Linux clusters.",
    ),
    "qwen-2.5-7b": ModelCard(
        id="qwen-2.5-7b",
        family="qwen",
        parameters_b=7.62,
        n_layers=28,
        hidden_size=3584,
        context_length=32768,
        default_quant="q4_k_m",
        hf_repo="bartowski/Qwen2.5-7B-Instruct-GGUF",
        description="Strong general-purpose 7B coding & chat model.",
    ),
    "llama-3.1-8b": ModelCard(
        id="llama-3.1-8b",
        family="llama",
        parameters_b=8.03,
        n_layers=32,
        hidden_size=4096,
        context_length=131072,
        default_quant="q4_k_m",
        hf_repo="bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        description="Popular 8B instruction model; fits neatly across GTX 1060 + GTX 1050 Ti.",
    ),
    "mistral-7b-v0.3": ModelCard(
        id="mistral-7b-v0.3",
        family="mistral",
        parameters_b=7.25,
        n_layers=32,
        hidden_size=4096,
        context_length=32768,
        default_quant="q4_k_m",
        hf_repo="bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        description="Fast 7B Mistral instruction model with broad ecosystem support.",
    ),
    "qwen-2.5-14b": ModelCard(
        id="qwen-2.5-14b",
        family="qwen",
        parameters_b=14.77,
        n_layers=48,
        hidden_size=5120,
        context_length=32768,
        default_quant="q4_k_m",
        hf_repo="bartowski/Qwen2.5-14B-Instruct-GGUF",
        description="High-capability 14B model ideal for 2-3 clustered desktop GPUs.",
    ),
    "deepseek-r1-distill-32b": ModelCard(
        id="deepseek-r1-distill-32b",
        family="deepseek",
        parameters_b=32.76,
        n_layers=64,
        hidden_size=5120,
        context_length=131072,
        default_quant="q4_k_m",
        hf_repo="bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        description="Reasoning 32B model requiring multi-node VRAM pooling.",
    ),
    "llama-3.1-70b": ModelCard(
        id="llama-3.1-70b",
        family="llama",
        parameters_b=70.55,
        n_layers=80,
        hidden_size=8192,
        context_length=131072,
        default_quant="q4_k_m",
        hf_repo="bartowski/Meta-Llama-3.1-70B-Instruct-GGUF",
        description="Frontier 70B model designed for multi-device clusters.",
    ),
}


def list_models() -> List[ModelCard]:
    return list(MODEL_REGISTRY.values())


def get_model(model_id: str) -> Optional[ModelCard]:
    if model_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_id]
    lowered = model_id.lower()
    for mid, card in MODEL_REGISTRY.items():
        if mid.lower() == lowered:
            return card
    return None
