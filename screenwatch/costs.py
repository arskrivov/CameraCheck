"""OpenAI image-token and price estimates.

Source: developers.openai.com/api/docs/pricing and /guides/images-vision,
checked 2026-12-18. Prices change; re-check before relying on them.
Prices are USD per 1M tokens, standard tier, short context.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

PRICES_CHECKED = "2026-12-18"


@dataclass(frozen=True)
class ModelSpec:
    input: float          # $ / 1M input tokens
    output: float         # $ / 1M output tokens (reasoning tokens are billed as output)
    multiplier: float     # image patch -> token multiplier
    # detail -> (max pixel dimension, patch budget or None)
    detail_limits: dict


_54 = {"high": (2048, 2500), "original": (6000, 10000), "auto": (2048, 2500)}
_56 = {"high": (2048, 2500), "original": (65535, None), "auto": (65535, None)}

MODELS: dict[str, ModelSpec] = {
    "gpt-6-astra":   ModelSpec(10.00, 50.00, 1.2,
                               {"high": (65535, 2500), "original": (65535, None), "auto": (65535, None)}),
    "gpt-5.6-sol":   ModelSpec(5.00, 30.00, 1.2, _56),
    "gpt-5.6-terra": ModelSpec(2.00, 12.00, 1.2, _56),
    "gpt-5.6-luna":  ModelSpec(0.20, 1.20, 1.2, _56),
    "gpt-5.5":       ModelSpec(5.00, 30.00, 1.2,
                               {"high": (2048, 2500), "original": (6000, 10000), "auto": (6000, 10000)}),
    "gpt-5.4":       ModelSpec(2.50, 15.00, 1.2, _54),
    "gpt-5.4-mini":  ModelSpec(0.75, 4.50, 1.2, _54),
    "gpt-5.4-nano":  ModelSpec(0.20, 1.25, 1.2, _54),
    "gpt-4.1-mini":  ModelSpec(0.40, 1.60, 1.62,
                               {"high": (2048, 6144), "low": (2048, 6144), "auto": (2048, 6144)}),
}

MAX_PATCHES = 30_000


def image_tokens(width: int, height: int, model: str, detail: str = "high") -> int:
    """Billable image input tokens for a patch-tokenized model (OpenAI's documented rule)."""
    spec = MODELS[model]
    if detail not in spec.detail_limits:
        raise ValueError(f"{model} does not support detail={detail!r}; use one of {list(spec.detail_limits)}")
    max_dim, budget = spec.detail_limits[detail]
    w, h = float(width), float(height)
    # 1) fit within max pixel dimension (never enlarge)
    s = min(1.0, max_dim / max(w, h))
    w, h = math.floor(w * s), math.floor(h * s)
    patches = math.ceil(w / 32) * math.ceil(h / 32)
    # 2) shrink to patch budget
    if budget is not None and patches > budget:
        shrink = math.sqrt((32 ** 2 * budget) / (w * h))
        adj = shrink * min(
            math.floor(w * shrink / 32) / (w * shrink / 32),
            math.floor(h * shrink / 32) / (h * shrink / 32),
        )
        w, h = math.floor(w * adj), math.floor(h * adj)
        patches = math.ceil(w / 32) * math.ceil(h / 32)
    if patches > MAX_PATCHES:
        raise ValueError(f"{width}x{height} needs {patches} patches; the API rejects more than {MAX_PATCHES}")
    return math.ceil(patches * spec.multiplier)


def request_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    spec = MODELS[model]
    return (input_tokens * spec.input + output_tokens * spec.output) / 1_000_000


def estimate(model: str, width: int, height: int, detail: str = "high",
             prompt_tokens: int = 300, output_tokens: int = 400, n: int = 100) -> dict:
    img = image_tokens(width, height, model, detail)
    per = request_cost(model, img + prompt_tokens, output_tokens)
    return {"model": model, "detail": detail, "image_tokens": img,
            "per_request": per, "total": per * n, "n": n}
