"""Send the rectified screen image to the OpenAI Responses API."""
from __future__ import annotations

import base64
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Analysis:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


def encode_png(image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", image)  # lossless: keeps small text crisp
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def build_request(image_png: bytes, model: str, prompt: str, detail: str,
                  reasoning_effort: str | None, max_output_tokens: int) -> dict:
    b64 = base64.b64encode(image_png).decode("ascii")
    req = {
        "model": model,
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": f"data:image/png;base64,{b64}", "detail": detail},
            ],
        }],
        "max_output_tokens": max_output_tokens,
    }
    if reasoning_effort:
        req["reasoning"] = {"effort": reasoning_effort}
    return req


class Analyzer:
    def __init__(self, model: str, prompt: str, detail: str = "high",
                 reasoning_effort: str | None = "low", max_output_tokens: int = 1500):
        from openai import OpenAI  # reads OPENAI_API_KEY from the environment
        self.client = OpenAI()
        self.model, self.prompt, self.detail = model, prompt, detail
        self.reasoning_effort, self.max_output_tokens = reasoning_effort, max_output_tokens

    def analyze(self, image: np.ndarray) -> Analysis:
        req = build_request(encode_png(image), self.model, self.prompt, self.detail,
                            self.reasoning_effort, self.max_output_tokens)
        resp = self.client.responses.create(**req)
        text = (resp.output_text or "").strip()
        if not text:
            raise RuntimeError(
                f"Model returned no text (status={getattr(resp, 'status', '?')}). If it ran out of "
                "tokens while reasoning, raise [openai] max_output_tokens or lower reasoning_effort."
            )
        usage = resp.usage
        return Analysis(text, usage.input_tokens, usage.output_tokens, resp.model)
