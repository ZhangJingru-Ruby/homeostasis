"""W09 P2b pluggable detectors behind TiPToP's ``detect_and_translate`` seam.

Spec: weeks/W09_2026-11-23_perception-integration/sessions/2026-11-17_spec_p2b-detector-bakeoff.md
Runs in the TiPToP pixi env (torch / transformers / openai). Estimator-facing: inputs
are an RGB image + the instruction text only. Outputs follow TiPToP's format:
bboxes = [{"box_2d": [ymin, xmin, ymax, xmax] (0-1000, ints), "label": str}],
atoms = [{"predicate": str, "args": [str, ...]}].

Arms:
  OpenAIDetector -- TiPToP prompt ``detect_and_translate.txt`` verbatim, parsed with
                    TiPToP ``_parse_response``; hard cumulative cost cap.
  OWLv2Detector  -- open-vocabulary boxes for the instruction's nouns, top-1 per query;
                    thresholding (tau) is applied by the caller so that tau can be
                    calibrated on the C split before evaluation.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

TIPTOP_RESIZE_WIDTH = 800  # tiptop/perception_wrapper.py detect_and_segment
INSTRUCTION_RE = re.compile(r"^put the (?P<x>[a-z][a-z ]*?) on the (?P<y>[a-z][a-z ]*)$")


def resize_like_tiptop(rgb: np.ndarray) -> Image.Image:
    img = Image.fromarray(rgb)
    w, h = img.size
    return img.resize((TIPTOP_RESIZE_WIDTH, int(TIPTOP_RESIZE_WIDTH * h / w)), Image.Resampling.LANCZOS)


def sanitize(bboxes: list[dict], atoms: list[dict]) -> tuple[list[dict], list[dict]]:
    """TiPToP detect_and_segment label sanitization (spaces -> underscores)."""
    bb = [dict(b, label=str(b.get("label", "")).replace(" ", "_")) for b in bboxes]
    at = [dict(a, args=[str(x).replace(" ", "_") for x in a.get("args", [])]) for a in atoms]
    return bb, at


def instruction_nouns(instruction: str) -> tuple[str, str]:
    m = INSTRUCTION_RE.match(instruction.strip().lower())
    if m is None:
        raise ValueError(f"instruction does not match the fixed template: {instruction!r}")
    return m["x"], m["y"]


def tiptop_prompt(instruction: str) -> tuple[str, str]:
    """(prompt text, sha256 of the template file) -- TiPToP's own loader."""
    from tiptop.perception.gemini import _PROMPTS_DIR, load_prompt
    raw = (_PROMPTS_DIR / "detect_and_translate.txt").read_bytes()
    return load_prompt("detect_and_translate").format(task_instruction=instruction), hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------- OpenAI
@dataclass(frozen=True)
class Price:
    input_per_tok: float = 5.00e-6   # gpt-5.5 standard, pre-registered 2026-11-17
    output_per_tok: float = 30.00e-6


class CostCapReached(RuntimeError):
    pass


class CostLedger:
    """Append-only JSONL ledger with a hard cumulative cap (thread-safe).

    ``reserve`` blocks a call unless spent + in-flight reservations + estimate <= cap.
    """

    def __init__(self, path: Path, cap_usd: float):
        self.path, self.cap = Path(path), float(cap_usd)
        self.lock = threading.Lock()
        self.spent = 0.0
        self.reserved = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.spent += float(json.loads(line).get("cost_usd", 0.0))

    def reserve(self, estimate: float) -> None:
        with self.lock:
            if self.spent + self.reserved + estimate > self.cap:
                raise CostCapReached(f"spent {self.spent:.4f} + reserved {self.reserved:.4f} "
                                     f"+ est {estimate:.4f} > cap {self.cap:.2f}")
            self.reserved += estimate

    def settle(self, estimate: float, record: dict) -> None:
        with self.lock:
            self.reserved -= estimate
            self.spent += float(record.get("cost_usd", 0.0))
            with self.path.open("a") as f:
                f.write(json.dumps(record) + "\n")


class OpenAIDetector:
    name = "openai"

    def __init__(self, model: str, ledger: CostLedger, price: Price = Price(),
                 reasoning_effort: str | None = None, est_cost_per_call: float = 0.05):
        from openai import OpenAI
        # The pixi env ships brotli 1.1.0, whose Decompressor.process() lacks the
        # output_buffer_limit kwarg httpx2 passes -> never accept brotli responses.
        self.client = OpenAI(default_headers={"Accept-Encoding": "gzip, deflate"}, max_retries=2)
        self.model, self.ledger, self.price = model, ledger, price
        self.reasoning_effort = reasoning_effort
        self.est = est_cost_per_call

    def _request(self, img: Image.Image, prompt: str):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        kwargs = {}
        if self.reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        # TiPToP order: [image, prompt]
        return self.client.responses.create(
            model=self.model,
            input=[{"role": "user", "content": [
                {"type": "input_image", "image_url": url, "detail": "high"},
                {"type": "input_text", "text": prompt}]}],
            **kwargs)

    def detect(self, rgb: np.ndarray, instruction: str, image_id: str = "") -> dict:
        from tiptop.perception.gemini import _parse_response
        prompt, prompt_sha = tiptop_prompt(instruction)
        img = resize_like_tiptop(rgb)
        self.ledger.reserve(self.est)
        t0 = time.perf_counter()
        rec = {"image_id": image_id, "model": self.model, "reasoning_effort": self.reasoning_effort,
               "prompt_sha256": prompt_sha, "cost_usd": 0.0}
        try:
            resp = self._request(img, prompt)
        except Exception as e:  # transport / API error: nothing parsed, cost unknown -> 0 recorded
            rec.update(status="transport_error", error=repr(e)[:500], latency_s=time.perf_counter() - t0)
            self.ledger.settle(self.est, rec)
            return {"bboxes": [], "atoms": [], "status": "transport_error", "meta": rec}
        u = resp.usage
        out_details = getattr(u, "output_tokens_details", None)
        rec.update(latency_s=time.perf_counter() - t0, response_id=resp.id, resolved_model=resp.model,
                   input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                   reasoning_tokens=getattr(out_details, "reasoning_tokens", None),
                   cost_usd=u.input_tokens * self.price.input_per_tok + u.output_tokens * self.price.output_per_tok,
                   raw_text=resp.output_text)
        try:
            bboxes, atoms = _parse_response(resp.output_text)
            status = "ok"
        except Exception as e:
            bboxes, atoms, status = [], [], "parse_error"
            rec["error"] = repr(e)[:300]
        rec["status"] = status
        self.ledger.settle(self.est, rec)
        bboxes, atoms = sanitize(bboxes, atoms)
        return {"bboxes": bboxes, "atoms": atoms, "status": status, "meta": rec}


# ---------------------------------------------------------------------------- Gemini-ER
GEMINI_ER2_PRICE = Price(input_per_tok=1.00e-6, output_per_tok=5.00e-6)  # incl. thinking; to 2026-12-31


class GeminiDetector:
    """TiPToP's own ``detect_and_translate`` call (contents [image, prompt],
    temperature None, thinking budget) re-issued here only to read usage for the
    cost ledger; parsing is TiPToP's ``_parse_response``."""

    name = "gemini"

    def __init__(self, model: str, ledger: CostLedger, price: Price = GEMINI_ER2_PRICE,
                 thinking_budget: int = 0, est_cost_per_call: float = 0.02):
        from google import genai
        self.client = genai.Client()
        self.model, self.ledger, self.price = model, ledger, price
        self.thinking_budget, self.est = thinking_budget, est_cost_per_call

    def detect(self, rgb: np.ndarray, instruction: str, image_id: str = "") -> dict:
        from google.genai import types
        from tiptop.perception.gemini import _parse_response
        prompt, prompt_sha = tiptop_prompt(instruction)
        img = resize_like_tiptop(rgb)
        self.ledger.reserve(self.est)
        t0 = time.perf_counter()
        rec = {"image_id": image_id, "model": self.model, "thinking_budget": self.thinking_budget,
               "prompt_sha256": prompt_sha, "cost_usd": 0.0}
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=[img, prompt],
                config=types.GenerateContentConfig(
                    temperature=None, thinking_config=types.ThinkingConfig(thinking_budget=self.thinking_budget)))
        except Exception as e:
            rec.update(status="transport_error", error=repr(e)[:500], latency_s=time.perf_counter() - t0)
            self.ledger.settle(self.est, rec)
            return {"bboxes": [], "atoms": [], "status": "transport_error", "meta": rec}
        u = resp.usage_metadata
        n_in = u.prompt_token_count or 0
        n_out = (u.candidates_token_count or 0) + (getattr(u, "thoughts_token_count", None) or 0)
        rec.update(latency_s=time.perf_counter() - t0, response_id=getattr(resp, "response_id", None),
                   model_version=getattr(resp, "model_version", None), input_tokens=n_in, output_tokens=n_out,
                   reasoning_tokens=getattr(u, "thoughts_token_count", None),
                   cost_usd=n_in * self.price.input_per_tok + n_out * self.price.output_per_tok,
                   raw_text=resp.text)
        try:
            bboxes, atoms = _parse_response(resp.text or "")
            status = "ok"
        except Exception as e:
            bboxes, atoms, status = [], [], "parse_error"
            rec["error"] = repr(e)[:300]
        rec["status"] = status
        self.ledger.settle(self.est, rec)
        bboxes, atoms = sanitize(bboxes, atoms)
        return {"bboxes": bboxes, "atoms": atoms, "status": status, "meta": rec}


# ---------------------------------------------------------------------------- OWLv2
def owl_boxes_to_box2d(cxcywh_norm: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """OWLv2 pred_boxes (cx, cy, w, h) normalized to the bottom/right-padded square of
    the input image -> TiPToP box_2d [ymin, xmin, ymax, xmax] in 0-1000 of the image."""
    side = max(img_w, img_h)
    c = np.asarray(cxcywh_norm, dtype=np.float64) * side
    x0, y0 = c[..., 0] - c[..., 2] / 2, c[..., 1] - c[..., 3] / 2
    x1, y1 = c[..., 0] + c[..., 2] / 2, c[..., 1] + c[..., 3] / 2
    x0, x1 = np.clip(x0, 0, img_w), np.clip(x1, 0, img_w)
    y0, y1 = np.clip(y0, 0, img_h), np.clip(y1, 0, img_h)
    return np.stack([y0 / img_h, x0 / img_w, y1 / img_h, x1 / img_w], axis=-1) * 1000.0


class OWLv2Detector:
    def __init__(self, model_id: str, revision: str, device: str = "cuda"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.name = model_id.split("/")[-1]
        self.model_id, self.revision, self.device = model_id, revision, device
        self.proc = Owlv2Processor.from_pretrained(model_id, revision=revision)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, revision=revision).to(device).eval()

    def top1(self, rgb: np.ndarray, instruction: str) -> dict:
        """Threshold-free output: per query noun, the top-1 box and its sigmoid score."""
        x, y = instruction_nouns(instruction)
        queries = [x, y]
        img = resize_like_tiptop(rgb)
        t0 = time.perf_counter()
        inputs = self.proc(text=[queries], images=img, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model(**inputs)
        probs = self.torch.sigmoid(out.logits[0]).float().cpu().numpy()  # (n_boxes, n_queries)
        boxes = out.pred_boxes[0].float().cpu().numpy()
        res = {}
        for qi, q in enumerate(queries):
            i = int(probs[:, qi].argmax())
            res[q] = {"score": float(probs[i, qi]),
                      "box_2d": owl_boxes_to_box2d(boxes[i], *img.size).round().astype(int).tolist()}
        return {"queries": queries, "top1": res, "latency_s": time.perf_counter() - t0}

    @staticmethod
    def threshold(top1: dict, tau: float) -> tuple[list[dict], list[dict]]:
        """Apply a frozen tau -> TiPToP-format (bboxes, atoms); atoms by the fixed rule."""
        x, y = top1["queries"]
        bboxes = [{"box_2d": top1["top1"][q]["box_2d"], "label": q}
                  for q in (x, y) if top1["top1"][q]["score"] >= tau]
        labels = {b["label"] for b in bboxes}
        atoms = [{"predicate": "on", "args": [x, y]}] if {x, y} <= labels else []
        return sanitize(bboxes, atoms)
