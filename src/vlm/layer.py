import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


DEFAULT_QWEN_VL_MODEL_PATH = r"E:\AI\Models\Qwen2.5-VL-3B-Instruct"


@dataclass
class VLMResult:
    image: str
    latex: str
    text: str = ""
    raw_text: str = ""
    warnings: list[str] = field(default_factory=list)
    engine: str = "qwen-vl"

    def to_vlm_dict(self):
        return asdict(self)

    def to_problem_dict(self):
        return asdict(self)


class QwenVLLayer:
    def __init__(
        self,
        model_path=None,
        device="cuda",
        max_new_tokens=512,
        min_pixels=None,
        max_pixels=None,
    ):
        self.model_path = model_path or os.getenv(
            "QWEN_VL_MODEL_PATH",
            DEFAULT_QWEN_VL_MODEL_PATH,
        )
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.model = None
        self.processor = None

    def read_image(self, image_path):
        raw_text = self.image_to_text(image_path)
        parsed = parse_vlm_output(raw_text)
        warnings = classify_vlm_warnings(parsed)

        return VLMResult(
            image=str(image_path),
            latex=parsed["latex"],
            text=parsed["text"],
            raw_text=raw_text,
            warnings=warnings,
        )

    def image_to_latex(self, image_path):
        return self.read_image(image_path).latex

    def image_to_text(self, image_path):
        self._load_model()
        messages = self._build_messages(image_path)

        from qwen_vl_utils import process_vision_info

        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.device)

        import torch

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        generated_ids_trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0].strip()

    def _load_model(self):
        if self.model is not None and self.processor is not None:
            return

        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Qwen-VL model path not found: {model_path}")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Qwen-VL requires CUDA, but torch.cuda is unavailable.")

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            device_map={"": self.device},
            local_files_only=True,
        )
        processor_kwargs = {}
        if self.min_pixels is not None:
            processor_kwargs["min_pixels"] = self.min_pixels
        if self.max_pixels is not None:
            processor_kwargs["max_pixels"] = self.max_pixels
        self.processor = AutoProcessor.from_pretrained(
            str(model_path),
            local_files_only=True,
            **processor_kwargs,
        )

    def _build_messages(self, image_path):
        image_uri = str(Path(image_path).resolve())
        prompt = (
            "You are the first VLM layer of a math-image pipeline. "
            "Your only job is to transcribe the image. Do not solve, simplify, classify, "
            "or repair the problem. Preserve all visible information.\n\n"
            "Return ONLY valid JSON with this schema:\n"
            "{\n"
            '  "latex": "all mathematical formulas, equations, integrals, bounds, '
            'regions, curve or surface conditions in LaTeX",\n'
            '  "text": "all non-formula problem text, labels, instructions, and '
            'conditions that affect the problem"\n'
            "}\n\n"
            "Rules:\n"
            "- If the image contains only formulas, put them in latex and use an empty text string.\n"
            "- If words describe conditions such as upper half, first quadrant, bounded by, "
            "where, along, over, or surface/curve descriptions, preserve them in text.\n"
            "- Keep formula order and text order close to the image order.\n"
            "- Do not omit domain, region, curve, surface, or parameter conditions.\n"
            "- Do not wrap the JSON in markdown fences."
        )
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_uri},
                    {"type": "text", "text": prompt},
                ],
            }
        ]


def parse_vlm_output(raw_text):
    text = str(raw_text or "").strip()
    stripped = strip_markdown_fence(text)
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return {"latex": text, "text": ""}

    latex = data.get("latex") or data.get("formula") or data.get("math") or ""
    plain_text = data.get("text") or data.get("problem_text") or ""
    return {
        "latex": str(latex).strip(),
        "text": str(plain_text).strip(),
    }


def strip_markdown_fence(text):
    text = str(text).strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def classify_vlm_warnings(vlm_output):
    warnings = []
    if not str(vlm_output.get("latex") or "").strip() and not str(vlm_output.get("text") or "").strip():
        warnings.append("vlm_empty")
    return warnings
