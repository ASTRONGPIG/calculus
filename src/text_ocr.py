import os
from pathlib import Path


class TextOCR:
    def __init__(self, languages=None):
        self.languages = languages or ["ch", "en"]
        self.engine_name = None
        self.engine = None
        self.unavailable_reasons = []
        self._init_engine()

    def recognize(self, image_path):
        if self.engine_name == "paddleocr":
            return self._recognize_with_paddle(image_path)
        if self.engine_name == "easyocr":
            return self._recognize_with_easyocr(image_path)
        if self.engine_name == "pytesseract":
            return self._recognize_with_tesseract(image_path)
        return ""

    def _init_engine(self):
        if self._try_paddleocr():
            return
        if self._try_easyocr():
            return
        self._try_tesseract()

    def _try_paddleocr(self):
        try:
            import paddle  # noqa: F401
        except ImportError:
            self.unavailable_reasons.append("PaddleOCR skipped: paddlepaddle is not installed.")
            return False

        try:
            from paddleocr import PaddleOCR
        except ImportError:
            self.unavailable_reasons.append("PaddleOCR skipped: paddleocr is not installed.")
            return False

        try:
            self.engine = PaddleOCR(use_angle_cls=True, lang="ch")
        except Exception as exc:
            self.unavailable_reasons.append(f"PaddleOCR unavailable: {exc}")
            self.engine = None
            return False

        self.engine_name = "paddleocr"
        return True

    def _try_easyocr(self):
        try:
            import easyocr
        except ImportError:
            self.unavailable_reasons.append("EasyOCR skipped: easyocr is not installed.")
            return False

        try:
            model_dir = Path("ocr_models") / "easyocr"
            model_dir.mkdir(parents=True, exist_ok=True)
            if (
                os.getenv("ALLOW_OCR_DOWNLOAD") != "1"
                and not any(model_dir.glob("*.pth"))
            ):
                self.unavailable_reasons.append(
                    "EasyOCR skipped: no local model found and ALLOW_OCR_DOWNLOAD is not 1."
                )
                return False

            self.engine = easyocr.Reader(
                ["ch_sim", "en"],
                gpu=False,
                model_storage_directory=str(model_dir),
                user_network_directory=str(model_dir),
            )
        except Exception as exc:
            self.unavailable_reasons.append(f"EasyOCR unavailable: {exc}")
            self.engine = None
            return False

        self.engine_name = "easyocr"
        return True

    def _try_tesseract(self):
        try:
            import pytesseract
        except ImportError:
            self.unavailable_reasons.append("Tesseract skipped: pytesseract is not installed.")
            return False

        try:
            pytesseract.get_tesseract_version()
        except Exception as exc:
            self.unavailable_reasons.append(f"Tesseract skipped: executable is unavailable ({exc}).")
            return False

        self.engine_name = "pytesseract"
        self.engine = pytesseract
        return True

    def _recognize_with_paddle(self, image_path):
        try:
            result = self.engine.ocr(image_path, cls=True)
        except Exception as exc:
            print(f"Text OCR: PaddleOCR recognition failed ({exc})")
            return ""

        lines = []
        for page in result or []:
            for item in page or []:
                if len(item) >= 2 and len(item[1]) >= 1:
                    lines.append(item[1][0])
        return "\n".join(lines)

    def _recognize_with_easyocr(self, image_path):
        try:
            result = self.engine.readtext(image_path, detail=0, paragraph=True)
        except Exception as exc:
            print(f"Text OCR: EasyOCR recognition failed ({exc})")
            return ""

        return "\n".join(result)

    def _recognize_with_tesseract(self, image_path):
        try:
            return self.engine.image_to_string(image_path, lang="chi_sim+eng").strip()
        except Exception as exc:
            print(f"Text OCR: Tesseract recognition failed ({exc})")
            return ""
