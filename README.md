# Integral OCR Calculator

A small batch integral calculator. It reads images from `images/`, converts each integral image to LaTeX, asks an LLM to parse it into JSON, solves it with SymPy, and writes all answers into one `output.pdf`. It supports one-variable integrals, n-fold integrals, scalar line integrals, and scalar surface integrals when the bounds or parameterization can be parsed.

## Structure

```text
main.py              Thin entry point
src/main.py          App entry functions
src/calculator.py    Batch workflow
src/image_utils.py   Image collection and natural sorting
src/latex_parser.py  Formula OCR and LLM parsing
src/text_ocr.py      Optional Chinese/English text OCR
src/parameterization_tools.py
                    Local parameterization tools used by the normalizer
src/strategy_normalizer.py
                    Rewrites common models into SymPy-friendly strategies
src/integral_solver.py
                    SymPy integration
src/pdf_writer.py    output.tex / output.pdf writer
images/              Input images
```

## Usage

Put images into `images/`, then configure `.env`:

```text
API_KEY=your_api_key
API_URL=your_api_base_url
```

Run:

```powershell
python main.py
```

Run from the nth image:

```powershell
python main.py 18
```

Use majority voting for unstable LLM parsing:

```powershell
python main.py 18 --votes 5 --workers 3
```

Outputs:

```text
output.tex
output.pdf
```

## Notes

- Supported image formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`.
- The number of problems is detected from the image count in `images/`.
- Files are processed in natural filename order, such as `image1`, `image2`, `image10`.
- Failed problems are marked as `Problem n failure`.
- PDF generation requires `latexmk`.
- SymPy solving is limited to 90 seconds per attempt.
- Formula OCR uses `pix2tex`.
- Chinese/English text OCR is optional. The code tries `PaddleOCR`, then `EasyOCR`, then `pytesseract`.

## Optional Text OCR

To support Chinese and English problem statements, install one text OCR engine. PaddleOCR is recommended:

```powershell
pip install paddleocr paddlepaddle
```

Alternative:

```powershell
pip install easyocr
```

EasyOCR downloads model files on first use. To allow that from this program, set:

```text
ALLOW_OCR_DOWNLOAD=1
```

If no text OCR engine is installed, the program still runs, but `Text OCR` will be empty and only formula OCR is used.

## Integral JSON Format

For ordinary and n-fold integrals, the LLM should return limits from inner to outer order:

```json
{
  "type": "multiple_integral",
  "integrand": "x*y",
  "integrals": [
    {"variable": "y", "lower": "0", "upper": "x"},
    {"variable": "x", "lower": "0", "upper": "1"}
  ]
}
```

For indefinite integrals, use `null` for both bounds.

For scalar line integrals of the first kind:

```json
{
  "type": "line_integral_scalar",
  "strategy": "line_segment",
  "confidence": 0.9,
  "missing_info": [],
  "integrand": "x*y",
  "parameterization_tool": {
    "name": "line_segment",
    "args": {"start": ["0", "0"], "end": ["1", "2"], "parameter": "t"}
  }
}
```

For scalar surface integrals of the first kind:

```json
{
  "type": "surface_integral_scalar",
  "integrand": "z",
  "surface": {
    "components": {"x": "u", "y": "v", "z": "u+v"},
    "parameters": [
      {"variable": "u", "lower": "0", "upper": "1"},
      {"variable": "v", "lower": "0", "upper": "1"}
    ]
  }
}
```
