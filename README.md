# Integral VLM Calculator

A small batch integral calculator. It reads images from `images/`, uses local `Qwen2.5-VL-3B-Instruct` on GPU to transcribe formulas and visible problem text, extracts the problem with an LLM, optionally parameterizes manifold integrals, solves with SymPy, and writes results to `output.pdf`.

## Structure

```text
main.py              Thin command-line entry point
src/main.py          App entry functions
src/calculator.py    Batch workflow
src/vlm/             Local Qwen2.5-VL image-to-text layer
src/problem_extraction/
                    LLM problem-extraction layer
src/parameterization/
                    Manifold integral parameterization layer
src/modeling/        LLM modeling parser
src/calculation/     SymPy calculation layer
src/output/          output.tex / output.pdf writer
src/common/          Shared JSON parsing and image collection helpers
images/              Input images
```

## Usage

Configure `.env` for the LLM layers:

```text
API_KEY=your_api_key
API_URL=your_api_base_url
```

Run all images:

```powershell
python main.py
```

Run from the nth image:

```powershell
python main.py 18
```

Run a closed range:

```powershell
python main.py 18 19
```

Run only the VLM image-to-text layer:

```powershell
python main.py --vlm-only
python main.py 18 --vlm-only
```

Run VLM plus problem extraction:

```powershell
python main.py --extract-only
python main.py 18 19 --extract-only
```

Run VLM, problem extraction, and parameterization:

```powershell
python main.py --param-only
python main.py 18 19 --param-only
```

Run the full calculation without writing tex/pdf:

```powershell
python main.py 18 19 --solve-only
```

Use majority voting for unstable LLM parsing:

```powershell
python main.py 18 --votes 5 --workers 3
```

The default local VLM path is:

```text
E:\AI\Models\Qwen2.5-VL-3B-Instruct
```

Override it when needed:

```powershell
python main.py --vlm-only --qwen-vl-model-path "E:\AI\Models\Qwen2.5-VL-3B-Instruct"
```

## Pipeline

```text
image
  -> VLM image-to-text
  -> denoise / extract problem
  -> parameterize selected problems
  -> model as computable JSON
  -> SymPy calculation
  -> terminal / PDF output
```

Layer responsibilities:

```text
src/vlm/
  Reads an image and returns latex, text, and raw_text.
  It does not classify, extract, parameterize, or solve.

src/problem_extraction/
  Uses latex + text from the VLM layer to extract the complete problem.
  The LLM returns type, problem, complete, missing_fields, and ambiguous_fields.
  Local code only checks the JSON-level completion report; it does not judge domain semantics.

src/parameterization/
  Parameterizes manifold_integral_scalar problems.
  Ordinary one-variable and multiple integrals pass through unchanged.

src/modeling/
  Converts the extracted or parameterized problem into computable JSON.

src/calculation/
  Dispatches JSON by type, computes with SymPy, enforces timeout, and simplifies.

src/output/
  Writes terminal/PDF-oriented output. Batch PDFs include both problem and answer.
```

Supported extracted problem types:

```text
indefinite_integral
definite_integral
multiple_integral
manifold_integral_scalar
unsupported
```

Calculation-layer JSON types:

```text
multiple_integral
line_integral_scalar
surface_integral_scalar
unsupported
```

## Notes

- Supported image formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`.
- Files are processed in natural filename order, such as `image1`, `image2`, `image10`.
- PDF generation requires `latexmk`.
- SymPy calculation is limited to 90 seconds per attempt.
- Final answers are simplified before printing or writing.
- The VLM layer requires CUDA. If `torch.cuda.is_available()` is false, it fails fast.
- Failed problems are marked as `Problem n failure`.
