# Integral VLM Calculator

A small batch integral calculator. It reads images from `images/`, uses local `Qwen2.5-VL-3B-Instruct` on GPU to transcribe formulas and visible problem text, extracts the problem with an LLM, optionally parameterizes manifold integrals, models them as ordinary integrals, solves with SymPy, and writes results to `output.pdf`.

## Structure

```text
main.py              Thin command-line entry point
src/main.py          App entry functions
src/pipeline.py      Global workflow for all layers and output
src/vlm/             Local Qwen2.5-VL image-to-text layer
src/problem_extraction/
                    LLM problem-extraction layer
src/problem_extraction/validation.py
                    SymPy validation for integrand and ordinary bounds
src/parameterization/
                    Manifold integral parameterization layer
src/parameterization/validation.py
                    SymPy validation for components and parameter bounds
src/parameterization/tools/
                    Local parameterization tools, one method per file
src/modeling/        Deterministic modeling and Gram-matrix standardization
src/calculation/     SymPy calculation layer
src/calculation/solver.py
                    Final integral solver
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

Run through deterministic modeling and print the fourth-layer JSON without
calling SymPy or writing tex/pdf:

```powershell
python main.py --model-only
python main.py 18 19 --model-only
```

Run the full calculation without writing tex/pdf:

```powershell
python main.py 18 19 --solve-only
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
  -> src/pipeline.py
  -> VLM image-to-text
  -> denoise / extract problem
  -> parameterize selected problems
  -> deterministic modeling as ordinary integral JSON
  -> SymPy calculation
  -> terminal / PDF output
```

Layer responsibilities:

```text
src/pipeline.py
  Coordinates all layers, batch error handling, terminal logs, and PDF output.

src/vlm/
  Reads an image and returns latex, text, and raw_text.
  It does not classify, extract, parameterize, or solve.

src/problem_extraction/
  Uses latex + text from the VLM layer to extract the complete problem.
  Returns structured problem JSON with both printable text and calculation fields.
  validation.py normalizes and checks integrand and bounds with SymPy.
  Local schema validation retries failed extraction up to three total attempts.

src/parameterization/
  Parameterizes manifold_integral_scalar problems.
  validation.py normalizes and checks parameters, components, and bounds with SymPy.
  Ordinary one-variable and multiple integrals pass through unchanged.

src/modeling/
  Does not call an LLM.
  Converts structured ordinary integrals directly into multiple_integral JSON.
  Converts parameterized manifold integrals with the Gram determinant factor.

src/calculation/
  Uses solver.py to compute the final integral with SymPy.
  Input is the fourth-layer structured multiple_integral JSON.
  It enforces timeout and simplifies the result.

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

Layer output data shapes:

Second layer, `src/problem_extraction/`:

```json
{
  "type": "indefinite_integral | definite_integral | multiple_integral | manifold_integral_scalar | unsupported",
  "problem": "TeX text fragment for output",
  "integrand": "python/sympy expression or null",
  "variables": ["x"],
  "bounds": "structured bounds or null",
  "region": "structured region or null",
  "domain": "manifold/domain description or null",
  "complete": true,
  "missing_fields": [],
  "ambiguous_fields": []
}
```

Third layer, `src/parameterization/`:

```json
{
  "requires_parameterization": true,
  "method": "tool | explicit | unsupported",
  "tool": "line_segment or null",
  "dimension": 1,
  "coordinate_count": 2,
  "parameterization": {
    "parameters": ["t"],
    "components": {"x": "t", "y": "t**2"},
    "bounds": [{"variable": "t", "lower": "0", "upper": "1"}]
  },
  "missing_fields": []
}
```

Fourth layer, `src/modeling/`:

```json
{
  "type": "multiple_integral",
  "strategy": "direct | gram_manifold",
  "integrand": "python/sympy expression",
  "integrals": [
    {"variable": "x", "lower": "0", "upper": "1"}
  ],
  "missing_info": []
}
```

Modeling/calculation JSON types:

```text
multiple_integral
unsupported
```

For parameterized manifold integrals, the modeling layer substitutes the
parameterization into the integrand and multiplies by
`sqrt(det(J.T * J))`, where `J` is the Jacobian of the parameterization.

## Notes

- Supported image formats: `.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`.
- Files are processed in natural filename order, such as `image1`, `image2`, `image10`.
- PDF generation requires `latexmk`.
- SymPy calculation is limited to 90 seconds per attempt.
- Final answers are simplified before printing or writing.
- The VLM layer requires CUDA. If `torch.cuda.is_available()` is false, it fails fast.
- Failed problems are marked as `Problem n failure`.
