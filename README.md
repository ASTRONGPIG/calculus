# Integral OCR Calculator

A small batch integral calculator. It reads images from `images/`, converts each integral image to LaTeX, asks an LLM to parse it into JSON, solves it with SymPy, and writes all answers into one `output.pdf`.

## Structure

```text
main.py              Thin entry point
src/main.py          App entry functions
src/calculator.py    Batch workflow
src/image_utils.py   Image collection and natural sorting
src/latex_parser.py  OCR and LLM parsing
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
