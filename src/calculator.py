from pathlib import Path

from .integral_solver import IntegralSolver
from .latex_parser import LatexIntegralParser
from .pdf_writer import PdfWriter


class IntegralCalculator:
    def __init__(self, parser=None, solver=None, pdf_writer=None):
        self.parser = parser or LatexIntegralParser()
        self.solver = solver or IntegralSolver()
        self.pdf_writer = pdf_writer or PdfWriter()

    def calculate(self, image_path, save_pdf=True, tex_path="output.tex"):
        print("\n[1] OCR...")
        latex_text = self.parser.image_to_latex(image_path)
        print("LaTeX:", latex_text)

        print("\n[2] LLM parsing...")
        parsed = self.parser.parse_with_llm(latex_text)
        print("Parsed JSON:", parsed)

        print("\n[3] SymPy solving...")
        result = self.solver.solve(parsed)

        print("\n=== FINAL ANSWER ===")
        print(result)

        if save_pdf:
            self.pdf_writer.save_pdf(result, tex_path)

        return result

    def calculate_batch(self, image_paths, output_tex="output.tex"):
        results = []
        for index, image_path in enumerate(image_paths, start=1):
            image_path = Path(image_path)
            latex_text = ""
            parsed = None

            print(f"\n========== [{index}] {image_path} ==========")
            try:
                print("\n[1] OCR...")
                latex_text = self.parser.image_to_latex(str(image_path))
                print("LaTeX:", latex_text)

                print("\n[2] LLM parsing...")
                parsed = self.parser.parse_with_llm(latex_text)
                print("Parsed JSON:", parsed)

                print("\n[3] SymPy solving...")
                result = self.solver.solve(parsed)
                print("Answer:", result)

                results.append(
                    {
                        "index": index,
                        "image": str(image_path),
                        "latex_text": latex_text,
                        "parsed": parsed,
                        "result": result,
                        "success": True,
                        "error": None,
                    }
                )
            except Exception as exc:
                print("ERROR:", exc)
                results.append(
                    {
                        "index": index,
                        "image": str(image_path),
                        "latex_text": latex_text,
                        "parsed": parsed,
                        "result": None,
                        "success": False,
                        "error": str(exc),
                    }
                )

        self.pdf_writer.save_batch_pdf(results, output_tex)
        return results
