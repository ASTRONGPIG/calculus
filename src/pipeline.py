from pathlib import Path

from .calculation import IntegralSolver
from .common import format_json
from .modeling import model_problem
from .output import PdfWriter
from .parameterization import ParameterizationLayer
from .parameterization.formatting import format_parameterization_report
from .problem_extraction import ProblemExtractor
from .problem_extraction.formatting import format_extraction_json
from .vlm import QwenVLLayer


class IntegralPipeline:
    """Coordinate the complete image-to-answer workflow."""

    def __init__(
        self,
        api_key=None,
        base_url=None,
        model="DeepSeek-V4-Flash",
        vlm_layer=None,
        extractor=None,
        parameterizer=None,
        solver=None,
        pdf_writer=None,
    ):
        self.vlm_layer = vlm_layer or QwenVLLayer()
        self.extractor = extractor or ProblemExtractor(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        self.parameterizer = parameterizer or ParameterizationLayer(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
        self.solver = solver or IntegralSolver()
        self.pdf_writer = pdf_writer or PdfWriter()

    def calculate(self, image_path, save_pdf=True, tex_path="output.tex"):
        item = self._calculate_image(image_path)
        if item["success"]:
            result = item["result"]
            print("\n=== FINAL ANSWER ===")
            print(result)
            if save_pdf:
                self.pdf_writer.save_pdf(result, tex_path)
            return result

        print("\n=== FINAL ERROR ===")
        print(item["error"])
        if save_pdf:
            item["index"] = 1
            self.pdf_writer.save_batch_pdf([item], tex_path)
        return item

    def calculate_batch(
        self,
        image_paths,
        output_tex="output.tex",
        start_index=1,
        indices=None,
        write_output=True,
    ):
        if indices is None:
            indices = range(start_index, start_index + len(image_paths))

        results = []
        for index, image_path in zip(indices, image_paths):
            image_path = Path(image_path)
            item = self._new_item(image_path)
            print(f"\n========== [{index}] {image_path} ==========")
            try:
                item = self._calculate_image(image_path, item)
                item["index"] = index
                results.append(item)
            except Exception as exc:
                print("ERROR:", exc)
                results.append(self._failure_item(index, item, exc))

        if write_output:
            self.pdf_writer.save_batch_pdf(results, output_tex)
        return results

    def _calculate_image(self, image_path, item=None):
        item = item or self._new_item(image_path)
        print("\n[1] VLM...")
        vlm_output = self.vlm_layer.read_image(image_path).to_problem_dict()
        latex_text = vlm_output["latex"]
        text = vlm_output["text"]
        item.update(
            latex_text=latex_text,
            text=text,
            vlm_warnings=vlm_output.get("warnings", []),
        )
        print("LaTeX:", latex_text)
        if text:
            print("Text:", text)
        for warning in vlm_output.get("warnings", []):
            print("VLM warning:", warning)

        print("\n[2] Problem extraction...")
        extracted = self.extractor.extract_result(vlm_output)
        print("Structured JSON:")
        print(format_extraction_json(extracted))
        if not extracted["complete"]:
            print("Problem: <incomplete>")
            if extracted["partial_problem"]:
                print("Partial problem:", extracted["partial_problem"])
            missing = extracted["missing_fields"] + extracted["ambiguous_fields"]
            raise ValueError(f"Problem extraction incomplete: {', '.join(missing)}")
        extracted_latex = extracted["problem"]
        item.update(
            extracted_latex=extracted_latex,
            extracted_type=extracted["type"],
            extraction_missing_fields=extracted["missing_fields"],
        )
        print("Problem:", extracted_latex)

        print("\n[3] Parameterization...")
        parameterized = self.parameterizer.parameterize(extracted)
        if parameterized["requires_parameterization"]:
            print(format_parameterization_report(parameterized))
            if parameterized["missing_fields"]:
                missing = ", ".join(parameterized["missing_fields"])
                error = parameterized.get("error") or f"Parameterization incomplete: {missing}"
                error_type = parameterized.get("error_type") or "ParameterizationIncomplete"
                print(f"Error result: {error_type}: {error}")
                item.update(
                    modeling_problem=parameterized.get("modeling_problem", ""),
                    success=False,
                    error_type=error_type,
                    error=error,
                )
                return item
            parameterized_for_modeling = parameterized
            modeling_problem = parameterized.get("modeling_problem", "")
        else:
            print("Direct: no parameterization needed")
            parameterized_for_modeling = None
            modeling_problem = extracted_latex
        item["modeling_problem"] = modeling_problem

        print("\n[4] Modeling...")
        structured_problem = model_problem(extracted, parameterized_for_modeling)
        item["parsed"] = structured_problem
        print("Structured JSON:")
        print(format_json(structured_problem))

        print("\n[5] SymPy calculation...")
        result = self.solver.solve(structured_problem)
        print("Answer:", result)

        item.update(result=result, success=True)
        return item

    @staticmethod
    def _new_item(image_path):
        return {
            "image": str(image_path),
            "latex_text": "",
            "extracted_latex": "",
            "modeling_problem": "",
            "text": "",
            "vlm_warnings": [],
            "parsed": None,
            "result": None,
            "success": False,
            "error": None,
        }

    @staticmethod
    def _failure_item(index, item, exc):
        item.update(
            index=index,
            success=False,
            error_type=type(exc).__name__,
            error="timeout" if isinstance(exc, TimeoutError) else str(exc),
        )
        return item
