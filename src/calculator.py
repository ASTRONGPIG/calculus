from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import sympy as sp

from .modeling import LatexIntegralParser
from .output import PdfWriter
from .calculation import IntegralSolver


class IntegralCalculator:
    def __init__(self, parser=None, solver=None, pdf_writer=None, vlm_layer=None):
        self.parser = parser or LatexIntegralParser(vlm_layer=vlm_layer)
        self.solver = solver or IntegralSolver()
        self.pdf_writer = pdf_writer or PdfWriter()

    def calculate(self, image_path, save_pdf=True, tex_path="output.tex"):
        print("\n[1] VLM...")
        problem = self.parser.image_to_problem(image_path)
        latex_text = problem["latex"]
        text = problem["text"]
        print("LaTeX:", latex_text)
        if text:
            print("Text:", text)
        for warning in problem.get("warnings", []):
            print("VLM warning:", warning)

        print("\n[2] Problem extraction...")
        extracted = self.parser.extract_problem_result(problem)
        print("Type:", extracted["type"])
        if extracted["complete"]:
            extracted_latex = extracted["problem"]
            print("Problem:", extracted_latex)
        else:
            print("Problem: <incomplete>")
            if extracted["partial_problem"]:
                print("Partial problem:", extracted["partial_problem"])
            missing = ", ".join(extracted["missing_fields"] + extracted["ambiguous_fields"])
            raise ValueError(f"Problem extraction incomplete: {missing}")
        if extracted["missing_fields"]:
            print("Missing fields:", ", ".join(extracted["missing_fields"]))

        print("\n[3] Parameterization...")
        parameterized = self.parser.parameterize_problem_result(extracted)
        if parameterized["requires_parameterization"]:
            if parameterized["missing_fields"]:
                missing = ", ".join(parameterized["missing_fields"])
                raise ValueError(f"Parameterization incomplete: {missing}")
            modeling_problem = parameterized["modeling_problem"]
            print("Modeling problem:", modeling_problem)
        else:
            modeling_problem = extracted_latex
            print("Direct: no parameterization needed")

        print("\n[4] LLM modeling...")
        parsed = self.parser.parse_with_llm(modeling_problem, text, extracted["type"])
        print("Parsed JSON:", parsed)

        print("\n[5] SymPy calculation...")
        result = self.solver.solve(parsed)

        print("\n=== FINAL ANSWER ===")
        print(result)

        if save_pdf:
            self.pdf_writer.save_pdf(result, tex_path)

        return result

    def calculate_batch(
        self,
        image_paths,
        output_tex="output.tex",
        start_index=1,
        indices=None,
        votes=1,
        workers=1,
        write_output=True,
    ):
        if votes < 1:
            raise ValueError("votes must be greater than or equal to 1.")
        if workers < 1:
            raise ValueError("workers must be greater than or equal to 1.")

        results = []
        if indices is None:
            indices = range(start_index, start_index + len(image_paths))

        for index, image_path in zip(indices, image_paths):
            image_path = Path(image_path)
            latex_text = ""
            extracted_latex = ""
            modeling_problem = ""
            text = ""
            parsed = None
            problem = {}
            extracted = {}

            print(f"\n========== [{index}] {image_path} ==========")
            try:
                print("\n[1] VLM...")
                problem = self.parser.image_to_problem(str(image_path))
                latex_text = problem["latex"]
                text = problem["text"]
                print("LaTeX:", latex_text)
                if text:
                    print("Text:", text)
                for warning in problem.get("warnings", []):
                    print("VLM warning:", warning)

                print("\n[2] Problem extraction...")
                extracted = self.parser.extract_problem_result(problem)
                print("Type:", extracted["type"])
                if extracted["complete"]:
                    extracted_latex = extracted["problem"]
                    print("Problem:", extracted_latex)
                else:
                    print("Problem: <incomplete>")
                    if extracted["partial_problem"]:
                        extracted_latex = extracted["partial_problem"]
                        print("Partial problem:", extracted["partial_problem"])
                    missing = ", ".join(extracted["missing_fields"] + extracted["ambiguous_fields"])
                    raise ValueError(f"Problem extraction incomplete: {missing}")
                if extracted["missing_fields"]:
                    print("Missing fields:", ", ".join(extracted["missing_fields"]))

                print("\n[3] Parameterization...")
                parameterized = self.parser.parameterize_problem_result(extracted)
                if parameterized["requires_parameterization"]:
                    if parameterized["missing_fields"]:
                        missing = ", ".join(parameterized["missing_fields"])
                        raise ValueError(f"Parameterization incomplete: {missing}")
                    modeling_problem = parameterized["modeling_problem"]
                    print("Modeling problem:", modeling_problem)
                else:
                    modeling_problem = extracted_latex
                    print("Direct: no parameterization needed")

                print("\n[4] LLM modeling...")
                vote_result = self._solve_with_votes(
                    modeling_problem,
                    text,
                    votes,
                    workers,
                    extracted["type"],
                )
                parsed = vote_result["parsed"]
                result = vote_result["result"]
                print("Parsed JSON:", parsed)

                print("\n[5] SymPy calculation...")
                print(
                    f"Votes: {vote_result['vote_count']}/{votes} "
                    f"(successes: {vote_result['success_count']})"
                )
                print("Answer:", result)

                results.append(
                    {
                        "index": index,
                        "image": str(image_path),
                        "latex_text": latex_text,
                        "extracted_latex": extracted_latex,
                        "extracted_type": extracted.get("type"),
                        "extraction_missing_fields": extracted.get("missing_fields", []),
                        "modeling_problem": modeling_problem,
                        "extracted_type": extracted["type"],
                        "extraction_missing_fields": extracted["missing_fields"],
                        "text": text,
                        "vlm_warnings": problem.get("warnings", []),
                        "parsed": parsed,
                        "result": result,
                        "success": True,
                        "vote_count": vote_result["vote_count"],
                        "success_count": vote_result["success_count"],
                        "error": None,
                    }
                )
            except Exception as exc:
                print("ERROR:", exc)
                error_type = type(exc).__name__
                error_message = "timeout" if isinstance(exc, TimeoutError) else str(exc)
                results.append(
                    {
                        "index": index,
                        "image": str(image_path),
                        "latex_text": latex_text,
                        "extracted_latex": extracted_latex,
                        "modeling_problem": modeling_problem,
                        "text": text,
                        "vlm_warnings": problem.get("warnings", []),
                        "parsed": parsed,
                        "result": None,
                        "success": False,
                        "error_type": error_type,
                        "error": error_message,
                    }
                )

        if write_output:
            self.pdf_writer.save_batch_pdf(results, output_tex)
        return results

    def _solve_with_votes(self, latex_text, text, votes, workers, problem_type=None):
        if votes == 1:
            parsed, result = self._parse_and_solve(latex_text, text, problem_type)
            return {
                "parsed": parsed,
                "result": result,
                "vote_count": 1,
                "success_count": 1,
            }

        attempts = []
        max_workers = min(workers, votes)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    self._parse_and_solve_attempt,
                    latex_text,
                    text,
                    problem_type,
                )
                for _ in range(votes)
            ]
            for future in as_completed(futures):
                attempts.append(future.result())

        successes = [attempt for attempt in attempts if attempt["success"]]
        if not successes:
            errors = "; ".join(attempt["error"] for attempt in attempts[:3])
            raise ValueError(f"No successful vote attempts. {errors}")

        groups = self._group_equivalent_results(successes)
        best_group = max(groups, key=lambda group: len(group))
        threshold = votes // 2 + 1
        if len(best_group) < threshold:
            raise ValueError(
                "No majority answer. "
                f"Best vote count was {len(best_group)}/{votes}; "
                f"successful attempts: {len(successes)}/{votes}."
            )

        winner = best_group[0]
        return {
            "parsed": winner["parsed"],
            "result": winner["result"],
            "vote_count": len(best_group),
            "success_count": len(successes),
        }

    def _parse_and_solve_attempt(self, latex_text, text, problem_type=None):
        try:
            parsed, result = self._parse_and_solve(latex_text, text, problem_type)
            return {
                "success": True,
                "parsed": parsed,
                "result": result,
                "error": None,
            }
        except Exception as exc:
            return {
                "success": False,
                "parsed": None,
                "result": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _parse_and_solve(self, latex_text, text, problem_type=None):
        parsed = self.parser.parse_with_llm(latex_text, text, problem_type)
        result = self.solver.solve(parsed)
        return parsed, result

    def _group_equivalent_results(self, attempts):
        groups = []
        for attempt in attempts:
            for group in groups:
                if self._results_equivalent(attempt["result"], group[0]["result"]):
                    group.append(attempt)
                    break
            else:
                groups.append([attempt])
        return groups

    @staticmethod
    def _results_equivalent(left, right):
        try:
            difference = sp.simplify(left - right)
            if difference == 0:
                return True
            equals = difference.equals(0)
            return bool(equals)
        except Exception:
            return str(left) == str(right)
