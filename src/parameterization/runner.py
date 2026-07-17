from ..vlm import QwenVLLayer
from ..problem_extraction import ProblemExtractor
from ..problem_extraction.formatting import format_extraction_json
from .formatting import format_parameterization_report
from .parameterizer import ParameterizationLayer


def run_parameterization_only(image_paths, indices=None, vlm_layer=None):
    vlm = vlm_layer or QwenVLLayer()
    extractor = ProblemExtractor()
    parameterizer = ParameterizationLayer()
    results = []
    if indices is None:
        indices = range(1, len(image_paths) + 1)

    for index, image_path in zip(indices, image_paths):
        print(f"\n========== PARAM [{index}] {image_path} ==========")
        vlm_result = vlm.read_image(image_path).to_problem_dict()
        print("[1] First-layer LaTeX:")
        print(vlm_result.get("latex") or "")
        if vlm_result.get("text"):
            print("First-layer Text:")
            print(vlm_result["text"])

        print("\n[2] Extracted Problem:")
        extracted = extractor.extract_result(vlm_result)
        print("Structured JSON:")
        print(format_extraction_json(extracted))
        if not extracted["complete"]:
            print("Problem: <incomplete>")
            if extracted["partial_problem"]:
                print("Partial problem:")
                print(extracted["partial_problem"])
            if extracted["missing_fields"]:
                print("Missing fields:", ", ".join(extracted["missing_fields"]))
            results.append({"index": index, "complete": False, "extracted": extracted})
            continue

        print("\n[3] Parameterization:")
        parameterized = parameterizer.parameterize(extracted)
        if not parameterized["requires_parameterization"]:
            print("Direct: no parameterization needed")
        elif parameterized["missing_fields"]:
            print("Parameterization: <incomplete>")
            print(format_parameterization_report(parameterized))
            print("Missing fields:", ", ".join(parameterized["missing_fields"]))
        else:
            print(format_parameterization_report(parameterized))

        results.append(
            {
                "index": index,
                "complete": True,
                "extracted": extracted,
                "parameterized": parameterized,
            }
        )
    return results
