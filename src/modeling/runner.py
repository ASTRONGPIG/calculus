from ..common import format_json
from ..parameterization import ParameterizationLayer
from ..parameterization.formatting import format_parameterization_report
from ..problem_extraction import ProblemExtractor
from ..problem_extraction.formatting import format_extraction_json
from ..vlm import QwenVLLayer
from .standardizer import model_problem


def run_modeling_only(
    image_paths,
    indices=None,
    vlm_layer=None,
    extractor=None,
    parameterizer=None,
):
    vlm = vlm_layer or QwenVLLayer()
    extractor = extractor or ProblemExtractor()
    parameterizer = parameterizer or ParameterizationLayer()
    results = []
    if indices is None:
        indices = range(1, len(image_paths) + 1)

    for index, image_path in zip(indices, image_paths):
        print(f"\n========== MODEL [{index}] {image_path} ==========")

        print("[1] First-layer output:")
        vlm_result = vlm.read_image(image_path).to_problem_dict()
        print("LaTeX:", vlm_result.get("latex") or "")
        if vlm_result.get("text"):
            print("Text:", vlm_result["text"])

        print("\n[2] Problem extraction:")
        extracted = extractor.extract_result(vlm_result)
        print("Structured JSON:")
        print(format_extraction_json(extracted))
        if not extracted["complete"]:
            results.append(
                {
                    "index": index,
                    "complete": False,
                    "stage": "problem_extraction",
                    "extracted": extracted,
                    "parameterized": None,
                    "modeled": None,
                }
            )
            continue

        print("\n[3] Parameterization:")
        parameterized = parameterizer.parameterize(extracted)
        if parameterized["requires_parameterization"]:
            print(format_parameterization_report(parameterized))
            if parameterized["missing_fields"]:
                results.append(
                    {
                        "index": index,
                        "complete": False,
                        "stage": "parameterization",
                        "extracted": extracted,
                        "parameterized": parameterized,
                        "modeled": None,
                    }
                )
                continue
            parameterized_for_modeling = parameterized
        else:
            print("Direct: no parameterization needed")
            parameterized_for_modeling = None

        print("\n[4] Modeling:")
        modeled = model_problem(extracted, parameterized_for_modeling)
        print("Structured JSON:")
        print(format_json(modeled))
        results.append(
            {
                "index": index,
                "complete": modeled.get("type") != "unsupported",
                "stage": "modeling",
                "extracted": extracted,
                "parameterized": parameterized,
                "modeled": modeled,
            }
        )

    return results
