from .extractor import ProblemExtractor
from .formatting import format_extraction_json
from ..vlm import QwenVLLayer


def run_extract_only(image_paths, indices=None, vlm_layer=None):
    vlm = vlm_layer or QwenVLLayer()
    extractor = ProblemExtractor()
    results = []
    if indices is None:
        indices = range(1, len(image_paths) + 1)

    for index, image_path in zip(indices, image_paths):
        print(f"\n========== EXTRACT [{index}] {image_path} ==========")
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
        if extracted["complete"]:
            print("Problem:")
            print(extracted["problem"])
        else:
            print("Problem: <incomplete>")
            if extracted["partial_problem"]:
                print("Partial problem:")
                print(extracted["partial_problem"])
        if extracted["missing_fields"]:
            print("Missing fields:", ", ".join(extracted["missing_fields"]))
        if extracted["ambiguous_fields"]:
            print("Ambiguous fields:", ", ".join(extracted["ambiguous_fields"]))

        results.append(
            {
                "index": index,
                "image": str(image_path),
                "latex": vlm_result.get("latex") or "",
                "text": vlm_result.get("text") or "",
                "type": extracted["type"],
                "problem": extracted["problem"],
                "partial_problem": extracted["partial_problem"],
                "integrand": extracted["integrand"],
                "variables": extracted["variables"],
                "bounds": extracted["bounds"],
                "normalized_measure": extracted["normalized_measure"],
                "dimension": extracted["dimension"],
                "domain": extracted["domain"],
                "region": extracted["region"],
                "complete": extracted["complete"],
                "missing_fields": extracted["missing_fields"],
                "ambiguous_fields": extracted["ambiguous_fields"],
                "confidence": extracted["confidence"],
                "attempt": extracted["attempt"],
                "attempts": extracted["attempts"],
                "vlm_warnings": vlm_result.get("warnings", []),
            }
        )
    return results
