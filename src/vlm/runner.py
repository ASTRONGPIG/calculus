from .layer import QwenVLLayer


def run_vlm_only(image_paths, indices=None, vlm_layer=None):
    vlm = vlm_layer or QwenVLLayer()
    results = []
    if indices is None:
        indices = range(1, len(image_paths) + 1)

    for index, image_path in zip(indices, image_paths):
        print(f"\n========== VLM [{index}] {image_path} ==========")
        result = vlm.read_image(image_path).to_problem_dict()
        print("Image:", result["image"])
        print("LaTeX:")
        print(result["latex"])
        if result["text"]:
            print("Text:")
            print(result["text"])
        if result["warnings"]:
            print("Warnings:", ", ".join(result["warnings"]))
        results.append(result)
    return results
