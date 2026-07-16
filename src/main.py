from dotenv import load_dotenv

from .common import collect_images


load_dotenv()


def build_vlm_layer(
    qwen_vl_model_path=None,
    qwen_vl_max_new_tokens=512,
):
    from .vlm import QwenVLLayer

    return QwenVLLayer(
        model_path=qwen_vl_model_path,
        max_new_tokens=qwen_vl_max_new_tokens,
    )


def run(image_path):
    from .calculator import IntegralCalculator

    calculator = IntegralCalculator()
    return calculator.calculate(image_path)


def _select_images(image_paths, indices=None):
    indices = list(indices or [])
    if not image_paths:
        raise FileNotFoundError("No image files found.")
    if len(indices) > 2:
        raise ValueError("Use at most two image numbers: start [end].")
    if any(index < 1 for index in indices):
        raise ValueError("image numbers must be greater than or equal to 1.")
    if any(index > len(image_paths) for index in indices):
        largest = max(indices)
        raise ValueError(
            f"image number {largest} is too large. Only {len(image_paths)} image(s) found."
        )
    if len(indices) == 2 and indices[0] > indices[1]:
        raise ValueError("start image number must be less than or equal to end image number.")

    if not indices:
        selected_indices = list(range(1, len(image_paths) + 1))
    elif len(indices) == 1:
        start = indices[0]
        selected_indices = list(range(start, len(image_paths) + 1))
    else:
        start, end = indices
        selected_indices = list(range(start, end + 1))

    selected_images = [image_paths[index - 1] for index in selected_indices]
    return selected_images, selected_indices


def _describe_selection(total, indices):
    if not indices:
        return "Running all images."
    if len(indices) == 1:
        return f"Running from image {indices[0]} to image {total}."
    return f"Running from image {indices[0]} to image {indices[1]}."


def run_batch(
    input_path="images",
    output_tex="output.tex",
    indices=None,
    votes=1,
    workers=1,
    write_output=True,
    qwen_vl_model_path=None,
    qwen_vl_max_new_tokens=512,
):
    image_paths = collect_images(input_path)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {input_path!r}.")
    if votes < 1:
        raise ValueError("votes must be greater than or equal to 1.")
    if workers < 1:
        raise ValueError("workers must be greater than or equal to 1.")

    selected_images, selected_indices = _select_images(image_paths, indices)
    print(f"Found {len(image_paths)} image(s).")
    print(_describe_selection(len(image_paths), list(indices or [])))
    print(f"Votes per image: {votes}; workers: {workers}.")
    if not write_output:
        print("Solve only: tex/pdf output disabled.")

    from .calculator import IntegralCalculator

    vlm_layer = build_vlm_layer(
        qwen_vl_model_path=qwen_vl_model_path,
        qwen_vl_max_new_tokens=qwen_vl_max_new_tokens,
    )
    print("Image-to-text engine: qwen-vl.")
    calculator = IntegralCalculator(vlm_layer=vlm_layer)
    return calculator.calculate_batch(
        selected_images,
        output_tex=output_tex,
        indices=selected_indices,
        votes=votes,
        workers=workers,
        write_output=write_output,
    )


def run_vlm_only(
    input_path="images",
    indices=None,
    qwen_vl_model_path=None,
    qwen_vl_max_new_tokens=512,
):
    image_paths = collect_images(input_path)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {input_path!r}.")

    selected_images, selected_indices = _select_images(image_paths, indices)
    print(f"Found {len(image_paths)} image(s).")
    print("VLM only.")
    print(_describe_selection(len(image_paths), list(indices or [])))

    vlm_layer = build_vlm_layer(
        qwen_vl_model_path=qwen_vl_model_path,
        qwen_vl_max_new_tokens=qwen_vl_max_new_tokens,
    )
    print("Image-to-text engine: qwen-vl.")

    from .vlm.runner import run_vlm_only as run_vlm_only_images

    return run_vlm_only_images(
        selected_images,
        indices=selected_indices,
        vlm_layer=vlm_layer,
    )


def run_extract_only(
    input_path="images",
    indices=None,
    qwen_vl_model_path=None,
    qwen_vl_max_new_tokens=512,
):
    image_paths = collect_images(input_path)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {input_path!r}.")

    selected_images, selected_indices = _select_images(image_paths, indices)
    print(f"Found {len(image_paths)} image(s).")
    print("VLM + problem extraction only.")
    print(_describe_selection(len(image_paths), list(indices or [])))

    from .problem_extraction.runner import run_extract_only as run_extract_only_images

    vlm_layer = build_vlm_layer(
        qwen_vl_model_path=qwen_vl_model_path,
        qwen_vl_max_new_tokens=qwen_vl_max_new_tokens,
    )
    print("Image-to-text engine: qwen-vl.")
    return run_extract_only_images(
        selected_images,
        indices=selected_indices,
        vlm_layer=vlm_layer,
    )


def run_parameterization_only(
    input_path="images",
    indices=None,
    qwen_vl_model_path=None,
    qwen_vl_max_new_tokens=512,
):
    image_paths = collect_images(input_path)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {input_path!r}.")

    selected_images, selected_indices = _select_images(image_paths, indices)
    print(f"Found {len(image_paths)} image(s).")
    print("VLM + problem extraction + parameterization only.")
    print(_describe_selection(len(image_paths), list(indices or [])))

    from .parameterization.runner import run_parameterization_only as run_parameterization_only_images

    vlm_layer = build_vlm_layer(
        qwen_vl_model_path=qwen_vl_model_path,
        qwen_vl_max_new_tokens=qwen_vl_max_new_tokens,
    )
    print("Image-to-text engine: qwen-vl.")
    return run_parameterization_only_images(
        selected_images,
        indices=selected_indices,
        vlm_layer=vlm_layer,
    )


if __name__ == "__main__":
    run_batch("images")
