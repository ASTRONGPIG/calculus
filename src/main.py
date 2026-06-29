from dotenv import load_dotenv

from .image_utils import collect_images


load_dotenv()


def run(image_path):
    from .calculator import IntegralCalculator

    calculator = IntegralCalculator()
    return calculator.calculate(image_path)


def run_batch(input_path="images", output_tex="output.tex", start=1, votes=1, workers=1):
    image_paths = collect_images(input_path)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {input_path!r}.")
    if start < 1:
        raise ValueError("start must be greater than or equal to 1.")
    if votes < 1:
        raise ValueError("votes must be greater than or equal to 1.")
    if workers < 1:
        raise ValueError("workers must be greater than or equal to 1.")
    if start > len(image_paths):
        raise ValueError(
            f"start={start} is too large. Only {len(image_paths)} image(s) found."
        )

    selected_images = image_paths[start - 1:]
    print(f"Found {len(image_paths)} image(s).")
    print(f"Running from image {start} to image {len(image_paths)}.")
    print(f"Votes per image: {votes}; workers: {workers}.")

    from .calculator import IntegralCalculator

    calculator = IntegralCalculator()
    return calculator.calculate_batch(
        selected_images,
        output_tex=output_tex,
        start_index=start,
        votes=votes,
        workers=workers,
    )


if __name__ == "__main__":
    run_batch("images")
