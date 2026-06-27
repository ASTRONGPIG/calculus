from dotenv import load_dotenv

from .calculator import IntegralCalculator
from .image_utils import collect_images


load_dotenv()


def run(image_path):
    calculator = IntegralCalculator()
    return calculator.calculate(image_path)


def run_batch(input_path="images", output_tex="output.tex"):
    calculator = IntegralCalculator()
    image_paths = collect_images(input_path)
    if not image_paths:
        raise FileNotFoundError(f"No image files found in {input_path!r}.")

    print(f"Found {len(image_paths)} image(s).")
    return calculator.calculate_batch(image_paths, output_tex=output_tex)


if __name__ == "__main__":
    run_batch("images")
