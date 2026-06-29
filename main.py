import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Batch integral OCR calculator.")
    parser.add_argument(
        "start",
        nargs="?",
        type=int,
        default=1,
        help="Start from the nth image in natural filename order.",
    )
    parser.add_argument(
        "--input",
        default="images",
        help="Input image folder or a single image path.",
    )
    parser.add_argument(
        "--output",
        default="output.tex",
        help="Output tex path. latexmk will generate the matching PDF.",
    )
    parser.add_argument(
        "--votes",
        type=int,
        default=1,
        help="LLM parse/solve attempts per image. Majority answer is used.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Maximum parallel LLM attempts per image.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    from src.main import run_batch

    run_batch(
        args.input,
        args.output,
        start=args.start,
        votes=args.votes,
        workers=args.workers,
    )
