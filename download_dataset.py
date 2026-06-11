import argparse
import logging
import os
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

try:
    import kagglehub
except ImportError:
    kagglehub = None


def download_amazon_reviews(output_dir: str = "data") -> str:
    """Download the Amazon Fine Food Reviews dataset using kagglehub."""
    if kagglehub is None:
        raise ImportError(
            "kagglehub is not installed. Install it with `pip install kagglehub` and configure your Kaggle credentials."
        )

    os.makedirs(output_dir, exist_ok=True)
    logger.info("Downloading Amazon Fine Food Reviews dataset to %s", output_dir)
    dataset_path = kagglehub.dataset_download("snap/amazon-fine-food-reviews", path=output_dir)
    dataset_path = Path(dataset_path)

    if dataset_path.suffix == ".zip":
        logger.info("Extracting dataset archive %s", dataset_path)
        with zipfile.ZipFile(dataset_path, "r") as archive:
            archive.extractall(output_dir)

    logger.info("Dataset download complete: %s", output_dir)
    return str(dataset_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the Amazon Fine Food Reviews dataset")
    parser.add_argument("--output-dir", default="data", help="Output directory for the dataset")
    args = parser.parse_args()

    download_amazon_reviews(args.output_dir)


if __name__ == "__main__":
    main()
