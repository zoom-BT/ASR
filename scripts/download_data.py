"""
Download and prepare the ASR Fellowship Challenge Dataset.

This script downloads the dataset from HuggingFace Hub
and prepares it for training.

Usage:
    python scripts/download_data.py --config config/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from huggingface_hub import snapshot_download

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def download_dataset(config: dict):
    """
    Download dataset from HuggingFace Hub.

    Args:
        config: Configuration dictionary
    """
    repo_id = config['data']['repo_id']
    repo_type = config['data']['repo_type']
    local_dir = config['data']['local_dir']

    logger.info(f"Downloading dataset from {repo_id}...")
    logger.info(f"Saving to: {local_dir}")

    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            local_dir=local_dir,
            resume_download=True,
        )

        logger.info("Dataset downloaded successfully!")

    except Exception as e:
        logger.error(f"Error downloading dataset: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Download ASR Fellowship Challenge Dataset"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )

    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Download dataset
    download_dataset(config)


if __name__ == "__main__":
    main()
