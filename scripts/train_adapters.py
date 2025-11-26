"""
Train adapters on ASR Fellowship Challenge Dataset.

This script fine-tunes adapter modules while keeping
the base model frozen.

Usage:
    python scripts/train_adapters.py --config config/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import torch

from src.data import prepare_dataset
from src.models import ASRModelWithAdapters
from src.training import train_model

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


def main():
    parser = argparse.ArgumentParser(
        description="Train adapters for ASR"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )

    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Set device
    device = torch.device(
        'cuda' if torch.cuda.is_available() and config['hardware']['device'] == 'cuda'
        else 'cpu'
    )
    logger.info(f"Using device: {device}")

    # Load model with adapters
    logger.info("Loading model with adapters...")
    model_wrapper = ASRModelWithAdapters(config)
    model = model_wrapper.get_model()
    processor = model_wrapper.get_processor()

    # Print model info
    logger.info("\n" + "=" * 50)
    logger.info("MODEL CONFIGURATION")
    logger.info("=" * 50)
    logger.info(f"Base model: {config['model']['name']}")
    logger.info(f"Adapter type: {config['adapter']['type']}")
    logger.info(f"Reduction factor: {config['adapter']['bottleneck']['reduction_factor']}")
    model_wrapper.print_trainable_parameters()
    logger.info("=" * 50 + "\n")

    # Load and prepare dataset
    logger.info("Loading and preparing dataset...")
    dataset = prepare_dataset(
        config,
        processor,
        num_proc=config['training'].get('dataloader_num_workers', 4)
    )

    logger.info(f"Dataset splits: {dataset}")
    logger.info(f"Train samples: {len(dataset['train'])}")
    logger.info(f"Validation samples: {len(dataset['validation'])}")
    logger.info(f"Test samples: {len(dataset['test'])}")

    # Train
    logger.info("\n" + "=" * 50)
    logger.info("STARTING TRAINING")
    logger.info("=" * 50 + "\n")

    trainer = train_model(
        model=model,
        processor=processor,
        train_dataset=dataset['train'],
        eval_dataset=dataset['validation'],
        config=config,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )

    # Save adapter weights
    logger.info("\n" + "=" * 50)
    logger.info("SAVING ADAPTER WEIGHTS")
    logger.info("=" * 50)

    adapter_output_dir = config['paths']['adapter_model_dir']
    model_wrapper.save_adapters(adapter_output_dir)
    logger.info(f"Adapters saved to: {adapter_output_dir}")

    # Save base model (for submission)
    base_output_dir = config['paths']['base_model_dir']
    model_wrapper.save_base_model(base_output_dir)
    logger.info(f"Base model saved to: {base_output_dir}")

    logger.info("\n" + "=" * 50)
    logger.info("TRAINING COMPLETE!")
    logger.info("=" * 50)
    logger.info("\nNext steps:")
    logger.info(f"1. Evaluate base model: python scripts/evaluate.py --model_type base")
    logger.info(f"2. Evaluate fine-tuned model: python scripts/evaluate.py --model_type finetuned")
    logger.info(f"3. Generate report: python scripts/generate_report.py")


if __name__ == "__main__":
    main()
