"""
Evaluate ASR model (base or fine-tuned) on test set.

This script evaluates a model and generates transcriptions.

Usage:
    # Evaluate base model
    python scripts/evaluate.py --config config/config.yaml --model_type base

    # Evaluate fine-tuned model
    python scripts/evaluate.py --config config/config.yaml --model_type finetuned
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from src.data import prepare_dataset
from src.evaluation import evaluate_model, generate_transcriptions
from src.models import ASRModelWithAdapters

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


def evaluate_base_model(config: dict, output_path: str):
    """
    Evaluate base model without adapters.

    Args:
        config: Configuration dictionary
        output_path: Path to save transcriptions
    """
    logger.info("Evaluating BASE model (no adapters)...")

    # Load model and processor
    model_name = config['model']['name']
    logger.info(f"Loading base model: {model_name}")

    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)

    # Load dataset
    logger.info("Loading dataset...")
    dataset = prepare_dataset(config, processor)
    test_dataset = dataset['test']

    # Set device
    device = torch.device(
        'cuda' if torch.cuda.is_available() and config['hardware']['device'] == 'cuda'
        else 'cpu'
    )
    logger.info(f"Using device: {device}")

    # Evaluate
    metrics, predictions, references = evaluate_model(
        model=model,
        processor=processor,
        dataset=test_dataset,
        device=device,
        batch_size=config['training']['per_device_eval_batch_size'],
        save_predictions=output_path,
    )

    # Print results
    logger.info("=" * 50)
    logger.info("BASE MODEL EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"WER: {metrics['wer']:.4f} ({metrics['wer']*100:.2f}%)")
    logger.info(f"CER: {metrics['cer']:.4f} ({metrics['cer']*100:.2f}%)")
    logger.info(f"Number of samples: {metrics['num_samples']}")
    logger.info(f"Transcriptions saved to: {output_path}")
    logger.info("=" * 50)

    return metrics


def evaluate_finetuned_model(config: dict, output_path: str, adapter_path: str = None):
    """
    Evaluate fine-tuned model with adapters.

    Args:
        config: Configuration dictionary
        output_path: Path to save transcriptions
        adapter_path: Path to adapter weights
    """
    logger.info("Evaluating FINE-TUNED model (with adapters)...")

    # Load model with adapters
    model_wrapper = ASRModelWithAdapters(config)
    model = model_wrapper.get_model()
    processor = model_wrapper.get_processor()

    # Load adapter weights if provided
    if adapter_path:
        logger.info(f"Loading adapter weights from: {adapter_path}")
        model_wrapper.load_adapters(adapter_path)

    # Load dataset
    logger.info("Loading dataset...")
    dataset = prepare_dataset(config, processor)
    test_dataset = dataset['test']

    # Set device
    device = torch.device(
        'cuda' if torch.cuda.is_available() and config['hardware']['device'] == 'cuda'
        else 'cpu'
    )
    logger.info(f"Using device: {device}")

    # Evaluate
    metrics, predictions, references = evaluate_model(
        model=model,
        processor=processor,
        dataset=test_dataset,
        device=device,
        batch_size=config['training']['per_device_eval_batch_size'],
        save_predictions=output_path,
    )

    # Print results
    logger.info("=" * 50)
    logger.info("FINE-TUNED MODEL EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"WER: {metrics['wer']:.4f} ({metrics['wer']*100:.2f}%)")
    logger.info(f"CER: {metrics['cer']:.4f} ({metrics['cer']*100:.2f}%)")
    logger.info(f"Number of samples: {metrics['num_samples']}")
    logger.info(f"Transcriptions saved to: {output_path}")
    logger.info("=" * 50)

    # Print trainable parameters
    logger.info("\nModel parameters:")
    model_wrapper.print_trainable_parameters()

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ASR model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["base", "finetuned"],
        required=True,
        help="Type of model to evaluate"
    )
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Path to adapter weights (for finetuned model)"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Path to save transcriptions"
    )

    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Determine output path
    if args.output_path is None:
        if args.model_type == "base":
            args.output_path = config['paths']['base_transcriptions']
        else:
            args.output_path = config['paths']['finetuned_transcriptions']

    # Evaluate
    if args.model_type == "base":
        metrics = evaluate_base_model(config, args.output_path)
    else:
        # Use default adapter path if not provided
        if args.adapter_path is None:
            args.adapter_path = config['paths']['adapter_model_dir']

        metrics = evaluate_finetuned_model(config, args.output_path, args.adapter_path)

    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
