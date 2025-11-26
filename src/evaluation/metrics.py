"""
Metrics for ASR evaluation.

This module provides functions to compute:
- Word Error Rate (WER)
- Character Error Rate (CER)
- Other ASR metrics

WER and CER are computed using the Levenshtein distance.
"""

import logging
from typing import Dict, List, Optional, Union

import torch
import numpy as np
from jiwer import wer, cer
from transformers import Wav2Vec2Processor
from datasets import Dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


def calculate_wer(
    predictions: List[str],
    references: List[str],
    return_details: bool = False
) -> Union[float, Dict]:
    """
    Calculate Word Error Rate (WER).

    WER = (Substitutions + Deletions + Insertions) / Total Words in Reference

    Args:
        predictions: List of predicted transcriptions
        references: List of reference transcriptions
        return_details: If True, return detailed error breakdown

    Returns:
        WER score (float) or dictionary with details
    """
    if len(predictions) != len(references):
        raise ValueError("Number of predictions and references must match")

    # Filter out empty strings
    filtered_pairs = [
        (pred, ref) for pred, ref in zip(predictions, references)
        if ref.strip() != ""
    ]

    if not filtered_pairs:
        logger.warning("No valid reference texts found")
        return 0.0 if not return_details else {"wer": 0.0}

    predictions, references = zip(*filtered_pairs)

    # Calculate WER using jiwer
    wer_score = wer(references, predictions)

    if return_details:
        # Calculate additional statistics
        from jiwer import compute_measures
        measures = compute_measures(references, predictions)

        return {
            "wer": wer_score,
            "substitutions": measures["substitutions"],
            "deletions": measures["deletions"],
            "insertions": measures["insertions"],
            "hits": measures["hits"],
        }
    else:
        return wer_score


def calculate_cer(
    predictions: List[str],
    references: List[str],
) -> float:
    """
    Calculate Character Error Rate (CER).

    CER = (Substitutions + Deletions + Insertions) / Total Characters in Reference

    Args:
        predictions: List of predicted transcriptions
        references: List of reference transcriptions

    Returns:
        CER score (float)
    """
    if len(predictions) != len(references):
        raise ValueError("Number of predictions and references must match")

    # Filter out empty strings
    filtered_pairs = [
        (pred, ref) for pred, ref in zip(predictions, references)
        if ref.strip() != ""
    ]

    if not filtered_pairs:
        logger.warning("No valid reference texts found")
        return 0.0

    predictions, references = zip(*filtered_pairs)

    # Calculate CER using jiwer
    cer_score = cer(references, predictions)

    return cer_score


def decode_predictions(
    model,
    processor: Wav2Vec2Processor,
    batch: Dict[str, torch.Tensor],
    device: Union[str, torch.device] = "cuda"
) -> List[str]:
    """
    Decode model predictions to text.

    Args:
        model: ASR model
        processor: Wav2Vec2Processor for decoding
        batch: Batch of inputs
        device: Device to run inference on

    Returns:
        List of decoded transcriptions
    """
    model.eval()

    with torch.no_grad():
        # Move batch to device
        input_values = batch["input_values"].to(device)
        attention_mask = batch.get("attention_mask", None)

        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # Forward pass
        outputs = model(input_values, attention_mask=attention_mask)
        logits = outputs.logits

        # Get predicted ids (argmax)
        predicted_ids = torch.argmax(logits, dim=-1)

        # Decode to text
        transcriptions = processor.batch_decode(predicted_ids)

    return transcriptions


def compute_metrics(pred, processor: Wav2Vec2Processor):
    """
    Compute metrics for Trainer evaluation.

    This function is used as a callback during training for evaluation.

    Args:
        pred: Predictions object from Trainer
        processor: Wav2Vec2Processor for decoding

    Returns:
        Dictionary of metrics
    """
    pred_logits = pred.predictions
    pred_ids = np.argmax(pred_logits, axis=-1)

    # Replace -100 with pad_token_id in labels
    pred.label_ids[pred.label_ids == -100] = processor.tokenizer.pad_token_id

    # Decode predictions and labels
    pred_str = processor.batch_decode(pred_ids)
    label_str = processor.batch_decode(pred.label_ids, group_tokens=False)

    # Calculate WER
    wer_score = calculate_wer(pred_str, label_str)

    # Calculate CER
    cer_score = calculate_cer(pred_str, label_str)

    return {
        "wer": wer_score,
        "cer": cer_score,
    }


def evaluate_model(
    model,
    processor: Wav2Vec2Processor,
    dataset: Dataset,
    device: Union[str, torch.device] = "cuda",
    batch_size: int = 8,
    save_predictions: Optional[str] = None,
) -> Dict[str, float]:
    """
    Evaluate model on a dataset.

    Args:
        model: ASR model to evaluate
        processor: Wav2Vec2Processor for decoding
        dataset: Dataset to evaluate on
        device: Device to run inference on
        batch_size: Batch size for evaluation
        save_predictions: Optional path to save predictions

    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    model.to(device)

    all_predictions = []
    all_references = []

    # Create dataloader
    from torch.utils.data import DataLoader
    from src.data import DataCollatorCTCWithPadding

    data_collator = DataCollatorCTCWithPadding(processor=processor, padding=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=data_collator,
    )

    logger.info(f"Evaluating on {len(dataset)} samples...")

    # Iterate over batches
    for batch in tqdm(dataloader, desc="Evaluating"):
        # Decode predictions
        predictions = decode_predictions(model, processor, batch, device)
        all_predictions.extend(predictions)

        # Get references
        labels = batch["labels"]
        labels[labels == -100] = processor.tokenizer.pad_token_id
        references = processor.batch_decode(labels, group_tokens=False)
        all_references.extend(references)

    # Calculate metrics
    wer_score = calculate_wer(all_predictions, all_references)
    cer_score = calculate_cer(all_predictions, all_references)

    metrics = {
        "wer": wer_score,
        "cer": cer_score,
        "num_samples": len(dataset),
    }

    logger.info(f"Evaluation results: WER={wer_score:.4f}, CER={cer_score:.4f}")

    # Save predictions if requested
    if save_predictions:
        with open(save_predictions, 'w', encoding='utf-8') as f:
            for pred in all_predictions:
                f.write(pred + '\n')
        logger.info(f"Predictions saved to {save_predictions}")

    return metrics, all_predictions, all_references


def generate_transcriptions(
    model,
    processor: Wav2Vec2Processor,
    dataset: Dataset,
    output_path: str,
    device: Union[str, torch.device] = "cuda",
    batch_size: int = 8,
) -> List[str]:
    """
    Generate transcriptions for a dataset and save to file.

    Args:
        model: ASR model
        processor: Wav2Vec2Processor
        dataset: Dataset to transcribe
        output_path: Path to save transcriptions
        device: Device to run inference on
        batch_size: Batch size for inference

    Returns:
        List of transcriptions
    """
    logger.info(f"Generating transcriptions for {len(dataset)} samples...")

    # Evaluate and get predictions
    metrics, predictions, _ = evaluate_model(
        model,
        processor,
        dataset,
        device=device,
        batch_size=batch_size,
        save_predictions=output_path,
    )

    logger.info(f"Transcriptions saved to {output_path}")

    return predictions
