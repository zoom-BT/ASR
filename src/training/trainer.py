"""
Training module for adapter-based fine-tuning.

This module provides custom trainer classes and functions for
training ASR models with adapters.
"""

import logging
import os
from pathlib import Path
from typing import Dict, Optional, Union

import torch
from transformers import (
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from transformers.trainer_utils import get_last_checkpoint

from src.data import DataCollatorCTCWithPadding
from src.evaluation import compute_metrics

logger = logging.getLogger(__name__)


class AdapterTrainer(Trainer):
    """
    Custom Trainer for adapter-based fine-tuning.

    This trainer extends the HuggingFace Trainer with:
    - Verification that base model stays frozen
    - Custom logging for adapter training
    - Adapter-specific checkpointing
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Verify base model is frozen
        self._verify_frozen_base()

    def _verify_frozen_base(self):
        """Verify that base model parameters are frozen."""
        frozen_params = []
        trainable_params = []

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                trainable_params.append(name)
            else:
                frozen_params.append(name)

        logger.info(f"Frozen parameters: {len(frozen_params)}")
        logger.info(f"Trainable parameters: {len(trainable_params)}")

        if len(trainable_params) == 0:
            logger.warning("WARNING: No trainable parameters found!")

        # Check if any base parameters are trainable
        base_trainable = [
            name for name in trainable_params
            if 'adapter' not in name.lower()
        ]

        if base_trainable:
            logger.warning(f"WARNING: Base model parameters are trainable: {base_trainable}")
            raise ValueError("Base model parameters must be frozen!")

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """
        Save only adapter weights, not the entire model.

        Args:
            output_dir: Directory to save adapter weights
            _internal_call: Whether this is called internally
        """
        if output_dir is None:
            output_dir = self.args.output_dir

        os.makedirs(output_dir, exist_ok=True)

        # Save only trainable (adapter) parameters
        adapter_state_dict = {
            name: param
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        # Save adapter weights
        adapter_path = os.path.join(output_dir, "adapter_model.pt")
        torch.save(adapter_state_dict, adapter_path)
        logger.info(f"Adapter weights saved to {adapter_path}")

        # Save processor
        if hasattr(self, 'processor') and self.processor is not None:
            self.processor.save_pretrained(output_dir)

        # Save training arguments
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))


def create_training_arguments(config: Dict) -> TrainingArguments:
    """
    Create TrainingArguments from config.

    Args:
        config: Configuration dictionary

    Returns:
        TrainingArguments instance
    """
    training_config = config['training']

    args = TrainingArguments(
        output_dir=training_config['output_dir'],
        # Training hyperparameters
        num_train_epochs=training_config['num_train_epochs'],
        per_device_train_batch_size=training_config['per_device_train_batch_size'],
        per_device_eval_batch_size=training_config['per_device_eval_batch_size'],
        gradient_accumulation_steps=training_config['gradient_accumulation_steps'],
        # Optimization
        learning_rate=training_config['learning_rate'],
        weight_decay=training_config['weight_decay'],
        warmup_ratio=training_config['warmup_ratio'],
        max_grad_norm=training_config['max_grad_norm'],
        # Scheduler
        lr_scheduler_type=training_config['lr_scheduler_type'],
        # Mixed precision
        fp16=training_config.get('fp16', True) and torch.cuda.is_available(),
        # Evaluation
        evaluation_strategy=training_config['evaluation_strategy'],
        eval_steps=training_config.get('eval_steps', 500),
        save_steps=training_config.get('save_steps', 500),
        save_total_limit=training_config.get('save_total_limit', 3),
        # Logging
        logging_dir=training_config['logging_dir'],
        logging_steps=training_config['logging_steps'],
        report_to=training_config.get('report_to', ['tensorboard']),
        # Data loading
        dataloader_num_workers=training_config.get('dataloader_num_workers', 4),
        dataloader_pin_memory=training_config.get('dataloader_pin_memory', True),
        # Seed
        seed=training_config.get('seed', 42),
        # Other
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        push_to_hub=False,
    )

    return args


def train_model(
    model,
    processor,
    train_dataset,
    eval_dataset,
    config: Dict,
    resume_from_checkpoint: Optional[str] = None,
) -> Trainer:
    """
    Train ASR model with adapters.

    Args:
        model: ASR model with adapters
        processor: Wav2Vec2Processor
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset
        config: Configuration dictionary
        resume_from_checkpoint: Optional checkpoint to resume from

    Returns:
        Trained Trainer instance
    """
    logger.info("Setting up training...")

    # Create training arguments
    training_args = create_training_arguments(config)

    # Create data collator
    data_collator = DataCollatorCTCWithPadding(
        processor=processor,
        padding=True
    )

    # Create compute_metrics function with processor
    def compute_metrics_fn(pred):
        return compute_metrics(pred, processor)

    # Create callbacks
    callbacks = []

    # Early stopping callback
    if config['training'].get('early_stopping', {}).get('enabled', False):
        early_stopping = EarlyStoppingCallback(
            early_stopping_patience=config['training']['early_stopping'].get('patience', 3),
            early_stopping_threshold=0.0,
        )
        callbacks.append(early_stopping)

    # Initialize trainer
    trainer = AdapterTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        tokenizer=processor.feature_extractor,
        callbacks=callbacks,
    )

    # Store processor for saving
    trainer.processor = processor

    # Check for existing checkpoint
    last_checkpoint = None
    if resume_from_checkpoint is not None:
        last_checkpoint = resume_from_checkpoint
    elif os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)

    if last_checkpoint is not None:
        logger.info(f"Resuming training from checkpoint: {last_checkpoint}")

    # Train
    logger.info("Starting training...")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)

    # Save final model
    logger.info("Saving final model...")
    trainer.save_model()

    # Save metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    logger.info("Training complete!")

    return trainer


def evaluate_trainer(
    trainer: Trainer,
    eval_dataset,
    output_dir: Optional[str] = None,
) -> Dict:
    """
    Evaluate trained model.

    Args:
        trainer: Trained Trainer instance
        eval_dataset: Evaluation dataset
        output_dir: Optional directory to save results

    Returns:
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating model...")

    metrics = trainer.evaluate(eval_dataset)

    logger.info(f"Evaluation metrics: {metrics}")

    # Save metrics
    if output_dir:
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)

    return metrics
