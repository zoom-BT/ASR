"""
ASR Model with Adapter modules.

This module provides a high-level interface for loading ASR models
with adapters for parameter-efficient fine-tuning.
"""

import logging
from pathlib import Path
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
from transformers import (
    Wav2Vec2ForCTC,
    Wav2Vec2Processor,
    Wav2Vec2Config,
    AutoConfig,
    AutoModelForCTC,
)

from src.models.adapters import (
    add_adapters_to_model,
    count_trainable_parameters,
    print_trainable_parameters,
)

logger = logging.getLogger(__name__)


class ASRModelWithAdapters:
    """
    Wrapper class for ASR models with adapters.

    This class handles:
    - Loading pre-trained ASR models
    - Adding adapter modules
    - Freezing base model parameters
    - Saving and loading adapter weights
    - Training and evaluation

    Example:
        >>> config = load_config("config.yaml")
        >>> model_wrapper = ASRModelWithAdapters(config)
        >>> model = model_wrapper.model
        >>> # Train only adapter parameters
        >>> model_wrapper.print_trainable_parameters()
    """

    def __init__(
        self,
        config: Dict,
        model_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize ASR model with adapters.

        Args:
            config: Configuration dictionary
            model_name: Name/path of pre-trained model (overrides config)
            cache_dir: Directory for caching models
        """
        self.config = config
        self.model_name = model_name or config['model']['name']
        self.cache_dir = cache_dir

        # Initialize model and processor
        self.processor = None
        self.model = None
        self.device = torch.device(
            config['hardware']['device']
            if torch.cuda.is_available() or config['hardware']['device'] == 'cpu'
            else 'cpu'
        )

        # Load model and processor
        self._load_model_and_processor()

        # Add adapters
        if config['adapter']['type'] == 'bottleneck':
            self._add_adapters()
        else:
            raise ValueError(f"Adapter type {config['adapter']['type']} not supported")

        # Move model to device
        self.model.to(self.device)

        # Verify base model is frozen
        self._verify_frozen_base()

    def _load_model_and_processor(self):
        """Load pre-trained model and processor."""
        logger.info(f"Loading model: {self.model_name}")

        try:
            # Load processor
            self.processor = Wav2Vec2Processor.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            logger.info("Processor loaded successfully")

            # Load model
            self.model = Wav2Vec2ForCTC.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir,
                torch_dtype=torch.float32,
            )
            logger.info("Model loaded successfully")

        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise

    def _add_adapters(self):
        """Add adapter modules to the model."""
        logger.info("Adding adapters to model...")

        # Add adapters using the adapter module
        self.model = add_adapters_to_model(
            self.model,
            self.config,
            self.config.get('adapter')
        )

        logger.info("Adapters added successfully")

    def _verify_frozen_base(self):
        """
        Verify that base model parameters are frozen.

        This is CRITICAL for the challenge - base model must be frozen!
        """
        logger.info("Verifying base model is frozen...")

        frozen_count = 0
        trainable_count = 0

        for name, param in self.model.named_parameters():
            if param.requires_grad:
                trainable_count += 1
                # Check if any non-adapter parameters are trainable
                if 'adapter' not in name.lower():
                    logger.warning(f"Non-adapter parameter is trainable: {name}")
            else:
                frozen_count += 1

        logger.info(f"Frozen parameters: {frozen_count}")
        logger.info(f"Trainable parameters: {trainable_count}")

        if trainable_count == 0:
            logger.warning("No trainable parameters found! Check adapter insertion.")

    def print_trainable_parameters(self):
        """Print information about trainable parameters."""
        print_trainable_parameters(self.model)

    def count_parameters(self) -> Dict[str, int]:
        """
        Count trainable and total parameters.

        Returns:
            Dictionary with parameter counts
        """
        trainable, total = count_trainable_parameters(self.model)
        return {
            'trainable': trainable,
            'total': total,
            'percentage': 100 * trainable / total
        }

    def save_adapters(self, output_dir: Union[str, Path]):
        """
        Save only adapter weights (not base model).

        Args:
            output_dir: Directory to save adapter weights
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Collect adapter parameters
        adapter_state_dict = {
            name: param
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }

        # Save adapter weights
        adapter_path = output_dir / "adapter_model.pt"
        torch.save(adapter_state_dict, adapter_path)
        logger.info(f"Adapter weights saved to {adapter_path}")

        # Save config
        config_path = output_dir / "adapter_config.json"
        import json
        with open(config_path, 'w') as f:
            json.dump(self.config['adapter'], f, indent=2)
        logger.info(f"Adapter config saved to {config_path}")

        # Save processor
        self.processor.save_pretrained(output_dir)
        logger.info(f"Processor saved to {output_dir}")

    def load_adapters(self, adapter_dir: Union[str, Path]):
        """
        Load adapter weights.

        Args:
            adapter_dir: Directory containing adapter weights
        """
        adapter_dir = Path(adapter_dir)
        adapter_path = adapter_dir / "adapter_model.pt"

        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter weights not found at {adapter_path}")

        # Load adapter state dict
        adapter_state_dict = torch.load(adapter_path, map_location=self.device)

        # Load into model
        self.model.load_state_dict(adapter_state_dict, strict=False)
        logger.info(f"Adapter weights loaded from {adapter_path}")

    def save_base_model(self, output_dir: Union[str, Path]):
        """
        Save the complete base model (for submission).

        Args:
            output_dir: Directory to save base model
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        self.model.save_pretrained(output_dir)
        logger.info(f"Base model saved to {output_dir}")

        # Save processor
        self.processor.save_pretrained(output_dir)
        logger.info(f"Processor saved to {output_dir}")

    def freeze_base_model(self):
        """Freeze all base model parameters (except adapters)."""
        for name, param in self.model.named_parameters():
            if 'adapter' not in name.lower():
                param.requires_grad = False

        logger.info("Base model frozen successfully")

    def unfreeze_adapters(self):
        """Ensure adapter parameters are unfrozen."""
        for name, param in self.model.named_parameters():
            if 'adapter' in name.lower():
                param.requires_grad = True

        logger.info("Adapters unfrozen successfully")

    def get_model(self) -> Wav2Vec2ForCTC:
        """
        Get the underlying model.

        Returns:
            The Wav2Vec2ForCTC model with adapters
        """
        return self.model

    def get_processor(self) -> Wav2Vec2Processor:
        """
        Get the processor.

        Returns:
            The Wav2Vec2Processor
        """
        return self.processor

    def to(self, device: Union[str, torch.device]):
        """
        Move model to device.

        Args:
            device: Device to move model to
        """
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def eval(self):
        """Set model to evaluation mode."""
        self.model.eval()
        return self

    def train(self):
        """Set model to training mode."""
        self.model.train()
        return self
