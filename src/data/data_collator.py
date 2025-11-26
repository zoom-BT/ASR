"""
Data collator for CTC-based ASR models.

This module provides custom data collators for batching and padding
audio inputs and text labels for CTC training.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
from transformers import Wav2Vec2Processor


@dataclass
class DataCollatorCTCWithPadding:
    """
    Data collator that will dynamically pad the inputs received.

    This collator handles:
    - Padding of input_values (audio features) to the same length
    - Padding of labels (text token ids) to the same length
    - Creation of attention masks
    - Replacement of padding in labels with -100 for loss computation

    Args:
        processor: The Wav2Vec2Processor used for feature extraction
        padding: Whether to pad the inputs and labels
        max_length: Optional maximum length for padding
        max_length_labels: Optional maximum length for labels
        pad_to_multiple_of: Pad to a multiple of this value
    """

    processor: Wav2Vec2Processor
    padding: Union[bool, str] = True
    max_length: Optional[int] = None
    max_length_labels: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    pad_to_multiple_of_labels: Optional[int] = None

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        """
        Collate and pad a batch of samples.

        Args:
            features: List of feature dictionaries containing:
                - input_values: Audio features
                - labels: Text token ids
                - attention_mask: Attention mask (optional)

        Returns:
            Dictionary containing batched and padded tensors
        """
        # Separate input features and labels
        input_features = [
            {"input_values": feature["input_values"]}
            for feature in features
        ]
        label_features = [
            {"input_ids": feature["labels"]}
            for feature in features
        ]

        # Pad input features
        batch = self.processor.pad(
            input_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        # Pad labels
        labels_batch = self.processor.pad(
            labels=label_features,
            padding=self.padding,
            max_length=self.max_length_labels,
            pad_to_multiple_of=self.pad_to_multiple_of_labels,
            return_tensors="pt",
        )

        # Replace padding with -100 to ignore loss correctly
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        batch["labels"] = labels

        # Handle attention mask if present
        if "attention_mask" in batch:
            batch["attention_mask"] = batch["attention_mask"]

        return batch


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """
    Data collator for Seq2Seq speech models (e.g., Whisper).

    This is useful if you want to use encoder-decoder models
    instead of CTC-based models.

    Args:
        processor: The processor used for feature extraction
        decoder_start_token_id: Token ID to start decoding
    """

    processor: Wav2Vec2Processor
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        """
        Collate and pad a batch of samples for Seq2Seq models.

        Args:
            features: List of feature dictionaries

        Returns:
            Dictionary containing batched and padded tensors
        """
        # Split inputs and labels
        model_input_name = self.processor.model_input_names[0]
        input_features = [
            {model_input_name: feature[model_input_name]}
            for feature in features
        ]
        label_features = [
            {"input_ids": feature["labels"]}
            for feature in features
        ]

        # Pad inputs
        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt"
        )

        # Pad labels
        labels_batch = self.processor.tokenizer.pad(
            label_features,
            return_tensors="pt"
        )

        # Replace padding with -100
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # If bos token is appended in previous tokenization step,
        # cut bos token here as it's append later anyways
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels

        return batch
