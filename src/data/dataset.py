"""
Dataset module for loading and preprocessing ASR data.

This module handles:
- Loading the ASR Fellowship Challenge Dataset
- Audio preprocessing (resampling, normalization)
- Text preprocessing (lowercasing, normalization)
- Train/validation split creation
"""

import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torchaudio
from datasets import load_dataset, Dataset, DatasetDict, Audio
from transformers import Wav2Vec2Processor, Wav2Vec2FeatureExtractor
import logging

logger = logging.getLogger(__name__)


class ASRDataset:
    """
    Custom dataset class for ASR data loading and preprocessing.

    This class provides methods to:
    1. Load the dataset from HuggingFace Hub
    2. Preprocess audio and text
    3. Create train/validation splits
    4. Prepare data for model input
    """

    def __init__(
        self,
        config: Dict,
        processor: Wav2Vec2Processor,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize the ASR Dataset.

        Args:
            config: Configuration dictionary containing data parameters
            processor: Wav2Vec2Processor for audio and text processing
            cache_dir: Optional cache directory for storing datasets
        """
        self.config = config
        self.processor = processor
        self.cache_dir = cache_dir or config['data']['local_dir']

        # Audio parameters
        self.sampling_rate = config['data']['audio']['sampling_rate']
        self.max_duration = config['data']['audio']['max_duration_seconds']
        self.min_duration = config['data']['audio']['min_duration_seconds']

        # Text parameters
        self.lowercase = config['data']['text']['lowercase']
        self.remove_punctuation = config['data']['text']['remove_punctuation']
        self.normalize_unicode = config['data']['text']['normalize_unicode']

        self.dataset = None

    def load_dataset(self) -> DatasetDict:
        """
        Load the ASR Fellowship Challenge Dataset from HuggingFace.

        Returns:
            DatasetDict containing train, validation, and test splits
        """
        logger.info("Loading dataset from HuggingFace Hub...")

        try:
            # Load from local directory if exists, otherwise download
            if os.path.exists(self.cache_dir):
                logger.info(f"Loading from local cache: {self.cache_dir}")
                dataset = load_dataset(
                    "audiofolder",
                    data_dir=self.cache_dir,
                    cache_dir=self.cache_dir
                )
            else:
                logger.info(f"Downloading dataset to: {self.cache_dir}")
                dataset = load_dataset(
                    self.config['data']['repo_id'],
                    cache_dir=self.cache_dir,
                    trust_remote_code=True
                )

            # Ensure audio column is properly loaded
            if 'audio' not in dataset[list(dataset.keys())[0]].column_names:
                # If audio_filepath exists, use it to load audio
                if 'audio_filepath' in dataset[list(dataset.keys())[0]].column_names:
                    dataset = dataset.cast_column(
                        "audio_filepath",
                        Audio(sampling_rate=self.sampling_rate)
                    )
                    # Rename column
                    dataset = dataset.rename_column("audio_filepath", "audio")

            logger.info(f"Dataset loaded successfully: {dataset}")
            self.dataset = dataset

            return dataset

        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise

    def preprocess_text(self, text: str) -> str:
        """
        Preprocess text according to configuration.

        Args:
            text: Input text string

        Returns:
            Preprocessed text string
        """
        if text is None:
            return ""

        # Normalize unicode
        if self.normalize_unicode:
            text = unicodedata.normalize("NFKC", text)

        # Lowercase
        if self.lowercase:
            text = text.lower()

        # Remove punctuation (optional)
        if self.remove_punctuation:
            # Keep letters, numbers, and spaces
            text = re.sub(r'[^\w\s]', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def prepare_dataset(
        self,
        dataset: DatasetDict,
        num_proc: int = 4
    ) -> DatasetDict:
        """
        Prepare dataset by preprocessing audio and text.

        Args:
            dataset: Input dataset
            num_proc: Number of processes for parallel processing

        Returns:
            Preprocessed dataset
        """
        logger.info("Preprocessing dataset...")

        def preprocess_function(batch):
            """Preprocess a batch of examples."""
            # Get audio arrays
            audio_arrays = [x["array"] for x in batch["audio"]]
            sampling_rates = [x["sampling_rate"] for x in batch["audio"]]

            # Resample if necessary
            resampled_audio = []
            for audio, sr in zip(audio_arrays, sampling_rates):
                if sr != self.sampling_rate:
                    # Resample using torchaudio
                    audio_tensor = torch.tensor(audio).unsqueeze(0)
                    resampler = torchaudio.transforms.Resample(
                        orig_freq=sr,
                        new_freq=self.sampling_rate
                    )
                    audio = resampler(audio_tensor).squeeze().numpy()
                resampled_audio.append(audio)

            # Process audio with feature extractor
            inputs = self.processor(
                resampled_audio,
                sampling_rate=self.sampling_rate,
                return_attention_mask=True,
                padding=True,
            )

            # Process text
            texts = batch.get("text", batch.get("raw_text", []))
            processed_texts = [self.preprocess_text(text) for text in texts]

            # Encode text to labels
            with self.processor.as_target_processor():
                labels = self.processor(processed_texts).input_ids

            batch["input_values"] = inputs.input_values
            batch["attention_mask"] = inputs.attention_mask
            batch["labels"] = labels

            return batch

        # Apply preprocessing
        dataset = dataset.map(
            preprocess_function,
            remove_columns=dataset["train"].column_names,
            batched=True,
            num_proc=num_proc,
            desc="Preprocessing dataset"
        )

        # Filter by duration (optional)
        if self.max_duration or self.min_duration:
            def filter_by_duration(batch):
                durations = [
                    len(arr) / self.sampling_rate
                    for arr in batch["input_values"]
                ]
                mask = [
                    (self.min_duration <= d <= self.max_duration)
                    for d in durations
                ]
                return mask

            dataset = dataset.filter(
                filter_by_duration,
                batched=True,
                desc="Filtering by duration"
            )

        logger.info(f"Dataset preprocessing complete: {dataset}")
        return dataset

    def create_splits(
        self,
        dataset: Dataset,
        validation_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42
    ) -> DatasetDict:
        """
        Create train/validation/test splits if they don't exist.

        Args:
            dataset: Input dataset
            validation_ratio: Ratio of data for validation
            test_ratio: Ratio of data for test
            seed: Random seed for reproducibility

        Returns:
            DatasetDict with train, validation, and test splits
        """
        logger.info("Creating dataset splits...")

        # If dataset is already a DatasetDict with splits, return it
        if isinstance(dataset, DatasetDict):
            if all(split in dataset for split in ['train', 'validation', 'test']):
                logger.info("Dataset already has all splits")
                return dataset

        # Calculate split sizes
        total_size = len(dataset)
        test_size = int(total_size * test_ratio)
        val_size = int(total_size * validation_ratio)
        train_size = total_size - test_size - val_size

        # Create splits
        train_test_split = dataset.train_test_split(
            test_size=test_size + val_size,
            seed=seed
        )

        val_test_split = train_test_split['test'].train_test_split(
            test_size=test_size / (test_size + val_size),
            seed=seed
        )

        dataset_dict = DatasetDict({
            'train': train_test_split['train'],
            'validation': val_test_split['train'],
            'test': val_test_split['test']
        })

        logger.info(f"Splits created - Train: {train_size}, Val: {val_size}, Test: {test_size}")

        return dataset_dict


def prepare_dataset(
    config: Dict,
    processor: Wav2Vec2Processor,
    cache_dir: Optional[str] = None,
    num_proc: int = 4
) -> DatasetDict:
    """
    Convenience function to load and prepare the dataset.

    Args:
        config: Configuration dictionary
        processor: Wav2Vec2Processor instance
        cache_dir: Optional cache directory
        num_proc: Number of processes for parallel processing

    Returns:
        Preprocessed DatasetDict
    """
    dataset_loader = ASRDataset(config, processor, cache_dir)
    dataset = dataset_loader.load_dataset()

    # Create splits if needed
    if not isinstance(dataset, DatasetDict) or 'validation' not in dataset:
        dataset = dataset_loader.create_splits(
            dataset,
            validation_ratio=config['data'].get('validation_ratio', 0.1)
        )

    # Preprocess
    dataset = dataset_loader.prepare_dataset(dataset, num_proc=num_proc)

    return dataset
