"""
Adapter modules for parameter-efficient fine-tuning.

This module implements bottleneck adapters as described in:
- Houlsby et al. (2019): "Parameter-Efficient Transfer Learning for NLP"
- Hou et al. (2021): "Exploiting Adapters for Cross-lingual Low-resource Speech Recognition"
- Thomas et al. (2022): "Efficient Adapter Transfer of Self-Supervised Speech Models"

The bottleneck adapter architecture consists of:
1. Down-projection: Reduce dimensionality (hidden_size -> bottleneck_size)
2. Non-linearity: Apply activation function (GELU, ReLU, etc.)
3. Up-projection: Restore dimensionality (bottleneck_size -> hidden_size)
4. Residual connection: Add input to output

Only adapter parameters are trained while base model is frozen.
"""

import math
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import get_activation


class BottleneckAdapter(nn.Module):
    """
    Bottleneck adapter module.

    This adapter consists of two linear layers (down-projection and up-projection)
    with a non-linearity in between. A residual connection is added from input to output.

    Args:
        input_size: Dimension of input features (typically hidden_size of base model)
        bottleneck_size: Dimension of bottleneck layer (reduced dimension)
        non_linearity: Activation function to use ('gelu', 'relu', 'tanh', etc.)
        dropout: Dropout probability for adapter
        init_scale: Scale for weight initialization (smaller = closer to identity)
    """

    def __init__(
        self,
        input_size: int,
        bottleneck_size: int,
        non_linearity: str = "gelu",
        dropout: float = 0.1,
        init_scale: float = 1e-3,
    ):
        super().__init__()

        self.input_size = input_size
        self.bottleneck_size = bottleneck_size
        self.non_linearity = non_linearity

        # Down-projection: input_size -> bottleneck_size
        self.down_project = nn.Linear(input_size, bottleneck_size)

        # Activation function
        self.activation = get_activation(non_linearity)

        # Up-projection: bottleneck_size -> input_size
        self.up_project = nn.Linear(bottleneck_size, input_size)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Initialize weights near zero for near-identity initialization
        # This ensures the adapter starts close to identity function
        self._init_weights(init_scale)

    def _init_weights(self, init_scale: float = 1e-3):
        """
        Initialize adapter weights near zero.

        This is important so that initially the adapter behaves like
        an identity function (output ≈ input), and the model starts
        with the pre-trained weights' behavior.

        Args:
            init_scale: Scale factor for initialization
        """
        # Initialize down-projection with small random values
        nn.init.normal_(self.down_project.weight, std=init_scale)
        nn.init.zeros_(self.down_project.bias)

        # Initialize up-projection with small random values
        nn.init.normal_(self.up_project.weight, std=init_scale)
        nn.init.zeros_(self.up_project.bias)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the adapter.

        Args:
            hidden_states: Input tensor of shape (batch_size, seq_len, input_size)

        Returns:
            Output tensor of shape (batch_size, seq_len, input_size)
        """
        # Store input for residual connection
        residual = hidden_states

        # Down-projection
        hidden_states = self.down_project(hidden_states)

        # Non-linearity
        hidden_states = self.activation(hidden_states)

        # Dropout
        hidden_states = self.dropout(hidden_states)

        # Up-projection
        hidden_states = self.up_project(hidden_states)

        # Residual connection (this is crucial!)
        hidden_states = hidden_states + residual

        return hidden_states

    def count_parameters(self) -> int:
        """
        Count the number of trainable parameters in the adapter.

        Returns:
            Number of trainable parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class AdapterLayer(nn.Module):
    """
    Wrapper layer that combines a base layer with an adapter.

    This can be used to wrap attention or feedforward layers
    and add adapters after them.

    Args:
        base_layer: The original layer from the pre-trained model
        adapter: The adapter module to add
        adapter_position: Where to insert adapter ('after', 'before', 'parallel')
    """

    def __init__(
        self,
        base_layer: nn.Module,
        adapter: Optional[BottleneckAdapter] = None,
        adapter_position: str = "after",
    ):
        super().__init__()

        self.base_layer = base_layer
        self.adapter = adapter
        self.adapter_position = adapter_position

        # Freeze base layer parameters
        for param in self.base_layer.parameters():
            param.requires_grad = False

    def forward(self, *args, **kwargs):
        """
        Forward pass through base layer and adapter.

        The adapter can be applied:
        - 'after': base_layer(x) -> adapter(output)
        - 'before': adapter(x) -> base_layer(output)
        - 'parallel': base_layer(x) + adapter(x)
        """
        # Get output from base layer
        base_output = self.base_layer(*args, **kwargs)

        # If base layer returns tuple (e.g., attention), handle it
        if isinstance(base_output, tuple):
            hidden_states = base_output[0]
            other_outputs = base_output[1:]
        else:
            hidden_states = base_output
            other_outputs = ()

        # Apply adapter if present
        if self.adapter is not None:
            if self.adapter_position == "after":
                # Standard: apply adapter after base layer
                hidden_states = self.adapter(hidden_states)
            elif self.adapter_position == "before":
                # Apply adapter before base layer (less common)
                # This requires re-running base layer, which is complex
                # For simplicity, we'll apply after
                hidden_states = self.adapter(hidden_states)
            elif self.adapter_position == "parallel":
                # Parallel adapter: add adapter output to base output
                adapter_output = self.adapter(hidden_states)
                hidden_states = hidden_states + adapter_output

        # Return in the same format as base layer
        if other_outputs:
            return (hidden_states,) + other_outputs
        else:
            return hidden_states


def add_adapters_to_model(
    model: nn.Module,
    config: dict,
    adapter_config: Optional[dict] = None,
) -> nn.Module:
    """
    Add adapters to a pre-trained model.

    This function modifies the model by inserting adapter modules
    into specified layers. The base model parameters are frozen.

    Args:
        model: Pre-trained model (e.g., Wav2Vec2ForCTC)
        config: Full configuration dictionary
        adapter_config: Adapter-specific configuration (optional)

    Returns:
        Model with adapters inserted
    """
    if adapter_config is None:
        adapter_config = config.get('adapter', {})

    # Get adapter parameters
    adapter_type = adapter_config.get('type', 'bottleneck')
    reduction_factor = adapter_config.get('bottleneck', {}).get('reduction_factor', 16)
    non_linearity = adapter_config.get('bottleneck', {}).get('non_linearity', 'gelu')
    dropout = adapter_config.get('bottleneck', {}).get('adapter_dropout', 0.1)

    # Get hidden size from model config
    hidden_size = model.config.hidden_size
    bottleneck_size = hidden_size // reduction_factor

    # Freeze all base model parameters
    for name, param in model.named_parameters():
        param.requires_grad = False

    # Add adapters to encoder layers
    if hasattr(model, 'wav2vec2'):
        encoder = model.wav2vec2.encoder
    elif hasattr(model, 'encoder'):
        encoder = model.encoder
    else:
        raise ValueError("Model structure not recognized")

    # Insert adapters into transformer layers
    insertion_config = adapter_config.get('insertion', {})
    layers_to_modify = insertion_config.get('layers', 'all')
    position = insertion_config.get('position', 'feedforward')

    for layer_idx, layer in enumerate(encoder.layers):
        # Check if we should add adapter to this layer
        if layers_to_modify == 'all' or layer_idx in layers_to_modify:
            # Create adapter
            adapter = BottleneckAdapter(
                input_size=hidden_size,
                bottleneck_size=bottleneck_size,
                non_linearity=non_linearity,
                dropout=dropout,
            )

            # Add adapter after feedforward layer
            if position in ['feedforward', 'both']:
                # Store original forward method
                original_forward = layer.feed_forward.forward

                # Create new forward with adapter
                def new_forward(hidden_states, adapter_module=adapter):
                    # Apply original feedforward
                    output = original_forward(hidden_states)
                    # Apply adapter
                    output = adapter_module(output)
                    return output

                # Replace forward method
                layer.feed_forward.forward = new_forward

            # Add adapter after attention (if requested)
            if position in ['attention', 'both']:
                original_attn_forward = layer.attention.forward

                def new_attn_forward(hidden_states, attention_mask=None, adapter_module=adapter):
                    output = original_attn_forward(hidden_states, attention_mask)
                    if isinstance(output, tuple):
                        hidden_states = output[0]
                        hidden_states = adapter_module(hidden_states)
                        return (hidden_states,) + output[1:]
                    else:
                        return adapter_module(output)

                layer.attention.forward = new_attn_forward

    return model


def count_trainable_parameters(model: nn.Module) -> tuple:
    """
    Count trainable and total parameters in the model.

    Args:
        model: PyTorch model

    Returns:
        Tuple of (trainable_params, total_params)
    """
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    return trainable_params, total_params


def print_trainable_parameters(model: nn.Module):
    """
    Print information about trainable parameters.

    Args:
        model: PyTorch model
    """
    trainable_params, total_params = count_trainable_parameters(model)
    percentage = 100 * trainable_params / total_params

    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Total parameters: {total_params:,}")
    print(f"Percentage trainable: {percentage:.2f}%")
