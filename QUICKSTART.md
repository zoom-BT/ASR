# 🚀 Quick Start Guide

Get started with ASR Adapter-Based Fine-Tuning in 5 minutes!

## Prerequisites

- Python 3.8+
- CUDA-capable GPU (8GB+ VRAM recommended)
- 20GB disk space

## Installation

```bash
# Clone and setup
git clone [REPOSITORY_URL]
cd ASR
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run Everything

### Option 1: Step-by-Step (Recommended for Learning)

```bash
# 1. Download dataset (~5-10 min)
python scripts/download_data.py

# 2. Train adapters (~4-6 hours on GPU)
python scripts/train_adapters.py

# 3. Evaluate both models (~15-20 min each)
python scripts/evaluate.py --model_type base
python scripts/evaluate.py --model_type finetuned

# 4. Generate report
python scripts/generate_report.py \
    --name "Your Name" \
    --email "your.email@example.com" \
    --base_wer 0.45 \
    --finetuned_wer 0.32
```

### Option 2: One-Line Training

```bash
# Just train (assumes data is downloaded)
python scripts/train_adapters.py --config config/config.yaml
```

## Quick Configuration

Edit `config/config.yaml` to customize:

```yaml
# Make adapters smaller (faster training, potentially lower accuracy)
adapter:
  bottleneck:
    reduction_factor: 32  # default: 16

# Train faster (fewer epochs)
training:
  num_train_epochs: 5  # default: 10
  per_device_train_batch_size: 8  # default: 4 (requires more VRAM)
```

## Verify Results

Check transcriptions:
```bash
head -n 5 outputs/base_transcriptions.txt
head -n 5 outputs/finetuned_transcriptions.txt
```

Check model parameters:
```bash
python -c "from src.models import ASRModelWithAdapters; import yaml; \
config = yaml.safe_load(open('config/config.yaml')); \
model = ASRModelWithAdapters(config); \
model.print_trainable_parameters()"
```

Expected output:
```
Trainable parameters: ~5,000,000
Total parameters: ~300,000,000
Percentage trainable: ~1.67%
```

## Common Issues

### Out of Memory

Reduce batch size:
```yaml
training:
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 8
```

### Slow Training

Enable FP16 (if not already):
```yaml
training:
  fp16: true
```

### Dataset Download Fails

Manual download:
```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="DigitalUmuganda/ASR_Fellowship_Challenge_Dataset",
    repo_type="dataset",
    local_dir="./data/ASR_Fellowship_Challenge_Dataset"
)
```

## Next Steps

1. Read full documentation: `README.md`
2. Customize configuration: `config/config.yaml`
3. Review code: Start with `src/models/adapters.py`
4. Generate PDF report: `scripts/generate_report.py`

## Getting Help

- Check documentation: `README.md`
- Review examples: `docs/rapport_template.md`
- Read code comments: All modules are well-documented

## Performance Expectations

| Hardware | Training Time | Evaluation Time |
|----------|---------------|-----------------|
| NVIDIA V100 | ~4 hours | ~15 min |
| NVIDIA A100 | ~2 hours | ~10 min |
| NVIDIA RTX 3090 | ~5 hours | ~20 min |
| CPU Only | ~48+ hours | ~2 hours |

*Times for 10 epochs with default configuration*

## Minimal Working Example

```python
# Load model with adapters
from src.models import ASRModelWithAdapters
import yaml

config = yaml.safe_load(open('config/config.yaml'))
model_wrapper = ASRModelWithAdapters(config)

# Print info
model_wrapper.print_trainable_parameters()

# Get model for training
model = model_wrapper.get_model()
processor = model_wrapper.get_processor()

# ... train or evaluate ...
```

---

**Happy Training! 🎉**
