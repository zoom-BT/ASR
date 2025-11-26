"""
Generate PDF report for ASR Fellowship Challenge submission.

This script generates a comprehensive PDF report containing:
- Candidate information
- WER results (base vs fine-tuned)
- Number of trainable parameters
- Adapter architecture description
- Training strategy
- Reproduction instructions

Usage:
    python scripts/generate_report.py --config config/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, Image
)
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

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


def read_metrics_from_file(file_path: str) -> dict:
    """
    Read WER metrics from evaluation output.

    This is a placeholder - you should implement based on your actual output format.
    """
    # Placeholder metrics - replace with actual reading logic
    return {
        'wer': 0.0,
        'cer': 0.0,
        'num_samples': 0
    }


def generate_report(config: dict, output_path: str, candidate_info: dict):
    """
    Generate PDF report.

    Args:
        config: Configuration dictionary
        output_path: Path to save PDF report
        candidate_info: Dictionary with candidate information
    """
    logger.info(f"Generating report: {output_path}")

    # Create PDF document
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=18,
    )

    # Container for elements
    elements = []

    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1a1a1a'),
        spaceAfter=30,
        alignment=TA_CENTER,
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=12,
        spaceBefore=12,
    )
    normal_style = styles['Normal']

    # Title
    title = Paragraph(
        "ASR Fellowship Challenge Report<br/>Adapter-Based Fine-Tuning for Low-Resource Languages",
        title_style
    )
    elements.append(title)
    elements.append(Spacer(1, 0.3 * inch))

    # Candidate Information
    elements.append(Paragraph("1. Candidate Information", heading_style))
    candidate_data = [
        ["Full Name:", candidate_info.get('name', '[YOUR NAME]')],
        ["Email:", candidate_info.get('email', '[YOUR EMAIL]')],
        ["Phone:", candidate_info.get('phone', '[YOUR PHONE]')],
        ["Date:", datetime.now().strftime("%Y-%m-%d")],
    ]
    candidate_table = Table(candidate_data, colWidths=[2*inch, 4*inch])
    candidate_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#ecf0f1')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.grey),
    ]))
    elements.append(candidate_table)
    elements.append(Spacer(1, 0.3 * inch))

    # Results Summary
    elements.append(Paragraph("2. Evaluation Results", heading_style))

    # Placeholder metrics - replace with actual values
    base_wer = candidate_info.get('base_wer', 0.0)
    finetuned_wer = candidate_info.get('finetuned_wer', 0.0)
    improvement = base_wer - finetuned_wer
    improvement_pct = (improvement / base_wer * 100) if base_wer > 0 else 0

    results_data = [
        ["Metric", "Base Model", "Fine-tuned Model", "Improvement"],
        ["WER", f"{base_wer:.4f}", f"{finetuned_wer:.4f}", f"{improvement:.4f} ({improvement_pct:.2f}%)"],
    ]
    results_table = Table(results_data, colWidths=[1.5*inch, 1.5*inch, 1.5*inch, 2*inch])
    results_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    elements.append(results_table)
    elements.append(Spacer(1, 0.3 * inch))

    # Model Parameters
    elements.append(Paragraph("3. Model Parameters", heading_style))

    trainable_params = candidate_info.get('trainable_params', 0)
    total_params = candidate_info.get('total_params', 0)
    params_pct = (trainable_params / total_params * 100) if total_params > 0 else 0

    params_data = [
        ["Parameter Type", "Count", "Percentage"],
        ["Trainable (Adapters)", f"{trainable_params:,}", f"{params_pct:.2f}%"],
        ["Frozen (Base Model)", f"{total_params - trainable_params:,}", f"{100-params_pct:.2f}%"],
        ["Total", f"{total_params:,}", "100%"],
    ]
    params_table = Table(params_data, colWidths=[2.5*inch, 2*inch, 1.5*inch])
    params_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2ecc71')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    elements.append(params_table)
    elements.append(Spacer(1, 0.3 * inch))

    # Architecture Description
    elements.append(Paragraph("4. Adapter Architecture", heading_style))

    architecture_text = f"""
    <b>Base Model:</b> {config['model']['name']}<br/>
    <br/>
    <b>Adapter Type:</b> Bottleneck Adapters<br/>
    <br/>
    <b>Architecture Details:</b><br/>
    - Reduction Factor: {config['adapter']['bottleneck']['reduction_factor']}<br/>
    - Non-linearity: {config['adapter']['bottleneck']['non_linearity'].upper()}<br/>
    - Dropout: {config['adapter']['bottleneck']['adapter_dropout']}<br/>
    - Insertion Location: {config['adapter']['insertion']['location']}<br/>
    - Insertion Position: After {config['adapter']['insertion']['position']}<br/>
    <br/>
    <b>Design Rationale:</b><br/>
    The bottleneck adapter architecture consists of two linear layers with a non-linear activation in between.
    The adapter reduces the dimensionality by a factor of {config['adapter']['bottleneck']['reduction_factor']},
    applies a {config['adapter']['bottleneck']['non_linearity'].upper()} activation, and then projects back to the original dimension.
    A residual connection ensures that the adapter starts near the identity function. This design minimizes the number
    of trainable parameters while maintaining model expressiveness.
    """

    elements.append(Paragraph(architecture_text, normal_style))
    elements.append(Spacer(1, 0.3 * inch))

    # Training Strategy
    elements.append(Paragraph("5. Training Strategy", heading_style))

    training_text = f"""
    <b>Optimization:</b><br/>
    - Optimizer: {config['training']['optimizer']}<br/>
    - Learning Rate: {config['training']['learning_rate']}<br/>
    - Weight Decay: {config['training']['weight_decay']}<br/>
    - Warmup Ratio: {config['training']['warmup_ratio']}<br/>
    - LR Scheduler: {config['training']['lr_scheduler_type']}<br/>
    <br/>
    <b>Training Configuration:</b><br/>
    - Epochs: {config['training']['num_train_epochs']}<br/>
    - Batch Size: {config['training']['per_device_train_batch_size']} per device<br/>
    - Gradient Accumulation: {config['training']['gradient_accumulation_steps']} steps<br/>
    - Effective Batch Size: {config['training']['per_device_train_batch_size'] * config['training']['gradient_accumulation_steps']}<br/>
    - Mixed Precision: {'FP16' if config['training']['fp16'] else 'FP32'}<br/>
    <br/>
    <b>Regularization:</b><br/>
    - Adapter Dropout: {config['adapter']['bottleneck']['adapter_dropout']}<br/>
    - Max Gradient Norm: {config['training']['max_grad_norm']}<br/>
    - Early Stopping: {'Enabled' if config['training']['early_stopping']['enabled'] else 'Disabled'}<br/>
    """

    elements.append(Paragraph(training_text, normal_style))
    elements.append(Spacer(1, 0.3 * inch))

    # PageBreak
    elements.append(PageBreak())

    # Reproduction Instructions
    elements.append(Paragraph("6. Reproduction Instructions", heading_style))

    reproduction_text = """
    <b>Step 1: Environment Setup</b><br/>
    <font name="Courier" size="9">
    # Clone the repository<br/>
    git clone [REPOSITORY_URL]<br/>
    cd ASR<br/>
    <br/>
    # Create virtual environment<br/>
    python -m venv venv<br/>
    source venv/bin/activate  # On Windows: venv\\Scripts\\activate<br/>
    <br/>
    # Install dependencies<br/>
    pip install -r requirements.txt<br/>
    </font>
    <br/>
    <b>Step 2: Download Dataset</b><br/>
    <font name="Courier" size="9">
    python scripts/download_data.py --config config/config.yaml<br/>
    </font>
    <br/>
    <b>Step 3: Train Adapters</b><br/>
    <font name="Courier" size="9">
    python scripts/train_adapters.py --config config/config.yaml<br/>
    </font>
    <br/>
    <b>Step 4: Evaluate Models</b><br/>
    <font name="Courier" size="9">
    # Evaluate base model<br/>
    python scripts/evaluate.py --config config/config.yaml --model_type base<br/>
    <br/>
    # Evaluate fine-tuned model<br/>
    python scripts/evaluate.py --config config/config.yaml --model_type finetuned<br/>
    </font>
    <br/>
    <b>Expected Outputs:</b><br/>
    - outputs/base_transcriptions.txt: Transcriptions from base model<br/>
    - outputs/finetuned_transcriptions.txt: Transcriptions from fine-tuned model<br/>
    - models/base/: Base model weights<br/>
    - models/adapters/: Trained adapter weights<br/>
    <br/>
    <b>System Requirements:</b><br/>
    - Python 3.8 or higher<br/>
    - CUDA-capable GPU with at least 8GB VRAM (recommended)<br/>
    - 20GB of disk space for dataset and models<br/>
    """

    elements.append(Paragraph(reproduction_text, normal_style))
    elements.append(Spacer(1, 0.3 * inch))

    # References
    elements.append(Paragraph("7. References", heading_style))

    references_text = """
    1. Thomas, B., Kessler, S., & Karout, S. (2022). Efficient Adapter Transfer of Self-Supervised
       Speech Models for Automatic Speech Recognition. arXiv:2202.03218.<br/>
    <br/>
    2. Hou, W., et al. (2021). Exploiting Adapters for Cross-lingual Low-resource Speech Recognition.
       arXiv:2105.11905.<br/>
    <br/>
    3. Houlsby, N., et al. (2019). Parameter-Efficient Transfer Learning for NLP. arXiv:1902.00751.<br/>
    <br/>
    4. Baevski, A., et al. (2020). wav2vec 2.0: A Framework for Self-Supervised Learning of Speech
       Representations. NeurIPS 2020.<br/>
    """

    elements.append(Paragraph(references_text, normal_style))

    # Build PDF
    doc.build(elements)

    logger.info(f"Report generated successfully: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate PDF report for submission"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="rapport.pdf",
        help="Output PDF path"
    )
    parser.add_argument(
        "--name",
        type=str,
        default="[YOUR NAME]",
        help="Your full name"
    )
    parser.add_argument(
        "--email",
        type=str,
        default="[YOUR EMAIL]",
        help="Your email address"
    )
    parser.add_argument(
        "--phone",
        type=str,
        default="[YOUR PHONE]",
        help="Your phone number"
    )
    parser.add_argument(
        "--base_wer",
        type=float,
        default=0.0,
        help="Base model WER"
    )
    parser.add_argument(
        "--finetuned_wer",
        type=float,
        default=0.0,
        help="Fine-tuned model WER"
    )
    parser.add_argument(
        "--trainable_params",
        type=int,
        default=0,
        help="Number of trainable parameters"
    )
    parser.add_argument(
        "--total_params",
        type=int,
        default=0,
        help="Total number of parameters"
    )

    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Candidate information
    candidate_info = {
        'name': args.name,
        'email': args.email,
        'phone': args.phone,
        'base_wer': args.base_wer,
        'finetuned_wer': args.finetuned_wer,
        'trainable_params': args.trainable_params,
        'total_params': args.total_params,
    }

    # Generate report
    generate_report(config, args.output, candidate_info)

    logger.info("\n" + "=" * 50)
    logger.info("REPORT GENERATION COMPLETE!")
    logger.info("=" * 50)
    logger.info(f"Report saved to: {args.output}")
    logger.info("\nPlease review the report and fill in your personal information.")


if __name__ == "__main__":
    main()
