"""
Setup script for ASR Adapter-Based Fine-Tuning package.

This allows installing the package in development mode:
    pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

# Read requirements
requirements_file = Path(__file__).parent / "requirements.txt"
requirements = []
if requirements_file.exists():
    with open(requirements_file, "r", encoding="utf-8") as f:
        requirements = [
            line.strip() for line in f
            if line.strip() and not line.startswith("#")
        ]

setup(
    name="asr-adapter-finetuning",
    version="1.0.0",
    author="ASR Fellowship Candidate",
    author_email="candidate@example.com",
    description="Adapter-based fine-tuning for low-resource ASR",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ASR",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
    },
    entry_points={
        "console_scripts": [
            "asr-download=scripts.download_data:main",
            "asr-train=scripts.train_adapters:main",
            "asr-evaluate=scripts.evaluate:main",
        ],
    },
)
