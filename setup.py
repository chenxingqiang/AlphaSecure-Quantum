"""Setup script for AlphaSecure-Quantum package."""

from setuptools import setup, find_packages
import os

# Read the README file
with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="alphasecure-quantum",
    version="1.0.0",
    author="Xingqiang Chen",
    author_email="chenxingqiang@turingai.cc",
    description="Reinforcement Learning for T-Gate Optimization in Quantum Cryptographic Circuits",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/chenxingqiang/AlphaSecure-Quantum",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Security :: Cryptography",
        "License :: OSI Approved :: MIT License",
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
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.7.0",
            "flake8>=6.0.0",
            "sphinx>=7.1.0",
            "sphinx-rtd-theme>=1.3.0",
        ],
        "gpu": [
            "cupy>=12.0.0",
            "jax>=0.4.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "alphasecure-quantum=alphasecure_quantum.cli:main",
            "alphasecure-experiments=run_alphasecure_experiments:main",
        ],
    },
    include_package_data=True,
    package_data={
        "alphasecure_quantum": ["data/*.json", "templates/*.tex"],
    },
    keywords="quantum computing, cryptography, reinforcement learning, T-gate optimization, tensor decomposition",
    project_urls={
        "Bug Reports": "https://github.com/chenxingqiang/AlphaSecure-Quantum/issues",
        "Source": "https://github.com/chenxingqiang/AlphaSecure-Quantum",
        "Paper": "https://arxiv.org/abs/xxxx.xxxxx",
    },
) 