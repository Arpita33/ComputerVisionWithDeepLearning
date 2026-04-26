"""
Setup script for CLIP4Clip reimplementation
"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="clip4clip-reimpl",
    version="1.0.0",
    description="CLIP4Clip Reimplementation - Video-Text Retrieval Model",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="CV with Deep Learning",
    python_requires=">=3.7",
    packages=find_packages(),
    install_requires=[
        "torch>=1.9.0",
        "transformers>=4.0.0",
        "numpy",
        "opencv-python",
        "scikit-learn",
        "matplotlib",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
