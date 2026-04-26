"""
CLIP4Clip Reimplementation - Video-Text Retrieval Model

A from-scratch reimplementation of CLIP4Clip for video-to-text and text-to-video retrieval.
"""

from .clip4clip_core import CLIP4ClipModel
from .data_loader import VideoTextDataset
from .train_utils import Trainer, ContrastiveLoss
from .retrieval import VideoRetrieval, compute_recall_at_k, compute_mrr
from .action_recognition import ActionRecognition
from .config import Config
from .feature_extraction import FeatureExtractor

__version__ = "1.0.0"
__all__ = [
    "CLIP4ClipModel",
    "VideoTextDataset",
    "Trainer",
    "ContrastiveLoss",
    "VideoRetrieval",
    "compute_recall_at_k",
    "compute_mrr",
    "ActionRecognition",
    "Config",
    "FeatureExtractor",
]
