"""
Feature extraction utilities
"""
import torch
import numpy as np
from pathlib import Path


class FeatureExtractor:
    """Extract and cache features from videos"""

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device
        self.cache = {}

    def extract_video_features(self, video_frames):
        """Extract features from video frames"""
        with torch.no_grad():
            video_frames = video_frames.unsqueeze(0).to(self.device)
            video_features, _ = self.model(video_frames, None)
        return video_features.cpu().numpy()

    def extract_text_features(self, texts, tokenizer):
        """Extract features from text"""
        with torch.no_grad():
            text_tokens = tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            _, text_features = self.model(None, text_tokens)
        return text_features.cpu().numpy()

    def save_features(self, features, path):
        """Save features to disk"""
        np.save(path, features)

    def load_features(self, path):
        """Load features from disk"""
        return np.load(path)
