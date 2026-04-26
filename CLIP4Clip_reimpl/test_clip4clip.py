"""
Unit tests for CLIP4Clip
"""
import unittest
import torch
from transformers import AutoTokenizer

from clip4clip_core import CLIP4ClipModel
from config import Config
from feature_extraction import FeatureExtractor


class TestCLIP4Clip(unittest.TestCase):
    """Test suite for CLIP4Clip"""

    def setUp(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = CLIP4ClipModel(num_frames=12).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")

    def test_model_forward_pass(self):
        """Test forward pass through model"""
        frames = torch.randn(2, 12, 3, 224, 224).to(self.device)
        text = ["a person running", "a cat sleeping"]
        text_tokens = self.tokenizer(text, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            video_features, text_features = self.model(frames, text_tokens)

        self.assertEqual(video_features.shape, (2, 256))
        self.assertEqual(text_features.shape, (2, 256))

    def test_feature_normalization(self):
        """Test that features are normalized"""
        frames = torch.randn(2, 12, 3, 224, 224).to(self.device)
        text = ["test caption"]
        text_tokens = self.tokenizer(text, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            video_features, text_features = self.model(frames, text_tokens)

        # Check L2 normalization
        norms = torch.norm(video_features, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_config(self):
        """Test configuration"""
        config = Config()
        self.assertEqual(config.num_frames, 12)
        self.assertEqual(config.batch_size, 32)

        # Test save/load
        config.save("/tmp/test_config.json")
        loaded_config = Config.load("/tmp/test_config.json")
        self.assertEqual(config.to_dict(), loaded_config.to_dict())

    def test_feature_extractor(self):
        """Test feature extraction"""
        extractor = FeatureExtractor(self.model, self.device)

        frames = torch.randn(12, 3, 224, 224)
        features = extractor.extract_video_features(frames)

        self.assertEqual(features.shape, (1, 256))


if __name__ == '__main__':
    unittest.main()
