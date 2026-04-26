"""
Configuration and utilities
"""
import json
from pathlib import Path


class Config:
    """Configuration for CLIP4Clip"""

    def __init__(self, config_dict=None):
        # Default values
        self.model_name = "openai/clip-vit-base-patch32"
        self.num_frames = 12
        self.frame_size = (224, 224)
        self.batch_size = 32
        self.num_epochs = 10
        self.learning_rate = 1e-4
        self.temperature = 0.07
        self.num_workers = 4
        self.device = "cuda"

        # Update with provided config
        if config_dict:
            self.__dict__.update(config_dict)

    def save(self, path):
        """Save config to JSON"""
        with open(path, 'w') as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load(cls, path):
        """Load config from JSON"""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls(config_dict)

    def to_dict(self):
        return self.__dict__
