"""
Action recognition module for video understanding
"""
import torch
import torch.nn as nn
from transformers import AutoModel


class ActionRecognition(nn.Module):
    """Action recognition module for extracting action features from video frames"""

    def __init__(self, model_name="resnet50", num_actions=20):
        super().__init__()
        self.num_actions = num_actions

        # Load pretrained backbone
        if model_name == "resnet50":
            self.backbone = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
            self.feature_dim = 2048
        else:
            self.backbone = AutoModel.from_pretrained(model_name)
            self.feature_dim = 768

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Action classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_actions)
        )

    def forward(self, frames):
        """
        Extract action features from frames
        frames: (batch_size, num_frames, 3, 224, 224)
        """
        batch_size, num_frames = frames.shape[:2]

        # Flatten batch and frames
        frames_flat = frames.reshape(-1, 3, 224, 224)

        # Extract features
        if hasattr(self.backbone, 'fc'):
            # ResNet
            features = self.backbone(frames_flat)
        else:
            # HuggingFace model
            outputs = self.backbone(frames_flat)
            features = outputs.last_hidden_state[:, 0, :]

        # Reshape back
        features = features.reshape(batch_size, num_frames, -1)

        # Classify actions
        logits = self.classifier(features)  # (batch_size, num_frames, num_actions)

        return features, logits
