"""
CLIP4Clip Core Module - Main implementation
"""
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor, AutoTokenizer
import numpy as np


class CLIP4ClipModel(nn.Module):
    """Main CLIP4Clip model for video-text retrieval"""

    def __init__(self, model_name="openai/clip-vit-base-patch32", num_frames=12):
        super().__init__()
        self.model_name = model_name
        self.num_frames = num_frames

        # Load CLIP model
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.clip_processor = CLIPProcessor.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Freeze CLIP backbone
        for param in self.clip_model.parameters():
            param.requires_grad = False

        # Get dimensions
        self.vision_dim = self.clip_model.vision_model.config.hidden_size
        self.text_dim = self.clip_model.text_model.config.hidden_size

        # Temporal aggregation
        self.temporal_conv = nn.Conv1d(
            in_channels=self.vision_dim,
            out_channels=self.vision_dim,
            kernel_size=3,
            padding=1
        )

        # Projection heads
        self.vision_proj = nn.Linear(self.vision_dim, 256)
        self.text_proj = nn.Linear(self.text_dim, 256)

    def forward(self, frames, text_tokens):
        """
        Forward pass
        frames: (batch_size, num_frames, 3, 224, 224)
        text_tokens: tokenized text
        """
        batch_size = frames.shape[0]

        # Process frames through CLIP vision encoder
        # Reshape to (batch_size * num_frames, 3, 224, 224)
        frames_flat = frames.reshape(-1, 3, 224, 224)
        vision_outputs = self.clip_model.vision_model(frames_flat)
        frame_features = vision_outputs.last_hidden_state[:, 0, :]  # CLS token

        # Reshape back to (batch_size, num_frames, vision_dim)
        frame_features = frame_features.reshape(batch_size, self.num_frames, -1)

        # Temporal aggregation
        frame_features = frame_features.transpose(1, 2)  # (batch, dim, frames)
        temporal_features = self.temporal_conv(frame_features)
        temporal_features = temporal_features.transpose(1, 2)  # (batch, frames, dim)

        # Pool over temporal dimension
        video_features = temporal_features.mean(dim=1)  # (batch_size, vision_dim)

        # Process text through CLIP text encoder
        text_outputs = self.clip_model.text_model(text_tokens["input_ids"],
                                                   attention_mask=text_tokens["attention_mask"])
        text_features = text_outputs.last_hidden_state[:, 0, :]  # CLS token

        # Project to shared space
        video_proj = self.vision_proj(video_features)  # (batch_size, 256)
        text_proj = self.text_proj(text_features)  # (batch_size, 256)

        # Normalize
        video_proj = torch.nn.functional.normalize(video_proj, dim=1)
        text_proj = torch.nn.functional.normalize(text_proj, dim=1)

        return video_proj, text_proj
