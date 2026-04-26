"""
Training utilities
"""
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup


class ContrastiveLoss(nn.Module):
    """Contrastive loss for video-text matching"""

    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, video_features, text_features):
        """
        video_features: (batch_size, feature_dim)
        text_features: (batch_size, feature_dim)
        """
        # Compute similarity matrix
        logits = torch.matmul(video_features, text_features.T) / self.temperature

        # Create labels (diagonal elements are correct matches)
        batch_size = video_features.shape[0]
        labels = torch.arange(batch_size, device=video_features.device)

        # Loss from both directions
        loss_v2t = nn.functional.cross_entropy(logits, labels)
        loss_t2v = nn.functional.cross_entropy(logits.T, labels)

        return (loss_v2t + loss_t2v) / 2


class Trainer:
    """Trainer class for CLIP4Clip"""

    def __init__(self, model, train_loader, val_loader, num_epochs=10, learning_rate=1e-4, device='cuda'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_epochs = num_epochs
        self.device = device

        self.criterion = ContrastiveLoss()
        self.optimizer = AdamW(model.parameters(), lr=learning_rate)

        total_steps = len(train_loader) * num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=0,
            num_training_steps=total_steps
        )

    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0

        for batch_idx, batch in enumerate(self.train_loader):
            frames = batch['frames'].to(self.device)
            text_tokens = {k: v.to(self.device) for k, v in batch['text_tokens'].items()}

            self.optimizer.zero_grad()

            video_features, text_features = self.model(frames, text_tokens)
            loss = self.criterion(video_features, text_features)

            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()

            if (batch_idx + 1) % 100 == 0:
                print(f"Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {loss.item():.4f}")

        return total_loss / len(self.train_loader)

    def evaluate(self):
        """Evaluate on validation set"""
        self.model.eval()
        total_loss = 0

        with torch.no_grad():
            for batch in self.val_loader:
                frames = batch['frames'].to(self.device)
                text_tokens = {k: v.to(self.device) for k, v in batch['text_tokens'].items()}

                video_features, text_features = self.model(frames, text_tokens)
                loss = self.criterion(video_features, text_features)
                total_loss += loss.item()

        return total_loss / len(self.val_loader)

    def train(self):
        """Full training loop"""
        for epoch in range(self.num_epochs):
            train_loss = self.train_epoch()
            val_loss = self.evaluate()

            print(f"Epoch {epoch + 1}/{self.num_epochs}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss: {val_loss:.4f}")

            # Save checkpoint
            torch.save(self.model.state_dict(), f"checkpoint_epoch_{epoch + 1}.pt")
