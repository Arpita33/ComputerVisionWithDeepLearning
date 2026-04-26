"""
Data loading utilities for video-text datasets
"""
import torch
from torch.utils.data import Dataset
import numpy as np
import cv2
from pathlib import Path


class VideoTextDataset(Dataset):
    """Generic video-text dataset loader"""

    def __init__(self, video_dir, annotation_file, num_frames=12, frame_size=(224, 224)):
        self.video_dir = Path(video_dir)
        self.num_frames = num_frames
        self.frame_size = frame_size

        # Load annotations
        self.data = []
        with open(annotation_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    video_id, caption = parts[0], parts[1]
                    self.data.append({'video_id': video_id, 'caption': caption})

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        video_id = item['video_id']
        caption = item['caption']

        # Load video frames
        frames = self._load_video(video_id)

        return {
            'video_id': video_id,
            'frames': frames,
            'caption': caption
        }

    def _load_video(self, video_id):
        """Load video and sample frames"""
        video_path = self.video_dir / f"{video_id}.mp4"

        if not video_path.exists():
            # Return dummy frames if video doesn't exist
            return torch.zeros(self.num_frames, 3, *self.frame_size)

        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample evenly across video
        frame_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)

        frames = []
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, self.frame_size)
                frames.append(frame)
            else:
                frames.append(np.zeros((self.frame_size[0], self.frame_size[1], 3), dtype=np.uint8))

        cap.release()

        # Convert to tensor
        frames = np.array(frames, dtype=np.float32) / 255.0
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (num_frames, 3, H, W)

        return frames
