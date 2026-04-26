"""
Utilities for preprocessing video data
"""
import cv2
import numpy as np
from pathlib import Path


def extract_frames(video_path, num_frames=12, frame_size=(224, 224)):
    """Extract frames from a video file"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, frame_size)
            frames.append(frame)

    cap.release()
    return np.array(frames, dtype=np.uint8)


def normalize_frames(frames, mean=None, std=None):
    """Normalize frame pixel values"""
    frames = frames.astype(np.float32) / 255.0

    if mean is None:
        mean = np.array([0.48145466, 0.4578275, 0.40821073])
    if std is None:
        std = np.array([0.26862954, 0.26130258, 0.27577711])

    for i in range(3):
        frames[:, :, :, i] = (frames[:, :, :, i] - mean[i]) / std[i]

    return frames


def create_video_list(video_dir, extension=".mp4"):
    """Create list of all videos in directory"""
    video_dir = Path(video_dir)
    videos = sorted(list(video_dir.glob(f"*{extension}")))
    return videos
