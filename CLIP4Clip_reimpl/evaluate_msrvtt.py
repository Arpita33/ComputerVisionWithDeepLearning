"""
Main evaluation script for MSRVTT dataset
"""
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import numpy as np
from pathlib import Path

from clip4clip_core import CLIP4ClipModel
from data_loader import VideoTextDataset
from retrieval import compute_recall_at_k, compute_mrr


def evaluate_msrvtt(model_path, video_dir, annotation_file, device='cuda'):
    """Evaluate CLIP4Clip on MSRVTT"""

    # Load model
    model = CLIP4ClipModel()
    model.load_state_dict(torch.load(model_path))
    model = model.to(device)
    model.eval()

    # Load dataset
    dataset = VideoTextDataset(video_dir, annotation_file)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")

    # Collect all features
    all_video_features = []
    all_text_features = []

    with torch.no_grad():
        for batch in dataloader:
            frames = batch['frames'].to(device)
            captions = batch['caption']

            # Tokenize captions
            text_tokens = tokenizer(
                captions, return_tensors="pt", padding=True, truncation=True
            )
            text_tokens = {k: v.to(device) for k, v in text_tokens.items()}

            # Forward pass
            video_feat, text_feat = model(frames, text_tokens)

            all_video_features.append(video_feat.cpu().numpy())
            all_text_features.append(text_feat.cpu().numpy())

    video_features = np.concatenate(all_video_features, axis=0)
    text_features = np.concatenate(all_text_features, axis=0)

    # Compute similarities
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(video_features, text_features)

    # Compute metrics
    r1_v2t = compute_recall_at_k(similarities, k=1)
    r5_v2t = compute_recall_at_k(similarities, k=5)
    r10_v2t = compute_recall_at_k(similarities, k=10)
    mrr_v2t = compute_mrr(similarities)

    r1_t2v = compute_recall_at_k(similarities.T, k=1)
    r5_t2v = compute_recall_at_k(similarities.T, k=5)
    r10_t2v = compute_recall_at_k(similarities.T, k=10)
    mrr_t2v = compute_mrr(similarities.T)

    print("Video-to-Text Retrieval:")
    print(f"  R@1: {r1_v2t:.4f}")
    print(f"  R@5: {r5_v2t:.4f}")
    print(f"  R@10: {r10_v2t:.4f}")
    print(f"  MRR: {mrr_v2t:.4f}")

    print("\nText-to-Video Retrieval:")
    print(f"  R@1: {r1_t2v:.4f}")
    print(f"  R@5: {r5_t2v:.4f}")
    print(f"  R@10: {r10_t2v:.4f}")
    print(f"  MRR: {mrr_t2v:.4f}")

    return {
        'v2t': {'r1': r1_v2t, 'r5': r5_v2t, 'r10': r10_v2t, 'mrr': mrr_v2t},
        't2v': {'r1': r1_t2v, 'r5': r5_t2v, 'r10': r10_t2v, 'mrr': mrr_t2v}
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--video_dir", required=True)
    parser.add_argument("--annotation_file", required=True)
    parser.add_argument("--device", default="cuda")

    args = parser.parse_args()
    evaluate_msrvtt(args.model_path, args.video_dir, args.annotation_file, args.device)
