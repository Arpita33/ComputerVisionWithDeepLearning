"""
Video retrieval and evaluation metrics
"""
import torch
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class VideoRetrieval:
    """Video-to-text and text-to-video retrieval"""

    def __init__(self, model, device='cuda'):
        self.model = model
        self.device = device

    def retrieve_videos(self, query_text, video_features, top_k=5):
        """Retrieve top-k videos for a text query"""
        with torch.no_grad():
            # Encode query text
            text_tokens = self.model.tokenizer(
                query_text, return_tensors="pt", padding=True, truncation=True
            )
            text_tokens = {k: v.to(self.device) for k, v in text_tokens.items()}
            _, query_features = self.model(None, text_tokens)
            query_features = query_features.cpu().numpy()

        # Compute similarities
        similarities = cosine_similarity(query_features, video_features)[0]
        top_indices = np.argsort(-similarities)[:top_k]

        return top_indices, similarities[top_indices]

    def retrieve_texts(self, video_frames, text_features, top_k=5):
        """Retrieve top-k texts for a video"""
        with torch.no_grad():
            video_frames = video_frames.unsqueeze(0).to(self.device)
            query_features, _ = self.model(video_frames, None)
            query_features = query_features.cpu().numpy()

        # Compute similarities
        similarities = cosine_similarity(query_features, text_features)[0]
        top_indices = np.argsort(-similarities)[:top_k]

        return top_indices, similarities[top_indices]


def compute_recall_at_k(similarities_matrix, k=5):
    """
    Compute recall@k for retrieval
    similarities_matrix: (n_queries, n_docs) similarity scores
    """
    recalls = []
    for i in range(similarities_matrix.shape[0]):
        top_k_indices = np.argsort(-similarities_matrix[i])[:k]
        if i in top_k_indices:
            recalls.append(1)
        else:
            recalls.append(0)
    return np.mean(recalls)


def compute_mrr(similarities_matrix):
    """Compute mean reciprocal rank"""
    mrrs = []
    for i in range(similarities_matrix.shape[0]):
        ranked = np.argsort(-similarities_matrix[i])
        rank = np.where(ranked == i)[0][0] + 1
        mrrs.append(1.0 / rank)
    return np.mean(mrrs)
