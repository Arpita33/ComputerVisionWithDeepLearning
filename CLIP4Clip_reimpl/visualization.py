"""
Visualization utilities for results
"""
import matplotlib.pyplot as plt
import numpy as np


def plot_retrieval_results(query, retrieved_videos, scores, save_path=None):
    """Plot retrieval results"""
    fig, axes = plt.subplots(1, len(retrieved_videos), figsize=(15, 3))

    for i, (video, score) in enumerate(zip(retrieved_videos, scores)):
        ax = axes[i] if len(retrieved_videos) > 1 else axes
        ax.imshow(video)
        ax.set_title(f"Score: {score:.3f}")
        ax.axis('off')

    fig.suptitle(f"Query: {query}", fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()


def plot_metrics(metrics_dict, save_path=None):
    """Plot evaluation metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Video-to-Text
    v2t_metrics = metrics_dict['v2t']
    ax = axes[0]
    ax.bar(['R@1', 'R@5', 'R@10', 'MRR'],
           [v2t_metrics['r1'], v2t_metrics['r5'], v2t_metrics['r10'], v2t_metrics['mrr']])
    ax.set_title('Video-to-Text Retrieval')
    ax.set_ylim([0, 1])

    # Text-to-Video
    t2v_metrics = metrics_dict['t2v']
    ax = axes[1]
    ax.bar(['R@1', 'R@5', 'R@10', 'MRR'],
           [t2v_metrics['r1'], t2v_metrics['r5'], t2v_metrics['r10'], t2v_metrics['mrr']])
    ax.set_title('Text-to-Video Retrieval')
    ax.set_ylim([0, 1])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
