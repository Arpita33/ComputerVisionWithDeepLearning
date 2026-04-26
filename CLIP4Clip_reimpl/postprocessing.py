"""
Postprocessing and result formatting
"""
import json
import numpy as np
from pathlib import Path


def format_retrieval_results(indices, scores, video_ids=None):
    """Format retrieval results"""
    results = []
    for idx, score in zip(indices, scores):
        result = {
            'rank': len(results) + 1,
            'score': float(score),
            'video_id': video_ids[idx] if video_ids else idx
        }
        results.append(result)
    return results


def save_results(results, output_path):
    """Save results to JSON"""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)


def load_results(results_path):
    """Load results from JSON"""
    with open(results_path, 'r') as f:
        results = json.load(f)
    return results


def compute_metrics_summary(metrics):
    """Compute summary statistics"""
    summary = {
        'avg_recall_1': np.mean([m['recall_1'] for m in metrics if 'recall_1' in m]),
        'avg_recall_5': np.mean([m['recall_5'] for m in metrics if 'recall_5' in m]),
        'avg_recall_10': np.mean([m['recall_10'] for m in metrics if 'recall_10' in m]),
    }
    return summary
