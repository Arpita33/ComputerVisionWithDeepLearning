"""
Example usage of CLIP4Clip
"""
import torch
from transformers import AutoTokenizer

from clip4clip_core import CLIP4ClipModel
from retrieval import VideoRetrieval


def example_basic_usage():
    """Basic usage example"""
    print("=== Basic CLIP4Clip Usage ===\n")

    # Initialize model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIP4ClipModel(num_frames=12).to(device)

    # Create dummy video and text
    dummy_frames = torch.randn(2, 12, 3, 224, 224).to(device)  # 2 videos, 12 frames each

    tokenizer = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32")
    texts = ["a person running", "a cat sleeping"]
    text_tokens = tokenizer(texts, return_tensors="pt", padding=True).to(device)

    # Forward pass
    with torch.no_grad():
        video_features, text_features = model(dummy_frames, text_tokens)

    print(f"Video features shape: {video_features.shape}")
    print(f"Text features shape: {text_features.shape}")
    print(f"Video features: {video_features}")
    print(f"Text features: {text_features}\n")


def example_retrieval():
    """Retrieval example"""
    print("=== Video-Text Retrieval Example ===\n")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CLIP4ClipModel(num_frames=12).to(device)

    # Create retrieval engine
    retrieval = VideoRetrieval(model, device)

    # Create dummy video features
    video_features = torch.randn(100, 256).numpy()  # 100 videos

    # Retrieve videos for a query
    query = "a person dancing"
    top_indices, scores = retrieval.retrieve_videos(query, video_features, top_k=5)

    print(f"Query: '{query}'")
    print(f"Top 5 retrieved video indices: {top_indices}")
    print(f"Similarity scores: {scores}\n")


def example_training_setup():
    """Training setup example"""
    print("=== Training Setup Example ===\n")

    from torch.utils.data import DataLoader, TensorDataset
    from train_utils import Trainer

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Create dummy data
    dummy_frames = torch.randn(32, 12, 3, 224, 224)  # 32 videos
    dummy_texts = ["video caption"] * 32

    # Create dataset
    dataset = TensorDataset(dummy_frames)
    train_loader = DataLoader(dataset, batch_size=4)

    # Create model and trainer
    model = CLIP4ClipModel(num_frames=12).to(device)

    # Note: Full trainer requires properly formatted data
    print("Model created successfully")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}\n")


if __name__ == "__main__":
    example_basic_usage()
    example_retrieval()
    example_training_setup()
