"""
Semantic text chunking implementation using embeddings.
"""

from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings


def chunk_text_semantic(text: str, model_name: str = "nomic-embed-text:latest", breakpoint_threshold_type: str = "percentile", breakpoint_threshold_amount: float = 95.0) -> list[str]:
    """
    Splits the input text into chunks based on semantic similarity using embeddings.

    Args:
        text (str): The input text to be chunked.
        model_name (str): The Ollama model to use for embeddings.
        breakpoint_threshold_type (str): Method for determining breakpoints ("percentile", "standard_deviation", "interquartile").
        breakpoint_threshold_amount (float): Threshold value for breakpoint determination.

    Returns:
        list[str]: A list of semantically coherent text chunks.
    """
    # Initialize Ollama embeddings
    embeddings = OllamaEmbeddings(model=model_name)

    # Create semantic chunker
    semantic_chunker = SemanticChunker(
        embeddings=embeddings,
        breakpoint_threshold_type=breakpoint_threshold_type,
        breakpoint_threshold_amount=breakpoint_threshold_amount,
    )

    return semantic_chunker.split_text(text)
