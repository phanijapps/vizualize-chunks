"""
Sentence-based text chunking implementation.
"""

from langchain.text_splitter import NLTKTextSplitter
import nltk

# Download NLTK data if not present
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


def chunk_text_sentence(text: str, chunk_size: int = 3, chunk_overlap: int = 1) -> list[str]:
    """
    Splits the input text into chunks based on sentences.

    Args:
        text (str): The input text to be chunked.
        chunk_size (int): The number of sentences per chunk.
        chunk_overlap (int): The number of sentences to overlap between chunks.

    Returns:
        list[str]: A list of text chunks.
    """
    splitter = NLTKTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)
