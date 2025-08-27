"""
Character-based text chunking implementation.
"""

from langchain.text_splitter import CharacterTextSplitter


def chunk_text_character(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """
    Splits the input text into chunks based on character count.

    Args:
        text (str): The input text to be chunked.
        chunk_size (int): The size of each chunk in characters.
        chunk_overlap (int): The number of characters to overlap between chunks.

    Returns:
        list[str]: A list of text chunks.
    """
    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)
