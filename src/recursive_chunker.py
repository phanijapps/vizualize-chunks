"""
Recursive text chunking implementation.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter


def chunk_text_recursive(text: str, chunk_size: int = 500, chunk_overlap: int = 50, separators: list[str] = None) -> list[str]:
    """
    Splits the input text into chunks using recursive splitting based on separators.

    Args:
        text (str): The input text to be chunked.
        chunk_size (int): The size of each chunk in characters.
        chunk_overlap (int): The number of characters to overlap between chunks.
        separators (list[str]): List of separators to use for splitting, in order of priority.

    Returns:
        list[str]: A list of text chunks.
    """
    if separators is None:
        separators = ["\n\n", "\n", " ", ""]

    splitter = RecursiveCharacterTextSplitter(
        separators=separators,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)
