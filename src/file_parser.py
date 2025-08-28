"""
File parsing utilities for extracting text from various document formats.
"""

from langchain_unstructured import UnstructuredLoader
import tempfile
import os


def parse_uploaded_file(uploaded_file) -> str:
    """
    Parses the uploaded file and extracts text content.

    Args:
        uploaded_file: File path (str) or object with .name and .read().

    Returns:
        str: Extracted text from the file.

    Raises:
        ValueError: If the file format is not supported.
    """
    if isinstance(uploaded_file, str):
        # Gradio: file is a path
        file_path = uploaded_file
        file_extension = file_path.split('.')[-1].lower()
    else:
        # Streamlit: uploaded_file object
        file_extension = uploaded_file.name.split('.')[-1].lower()

        if file_extension not in ['pdf', 'doc', 'docx', 'txt', 'md']:
            raise ValueError(f"Unsupported file format: {file_extension}")

        # Create a temporary file to save the uploaded content
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_extension}") as temp_file:
            temp_file.write(uploaded_file.read())
            file_path = temp_file.name

    if file_extension not in ['pdf', 'doc', 'docx', 'txt', 'md']:
        raise ValueError(f"Unsupported file format: {file_extension}")

    try:
        loader = UnstructuredLoader(file_path)
        documents = loader.load()
        text = "\n".join([doc.page_content for doc in documents])
        return text
    finally:
        # Clean up the temporary file if we created one
        if not isinstance(uploaded_file, str):
            os.unlink(file_path)
