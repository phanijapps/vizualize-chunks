# Document Chunking Demo

A Streamlit application demonstrating various text chunking strategies for RAG (Retrieval-Augmented Generation) applications, including multimodal content processing for tables, images, and text.

## Features

- **Multiple Chunking Strategies**: Character-based, recursive, sentence-based, semantic, and multimodal chunking
- **Document Support**: PDF, DOC, DOCX, TXT, and MD files
- **Multimodal Processing**: Extracts and chunks tables, text blocks, and images separately
- **Interactive UI**: Real-time parameter adjustment and chunk visualization
- **Semantic Chunking**: Uses Ollama embeddings for intelligent content segmentation

## Quick Start

1. Install dependencies: `uv pip install -r requirements.txt`
2. Run the app: `uv run streamlit run src/app.py`
3. Open http://localhost:8501 in your browser

## Note: 
Multimodal not working yet.

## Goals

To provide developers with a comprehensive tool for experimenting with different document chunking approaches, enabling better RAG system performance through optimized content segmentation.
