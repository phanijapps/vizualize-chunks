"""
Multimodal chunking implementation for documents with tables, images, and text.
"""

import pandas as pd
from typing import List, Dict, Any, Tuple
import re
import base64
from io import BytesIO


def extract_tables_from_text(text: str) -> List[Dict[str, Any]]:
    """
    Extract tables from plain text using regex patterns and return structured data.

    Args:
        text (str): Input text that may contain tabular data

    Returns:
        List[Dict[str, Any]]: List of extracted tables with metadata
    """
    tables = []

    # Pattern to detect potential table-like structures
    lines = text.split('\n')
    potential_tables = []

    for i, line in enumerate(lines):
        # Look for lines with multiple separators (tabs, multiple spaces, pipes)
        if '\t' in line or '|' in line or re.search(r'\s{3,}', line):
            # Check if surrounding lines also look tabular
            start_idx = max(0, i - 2)
            end_idx = min(len(lines), i + 15)

            table_lines = []
            for j in range(start_idx, end_idx):
                if '\t' in lines[j] or '|' in lines[j] or re.search(r'\s{3,}', lines[j]):
                    table_lines.append(lines[j])
                else:
                    break

            if len(table_lines) >= 3:  # At least header + 2 data rows
                potential_tables.append((start_idx, table_lines))

    # Convert potential tables to structured data
    for table_idx, (start_line, table_lines) in enumerate(potential_tables):
        try:
            table_text = '\n'.join(table_lines)

            # Handle different separators
            if '\t' in table_text:
                df = pd.read_csv(pd.io.common.StringIO(table_text), sep='\t', header=0)
            elif '|' in table_text:
                df = pd.read_csv(pd.io.common.StringIO(table_text), sep='|', header=0)
            else:
                # Try to parse space-separated values
                df = pd.read_csv(pd.io.common.StringIO(table_text), sep=r'\s{2,}', header=0, engine='python')

            if not df.empty and len(df.columns) > 1:
                table_data = {
                    'type': 'table',
                    'index': table_idx,
                    'dataframe': df,
                    'shape': df.shape,
                    'columns': list(df.columns),
                    'source_line': start_line,
                    'content': df.to_markdown(index=False)
                }
                tables.append(table_data)
        except Exception as e:
            # If parsing fails, store as raw text
            table_data = {
                'type': 'table_raw',
                'index': table_idx,
                'content': '\n'.join(table_lines),
                'source_line': start_line,
                'error': str(e)
            }
            tables.append(table_data)

    return tables


def extract_images_from_text(text: str) -> List[Dict[str, Any]]:
    """
    Placeholder for image extraction from documents.
    In a full implementation, this would use libraries like PyPDF2, pdfplum, or OCR tools.

    Args:
        text (str): Input text (placeholder - actual implementation would process binary data)

    Returns:
        List[Dict[str, Any]]: List of extracted images with metadata
    """
    # This is a placeholder - actual image extraction would require processing binary files
    # For now, we'll return empty list and note that image extraction needs file-level processing
    return []


def extract_text_blocks(text: str, tables: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract text blocks from document, excluding table regions.

    Args:
        text (str): Full document text
        tables (List[Dict[str, Any]]): List of extracted tables to exclude

    Returns:
        List[Dict[str, Any]]: List of text blocks with metadata
    """
    lines = text.split('\n')
    text_blocks = []

    # Mark table regions
    table_regions = set()
    for table in tables:
        if 'source_line' in table:
            start = table['source_line']
            # Estimate table size (this is approximate)
            table_size = len(table.get('content', '').split('\n'))
            for i in range(start, min(start + table_size, len(lines))):
                table_regions.add(i)

    # Extract text blocks between tables
    current_block = []
    current_start = 0

    for i, line in enumerate(lines):
        if i in table_regions:
            # End current text block if it exists
            if current_block:
                text_blocks.append({
                    'type': 'text',
                    'content': '\n'.join(current_block),
                    'start_line': current_start,
                    'end_line': i - 1
                })
                current_block = []
            # Skip table lines
            continue

        if line.strip():  # Non-empty line
            if not current_block:
                current_start = i
            current_block.append(line)
        else:
            # Empty line - end current block
            if current_block:
                text_blocks.append({
                    'type': 'text',
                    'content': '\n'.join(current_block),
                    'start_line': current_start,
                    'end_line': i - 1
                })
                current_block = []

    # Add final block if exists
    if current_block:
        text_blocks.append({
            'type': 'text',
            'content': '\n'.join(current_block),
            'start_line': current_start,
            'end_line': len(lines) - 1
        })

    return text_blocks


def chunk_multimodal_content(content_items: List[Dict[str, Any]], **kwargs) -> List[Dict[str, Any]]:
    """
    Chunk different types of content appropriately.

    Args:
        content_items (List[Dict[str, Any]]): List of content items (tables, images, text)
        **kwargs: Chunking parameters

    Returns:
        List[Dict[str, Any]]: List of chunked content with metadata
    """
    chunks = []

    for item in content_items:
        if item['type'] == 'table':
            # Chunk tables by rows
            df = item['dataframe']
            chunk_size = kwargs.get('table_chunk_size', 10)

            for i in range(0, len(df), chunk_size):
                chunk_df = df.iloc[i:i + chunk_size].copy()
                chunk = {
                    'type': 'table_chunk',
                    'original_index': item['index'],
                    'chunk_index': i // chunk_size,
                    'dataframe': chunk_df,
                    'shape': chunk_df.shape,
                    'columns': list(chunk_df.columns),
                    'content': chunk_df.to_markdown(index=False)
                }
                chunks.append(chunk)

        elif item['type'] == 'image':
            # For images, create single chunks (no splitting)
            chunks.append(item)

        elif item['type'] == 'text':
            # Chunk text using character-based splitting
            text = item['content']
            chunk_size = kwargs.get('text_chunk_size', 500)
            overlap = kwargs.get('text_overlap', 50)

            for i in range(0, len(text), chunk_size - overlap):
                chunk_text = text[i:i + chunk_size]
                if len(chunk_text.strip()) > 0:  # Only add non-empty chunks
                    chunk = {
                        'type': 'text_chunk',
                        'original_index': item.get('start_line', 0),
                        'chunk_index': i // (chunk_size - overlap),
                        'content': chunk_text,
                        'length': len(chunk_text)
                    }
                    chunks.append(chunk)

        elif item['type'] == 'table_raw':
            # Handle raw table text
            chunk = {
                'type': 'table_raw_chunk',
                'original_index': item['index'],
                'content': item['content'],
                'length': len(item['content'])
            }
            chunks.append(chunk)

    return chunks


def process_multimodal_document(text: str, **kwargs) -> Dict[str, Any]:
    """
    Main function to process a document and extract multimodal content.

    Args:
        text (str): Document text content
        **kwargs: Processing parameters

    Returns:
        Dict[str, Any]: Processed multimodal content
    """
    # Extract different content types
    tables = extract_tables_from_text(text)
    images = extract_images_from_text(text)
    text_blocks = extract_text_blocks(text, tables)

    # Combine all content
    all_content = tables + images + text_blocks

    # Chunk the content
    chunks = chunk_multimodal_content(all_content, **kwargs)

    return {
        'tables': tables,
        'images': images,
        'text_blocks': text_blocks,
        'all_content': all_content,
        'chunks': chunks,
        'summary': {
            'total_tables': len(tables),
            'total_images': len(images),
            'total_text_blocks': len(text_blocks),
            'total_chunks': len(chunks)
        }
    }


def format_multimodal_chunk_for_display(chunk: Dict[str, Any]) -> str:
    """
    Format a multimodal chunk for display in the Streamlit app.

    Args:
        chunk (Dict[str, Any]): Multimodal chunk data

    Returns:
        str: Formatted string representation
    """
    if chunk['type'] == 'table_chunk':
        formatted = f"**Table {chunk['original_index'] + 1}, Chunk {chunk['chunk_index'] + 1}**\n"
        formatted += f"Shape: {chunk['shape'][0]} rows × {chunk['shape'][1]} columns\n\n"
        formatted += chunk['content']

    elif chunk['type'] == 'text_chunk':
        formatted = f"**Text Chunk {chunk['chunk_index'] + 1}**\n"
        formatted += f"Length: {chunk['length']} characters\n\n"
        formatted += chunk['content'][:300] + ('...' if len(chunk['content']) > 300 else '')

    elif chunk['type'] == 'table_raw_chunk':
        formatted = f"**Raw Table {chunk['original_index'] + 1}**\n"
        formatted += f"Length: {chunk['length']} characters\n\n"
        formatted += chunk['content']

    elif chunk['type'] == 'image':
        formatted = f"**Image {chunk.get('index', 0) + 1}**\n"
        formatted += f"Source: {chunk.get('source', 'Unknown')}\n"
        formatted += "[Image content would be displayed here]"

    else:
        formatted = f"**{chunk['type'].title()}**\n"
        formatted += str(chunk.get('content', 'No content'))

    return formatted
