"""
Gradio app which has the UI components to interact with documents and demonstrate
c    html_output += "<div style='border: 1px solid #ddd; padding: 15px; border-radius: 5px; background-color: #fafafa; font-family: monospace; line-height: 1.6; margin-bottom: 20px;'>"
        # For text-based chunking, show the text with color codingunking.
1. Upload Document
2. Chunking style per tab (Character, Recursive, Sentence)
3. Display Chunked Output formatted and color coded
"""

import gradio as gr
import asyncio
from file_parser import parse_uploaded_file
from character_chunker import chunk_text_character
from recursive_chunker import chunk_text_recursive
from sentence_chunker import chunk_text_sentence
from semantic_chunker import chunk_text_semantic
from multimodal_chunker import process_multimodal_document, format_multimodal_chunk_for_display


async def chunk_document(file, strategy, chunk_size_char, overlap_char, separators_rec, chunk_size_sent, overlap_sent, model_name, breakpoint_method, threshold, table_chunk_size, text_chunk_size, text_overlap, rec_chunk_size=None, rec_overlap=None, progress=gr.Progress()):
    progress(0.1, desc="Initializing...")
    await asyncio.sleep(0.5)

    if file is None:
        return "<p style='color: red;'>Please upload a file</p>", ""

    try:
        progress(0.3, desc="Parsing uploaded file...")
        await asyncio.sleep(0.5)
        file_content = parse_uploaded_file(file)
        progress(0.5, desc="File parsed successfully")
        await asyncio.sleep(0.3)
    except Exception as e:
        return f"<p style='color: red;'>Error parsing file: {e}</p>", ""

    chunks = []
    summary_info = ""

    progress(0.6, desc=f"Generating {strategy.lower()} chunks...")
    await asyncio.sleep(0.5)

    if strategy == "Character Chunking":
        chunks = chunk_text_character(file_content, chunk_size_char, overlap_char)
        progress(0.8, desc="Character chunks created")
        await asyncio.sleep(0.3)
    elif strategy == "Recursive Chunking":
        rec_size = rec_chunk_size if rec_chunk_size is not None else chunk_size_char
        rec_overlap_val = rec_overlap if rec_overlap is not None else overlap_char
        chunks = chunk_text_recursive(file_content, rec_size, rec_overlap_val, separators_rec)
        progress(0.8, desc="Recursive chunks created")
        await asyncio.sleep(0.3)
    elif strategy == "Sentence Chunking":
        chunks = chunk_text_sentence(file_content, chunk_size_sent, overlap_sent)
        progress(0.8, desc="Sentence chunks created")
        await asyncio.sleep(0.3)
    elif strategy == "Semantic Chunking":
        try:
            progress(0.7, desc="Generating semantic embeddings...")
            await asyncio.sleep(0.5)
            chunks = chunk_text_semantic(
                file_content,
                model_name=model_name,
                breakpoint_threshold_type=breakpoint_method,
                breakpoint_threshold_amount=threshold
            )
            progress(0.9, desc="Semantic chunks generated")
            await asyncio.sleep(0.3)
        except Exception as e:
            progress(0.9, desc=f"Error: {str(e)}")
            return f"<p style='color: red;'>Error generating semantic chunks: {str(e)}</p>", ""
    elif strategy == "Multimodal Chunking":
        try:
            progress(0.7, desc="Processing multimodal content...")
            await asyncio.sleep(0.5)
            multimodal_result = process_multimodal_document(
            file_content,
            table_chunk_size=table_chunk_size,
            text_chunk_size=text_chunk_size,
            text_overlap=text_overlap
        )
            chunks = multimodal_result['chunks']
            summary = multimodal_result['summary']
            summary_info = f"Found: {summary['total_tables']} tables, {summary['total_images']} images, {summary['total_text_blocks']} text blocks<br>Generated: {summary['total_chunks']} multimodal chunks"
            progress(0.9, desc="Multimodal processing complete")
            await asyncio.sleep(0.3)
        except Exception as e:
            progress(0.9, desc=f"Error: {str(e)}")
            return f"<p style='color: red;'>Error processing multimodal content: {str(e)}</p>", ""

    progress(0.95, desc="Formatting display...")
    await asyncio.sleep(0.5)

    # Format output
    if not chunks:
        return "<p>No chunks generated</p>", summary_info

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#17becf', '#bcbd22', '#7f7f7f', '#e377c2']

    # Create color-coded text display
    html_output = f"<h3>📄 {strategy} Results</h3>"
    if summary_info:
        html_output += f"<p>{summary_info}</p>"

    # Wrap the entire output in a scrollable container
    html_output += "<div style='max-height: 600px; overflow-y: auto; border: 1px solid #ddd; padding: 15px; border-radius: 5px; background-color: #fafafa;'>"

    # Show original text with chunks highlighted
    html_output += "<h4>📝 Original Text with Chunk Boundaries</h4>"

    # Add chunk count info
    total_chunks = len(chunks)
    display_count = min(15, total_chunks)
    if total_chunks > 15:
        html_output += f"<p style='color: #666; font-size: 14px;'>Showing first {display_count} of {total_chunks} chunks</p>"
    else:
        html_output += f"<p style='color: #666; font-size: 14px;'>Total chunks: {total_chunks}</p>"

    html_output += "<div style='border: 1px solid #ddd; padding: 15px; border-radius: 5px; background-color: #fafafa; font-family: monospace; line-height: 1.6; margin-bottom: 20px;'>"
    # For text-based chunking, show the text with color coding
    if strategy in ["Character Chunking", "Recursive Chunking", "Sentence Chunking", "Semantic Chunking"]:
        # Show chunks in a structured format instead of trying to highlight in full text
        html_output += "<div style='background-color: #2c3e50; color: white; padding: 15px; border-radius: 5px; margin-bottom: 20px;'>"
        html_output += "<h5 style='color: #ecf0f1; margin-top: 0;'>📄 Chunked Content Preview</h5>"

        for i, chunk in enumerate(chunks[:15]):  # Show first 15 chunks
            color = colors[i % len(colors)]
            chunk_preview = chunk  # Show full chunk content

            html_output += f"""
            <div style="
                background-color: {color};
                color: white;
                padding: 10px;
                margin: 8px 0;
                border-radius: 5px;
                border-left: 4px solid #ecf0f1;
                font-family: monospace;
                font-size: 14px;
                line-height: 1.4;
            ">
                <strong style="color: #ecf0f1;">Chunk {i+1}:</strong><br>
                {chunk_preview}
            </div>
            """

        html_output += "</div>"

        # Close the scrollable container
        html_output += "</div>"
    else:
        # For multimodal chunking, fall back to the original display
        display_chunks = chunks[:15]
        total_chunks = len(chunks)
        showing_message = f"Showing first {len(display_chunks)} of {total_chunks} chunks" if total_chunks > 15 else f"Total chunks: {total_chunks}"
        html_output += f"<p>{showing_message}</p>"

        for i, chunk in enumerate(display_chunks):
            color = colors[i % len(colors)]
            chunk_content = format_multimodal_chunk_for_display(chunk)
            chunk_preview = chunk_content[:300] + ('...' if len(chunk_content) > 300 else '')

            if chunk['type'].startswith('table'):
                type_color = '#2ca02c'
                type_icon = '📊'
            elif chunk['type'].startswith('image'):
                type_color = '#ff7f0e'
                type_icon = '🖼️'
            else:
                type_color = color
                type_icon = '📝'

            html_output += f"""
            <div style="
                border-left: 4px solid {type_color};
                padding: 10px;
                margin: 10px 0;
                background-color: #f8f9fa;
                border-radius: 5px;
            ">
                <strong style="color: {type_color};">{type_icon} {chunk['type'].replace('_', ' ').title()} {i+1}</strong>
                <br>
                <span style="color: #333; font-family: monospace;">{chunk_preview}</span>
            </div>
            """

        # Close the scrollable container
        html_output += "</div>"

    progress(1.0, desc="Complete!")
    await asyncio.sleep(0.2)
    return html_output, summary_info


def update_visibility(strategy):
    return {
        char_group: gr.update(visible=strategy == "Character Chunking"),
        rec_group: gr.update(visible=strategy == "Recursive Chunking"),
        sent_group: gr.update(visible=strategy == "Sentence Chunking"),
        sem_group: gr.update(visible=strategy == "Semantic Chunking"),
        multi_group: gr.update(visible=strategy == "Multimodal Chunking")
    }


with gr.Blocks(title="Document Chunking Demo") as demo:
    # Professional banner
    gr.HTML("""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    ">
        <h1 style="
            margin: 0;
            font-size: 2.5em;
            font-weight: 700;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
            letter-spacing: 2px;
        ">📊 CHUNK VISUALIZER</h1>
        <p style="
            margin: 10px 0 0 0;
            font-size: 1.1em;
            opacity: 0.9;
            font-weight: 300;
        ">Interactive Document Chunking Demonstration Tool</p>
    </div>
    """)
    
    gr.Markdown("# Document Chunking Demo")

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="Choose a file", file_types=[".pdf", ".doc", ".docx", ".txt", ".md"])

            strategy = gr.Dropdown(
                ["Character Chunking", "Recursive Chunking", "Sentence Chunking", "Semantic Chunking", "Multimodal Chunking"],
                label="Select Chunking Method",
                value="Character Chunking"
            )

            with gr.Group(visible=True) as char_group:
                gr.Markdown("**Character Settings**")
                chunk_size_char = gr.Slider(100, 2000, value=500, step=50, label="Chunk Size (characters)")
                overlap_char = gr.Slider(0, 500, value=50, step=10, label="Overlap (characters)")

            with gr.Group(visible=False) as rec_group:
                gr.Markdown("**Recursive Settings**")
                rec_chunk_size = gr.Slider(100, 2000, value=500, step=50, label="Chunk Size (characters)")
                rec_overlap = gr.Slider(0, 500, value=50, step=10, label="Overlap (characters)")
                separators_rec = gr.CheckboxGroup(
                    [".", "!", "?", "\n", " "],
                    label="Separators (in priority order)",
                    value=["\n", "."]
                )

            with gr.Group(visible=False) as sent_group:
                gr.Markdown("**Sentence Settings**")
                chunk_size_sent = gr.Slider(1, 10, value=3, step=1, label="Sentences per Chunk")
                overlap_sent = gr.Slider(0, 5, value=1, step=1, label="Overlap (sentences)")

            with gr.Group(visible=False) as sem_group:
                gr.Markdown("**Semantic Settings**")
                gr.Markdown("⚠️ Requires Ollama to be running locally with an embedding model")
                model_name = gr.Dropdown(
                    ["nomic-embed-text", "mxbai-embed-large", "all-minilm"],
                    label="Embedding Model",
                    value="nomic-embed-text"
                )
                breakpoint_method = gr.Dropdown(
                    ["percentile", "standard_deviation", "interquartile"],
                    label="Breakpoint Method",
                    value="percentile"
                )
                threshold = gr.Slider(0.1, 99.0, value=95.0, step=1.0, label="Breakpoint Threshold")

            with gr.Group(visible=False) as multi_group:
                gr.Markdown("**Multimodal Settings**")
                gr.Markdown("🎭 Extracts tables, images, and text from documents and chunks each appropriately")
                table_chunk_size = gr.Slider(5, 50, value=10, step=5, label="Table Rows per Chunk")
                text_chunk_size = gr.Slider(200, 2000, value=500, step=100, label="Text Chunk Size (chars)")
                text_overlap = gr.Slider(0, 500, value=50, step=25, label="Text Overlap (chars)")

            generate_btn = gr.Button("Generate Chunks", variant="primary")

        with gr.Column(scale=2):
            output_display = gr.HTML(label="Chunked Output")
            summary_display = gr.HTML(label="Summary")

    strategy.change(
        update_visibility,
        inputs=strategy,
        outputs=[char_group, rec_group, sent_group, sem_group, multi_group]
    )

    generate_btn.click(
        chunk_document,
        inputs=[
            file_input, strategy, chunk_size_char, overlap_char, separators_rec,
            chunk_size_sent, overlap_sent, model_name, breakpoint_method, threshold,
            table_chunk_size, text_chunk_size, text_overlap, rec_chunk_size, rec_overlap
        ],
        outputs=[output_display, summary_display]
    )

    gr.Markdown("""
    ### How to use:
    1. **Upload** a document (PDF, DOC, DOCX, TXT, or MD)
    2. **Select** a chunking strategy
    3. **Adjust** the parameters as needed
    4. **Click** "Generate Chunks" to see the results
    
    **Display Features:**
    - 📝 **Original Text with Chunk Boundaries**: See the actual text with color-coded chunks
    - 📄 **Chunked Content Preview**: View each chunk in a structured format with distinct colors""")

if __name__ == "__main__":
    demo.launch()
