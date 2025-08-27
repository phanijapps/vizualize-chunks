"""
Streamlit app which has the UI components to interact with documents and demonstrate
chunking.
1. Upload Document
2. Chunking style per tab (Character, Recursive, Sentence)
3. Display Chunked Output formatted and color coded
"""

import streamlit as st
from file_parser import parse_uploaded_file
from character_chunker import chunk_text_character
from recursive_chunker import chunk_text_recursive
from sentence_chunker import chunk_text_sentence
from semantic_chunker import chunk_text_semantic
from multimodal_chunker import process_multimodal_document, format_multimodal_chunk_for_display
from semantic_chunker import chunk_text_semantic


def main():
    st.title("Document Chunking Demo")

    # Sidebar for all controls
    with st.sidebar:
        st.header("Document Upload & Chunking Controls")

        # File upload
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=["pdf", "doc", "docx", "txt", "md"],
            help="Supported formats: PDF, DOC, DOCX, TXT, MD"
        )

        file_content = None
        if uploaded_file is not None:
            st.success(f"File uploaded: {uploaded_file.name}")
            try:
                file_content = parse_uploaded_file(uploaded_file)
                st.info(f"Extracted {len(file_content)} characters.")
            except Exception as e:
                st.error(f"Error parsing file: {e}")
                file_content = None

        # Chunking strategy selection
        if file_content:
            st.header("Chunking Strategy")

            strategy = st.selectbox(
                "Select Chunking Method",
                ["Character Chunking", "Recursive Chunking", "Sentence Chunking", "Semantic Chunking", "Multimodal Chunking"],
                help="Choose the chunking algorithm to apply"
            )

            st.header("Parameters")

            # Dynamic controls based on strategy
            if strategy == "Character Chunking":
                st.subheader("Character-based Settings")
                chunk_size = st.slider("Chunk Size (characters)", min_value=100, max_value=2000, value=500, step=50)
                overlap = st.slider("Overlap (characters)", min_value=0, max_value=500, value=50, step=10)

                if st.button("Generate Chunks", type="primary"):
                    chunks = chunk_text_character(file_content, chunk_size, overlap)
                    st.session_state.chunks = chunks
                    st.session_state.strategy = strategy
                    st.success(f"Generated {len(chunks)} chunks!")

            elif strategy == "Recursive Chunking":
                st.subheader("Recursive Settings")
                chunk_size = st.slider("Chunk Size (characters)", min_value=100, max_value=2000, value=500, step=50, key="rec_size")
                overlap = st.slider("Overlap (characters)", min_value=0, max_value=500, value=50, step=10, key="rec_overlap")
                separators = st.multiselect(
                    "Separators (in priority order)",
                    [".", "!", "?", "\n", " "],
                    default=["\n", "."],
                    help="Separators used for recursive splitting"
                )

                if st.button("Generate Chunks", type="primary"):
                    chunks = chunk_text_recursive(file_content, chunk_size, overlap, separators)
                    st.session_state.chunks = chunks
                    st.session_state.strategy = strategy
                    st.success(f"Generated {len(chunks)} chunks!")

            elif strategy == "Sentence Chunking":
                st.subheader("Sentence-based Settings")
                chunk_size = st.slider("Sentences per Chunk", min_value=1, max_value=10, value=3, step=1, key="sent_size")
                overlap = st.slider("Overlap (sentences)", min_value=0, max_value=5, value=1, step=1, key="sent_overlap")

                if st.button("Generate Chunks", type="primary"):
                    chunks = chunk_text_sentence(file_content, chunk_size, overlap)
                    st.session_state.chunks = chunks
                    st.session_state.strategy = strategy
                    st.success(f"Generated {len(chunks)} chunks!")

            elif strategy == "Semantic Chunking":
                st.subheader("Semantic Settings")
                st.info("⚠️ Requires Ollama to be running locally with an embedding model")

                model_name = st.selectbox(
                    "Embedding Model",
                    ["nomic-embed-text", "mxbai-embed-large", "all-minilm"],
                    help="Select the Ollama embedding model to use"
                )

                breakpoint_method = st.selectbox(
                    "Breakpoint Method",
                    ["percentile", "standard_deviation", "interquartile"],
                    help="Method for determining semantic breakpoints"
                )

                if breakpoint_method == "percentile":
                    threshold = st.slider("Breakpoint Threshold (%)", min_value=50.0, max_value=99.0, value=95.0, step=1.0, key="semantic_threshold")
                elif breakpoint_method == "standard_deviation":
                    threshold = st.slider("Breakpoint Threshold (SD)", min_value=0.1, max_value=3.0, value=1.0, step=0.1, key="semantic_threshold")
                else:  # interquartile
                    threshold = st.slider("Breakpoint Threshold (IQR)", min_value=0.1, max_value=3.0, value=1.0, step=0.1, key="semantic_threshold")

                if st.button("Generate Chunks", type="primary"):
                    try:
                        chunks = chunk_text_semantic(
                            file_content,
                            model_name=model_name,
                            breakpoint_threshold_type=breakpoint_method,
                            breakpoint_threshold_amount=threshold
                        )
                        st.session_state.chunks = chunks
                        st.session_state.strategy = strategy
                        st.success(f"Generated {len(chunks)} semantic chunks!")
                    except Exception as e:
                        st.error(f"Error generating semantic chunks: {str(e)}")
                        st.info("Make sure Ollama is running and the selected model is available. Install Ollama from https://ollama.ai")

            elif strategy == "Multimodal Chunking":
                st.subheader("Multimodal Content Extraction & Chunking")
                st.info("🎭 Extracts tables, images, and text from documents and chunks each appropriately")

                # Multimodal processing settings
                st.write("**Content Extraction:**")
                extract_tables = st.checkbox("Extract Tables", value=True)
                extract_images = st.checkbox("Extract Images", value=False)  # Placeholder for now
                extract_text = st.checkbox("Extract Text Blocks", value=True)

                # Chunking settings for different content types
                st.write("**Chunking Settings:**")

                col1, col2 = st.columns(2)
                with col1:
                    table_chunk_size = st.slider("Table Rows per Chunk", min_value=5, max_value=50, value=10, step=5, key="multi_table_rows")

                with col2:
                    text_chunk_size = st.slider("Text Chunk Size (chars)", min_value=200, max_value=2000, value=500, step=100, key="multi_text_size")
                    text_overlap = st.slider("Text Overlap (chars)", min_value=0, max_value=500, value=50, step=25, key="multi_text_overlap")

                if st.button("Process Multimodal Content", type="primary"):
                    try:
                        # Process the document
                        multimodal_result = process_multimodal_document(
                            file_content,
                            table_chunk_size=table_chunk_size,
                            text_chunk_size=text_chunk_size,
                            text_overlap=text_overlap
                        )

                        # Store results
                        st.session_state.chunks = multimodal_result['chunks']
                        st.session_state.strategy = strategy
                        st.session_state.multimodal_summary = multimodal_result['summary']

                        # Show summary
                        summary = multimodal_result['summary']
                        st.success(f"Processed document successfully!")
                        st.info(f"Found: {summary['total_tables']} tables, {summary['total_images']} images, {summary['total_text_blocks']} text blocks")
                        st.info(f"Generated: {summary['total_chunks']} multimodal chunks")

                    except Exception as e:
                        st.error(f"Error processing multimodal content: {str(e)}")
                        st.info("Try adjusting the extraction settings or check if the document contains the expected content types.")

    # Main area for results
    st.header("Chunked Output")

    if 'chunks' in st.session_state and st.session_state.chunks:
        chunks = st.session_state.chunks
        strategy = st.session_state.strategy

        # Limit to first 10 chunks for simplicity
        display_chunks = chunks[:10]
        total_chunks = len(chunks)
        showing_message = f"Showing first {len(display_chunks)} of {total_chunks} chunks" if total_chunks > 10 else f"Total chunks: {total_chunks}"

        st.subheader(f"📄 {strategy} Results")
        if strategy == "Multimodal Chunking" and 'multimodal_summary' in st.session_state:
            summary = st.session_state.multimodal_summary
            st.info(f"{showing_message} | Tables: {summary['total_tables']}, Images: {summary['total_images']}, Text Blocks: {summary['total_text_blocks']}")
        elif strategy == "Table Chunking":
            total_tables = len(set(chunk['table_index'] for chunk in chunks))
            st.info(f"{showing_message} | Total tables: {total_tables}")
        else:
            st.info(f"{showing_message} | Total characters: {sum(len(chunk) for chunk in chunks)}")

        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

        for i, chunk in enumerate(display_chunks):
            color = colors[i % len(colors)]
            with st.container():
                if strategy == "Multimodal Chunking":
                    # Handle multimodal chunks
                    chunk_content = format_multimodal_chunk_for_display(chunk)
                    chunk_preview = chunk_content[:300] + ('...' if len(chunk_content) > 300 else '')

                    # Color code based on content type
                    if chunk['type'].startswith('table'):
                        type_color = '#2ca02c'  # green for tables
                        type_icon = '📊'
                    elif chunk['type'].startswith('image'):
                        type_color = '#ff7f0e'  # orange for images
                        type_icon = '🖼️'
                    else:
                        type_color = color  # default color for text
                        type_icon = '📝'

                    st.markdown(
                        f"""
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
                        """,
                        unsafe_allow_html=True
                    )

                    # Expandable full content
                    with st.expander(f"View full {chunk['type'].replace('_', ' ').title()} {i+1}"):
                        st.markdown(chunk_content)
                        if chunk['type'] == 'table_chunk':
                            st.dataframe(chunk['dataframe'], use_container_width=True)

                else:
                    # Handle text chunks (original logic)
                    st.markdown(
                        f"""
                        <div style="
                            border-left: 4px solid {color};
                            padding: 10px;
                            margin: 10px 0;
                            background-color: #f8f9fa;
                            border-radius: 5px;
                        ">
                            <strong style="color: {color};">Chunk {i+1}</strong>
                            <span style="color: #666; font-size: 0.9em;">({len(chunk)} chars)</span>
                            <br>
                            <span style="color: #333;">{chunk[:200]}{'...' if len(chunk) > 200 else ''}</span>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    # Expandable full text
                    with st.expander(f"View full Chunk {i+1}"):
                        st.text_area("Full Text", chunk, height=150, disabled=True, label_visibility="hidden", key=f"chunk_{i}")

    else:
        st.info("👆 Upload a document and select a chunking strategy to get started!")
        st.markdown("""
        ### How to use:
        1. **Upload** a document (PDF, DOC, DOCX, TXT, or MD)
        2. **Select** a chunking strategy from the sidebar
        3. **Adjust** the parameters as needed
        4. **Click** "Generate Chunks" to see the results
        """)

if __name__ == "__main__":
    main()
