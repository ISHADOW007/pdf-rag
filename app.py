"""Streamlit UI:  uv run streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from rag import pipeline
from rag.ingest import ingest

st.title("Ask your PDF")
upload = st.file_uploader("Upload a PDF", type="pdf")

if upload is None:
    st.stop()

if st.session_state.get("file_id") != upload.file_id:
    with st.spinner("Indexing..."), tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "upload.pdf"
        path.write_bytes(upload.getvalue())
        try:
            st.session_state.graph = pipeline.load(ingest(path))
        except Exception as error:
            st.error(f"Could not index this PDF: {error}")
            st.stop()
    st.session_state.file_id = upload.file_id

question = st.text_input("Question")
if question:
    with st.spinner("Thinking..."):
        try:
            result = st.session_state.graph.invoke({"question": question})
        except Exception as error:
            st.error(f"Request failed: {error}")
            st.stop()
    st.markdown(result["answer"])
    if result["chunks"]:
        with st.expander("Sources (PDF page numbers)"):
            for chunk in result["chunks"]:
                st.markdown(f"**Page {chunk['page']}**")
                st.text(chunk["text"])
    with st.expander("Steps the graph took"):
        for step in result["steps"]:
            st.text(step)
