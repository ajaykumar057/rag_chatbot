import streamlit as st
import os
from utils.loader import load_and_split_pdf
from utils.vector_store import create_vector_store
from utils.rag_pipeline import build_rag_chain

st.set_page_config(page_title="📚 RAG Chatbot", page_icon="🤖")

st.title("📚 RAG-based Intelligent Chatbot")
st.markdown("Ask questions from your uploaded PDF 📄")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    # ✅ Ensure data directory exists
    os.makedirs("data", exist_ok=True)

    # Save uploaded file
    with open("data/temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.info("Processing document...")
    try:
        chunks = load_and_split_pdf("data/temp.pdf")
        vectordb = create_vector_store(chunks)
        rag_chain = build_rag_chain(vectordb)
        st.success("✅ Document processed successfully! You can now ask questions.")
    except Exception as e:
        st.error(f"Error processing document: {e}")
        st.stop()

    question = st.text_input("💬 Ask your question below:")
    if st.button("Get Answer") and question:
        with st.spinner("Generating answer..."):
            try:
                result = rag_chain({"query": question})
                st.markdown("### 🧠 Answer:")
                st.write(result["result"])

                # Optional - show retrieved sources if available
                if "source_documents" in result:
                    st.markdown("### 📚 Sources:")
                    for doc in result["source_documents"]:
                        st.write(doc.page_content[:300] + "...")
            except Exception as e:
                st.error(f"Error generating answer: {e}")
