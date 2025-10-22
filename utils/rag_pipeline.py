import os
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_anthropic import ChatAnthropic


def build_rag_chain(vectordb):
    """
    Build the Retrieval-Augmented Generation (RAG) chain using Claude (Anthropic API).
    """

    # ✅ Load Claude API Key
    api_key = os.getenv("ANTHROPIC_API_KEY") or "your_claude_api_key_here"

    if not api_key or api_key.startswith("your_"):
        raise ValueError(
            "❌ Claude API key not found. Set ANTHROPIC_API_KEY as environment variable or paste it in the code."
        )

    # ✅ Choose Claude model (Haiku = fastest, Sonnet = balanced)
    llm = ChatAnthropic(
        model="claude-3-haiku-20240307",  # ⚡ Fastest model for quick responses
        anthropic_api_key=api_key,
        temperature=0.2,
        max_tokens=512,
    )

    # ✅ Retriever setup (Top K chunks)
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})

    # ✅ Define prompt template
    prompt_template = """
    You are a helpful AI assistant that answers questions strictly using the provided context.

    Context:
    {context}

    Question: {question}

    Provide a concise, accurate answer based only on the context.
    Include brief citations from the text if available.
    """

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    # ✅ Build the RAG pipeline
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True  # allows citations later
    )

    return qa_chain
