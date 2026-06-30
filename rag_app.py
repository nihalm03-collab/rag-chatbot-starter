"""
Minimal RAG chatbot with LangChain + Gemini + Hugging Face embeddings + FAISS.

What this script does:
1. Loads a PDF file.
2. Splits it into chunks.
3. Creates embeddings with a free Hugging Face model.
4. Stores vectors in an in-memory FAISS index.
5. Answers questions using Google Gemini based on retrieved PDF chunks.

Install dependencies:
    pip install langchain langchain-community langchain-text-splitters \
        langchain-huggingface langchain-google-genai faiss-cpu pypdf

Set your Gemini API key (PowerShell):
    $env:GOOGLE_API_KEY="your_api_key_here"

Run:
    python rag_app.py --pdf path/to/your_file.pdf
"""

import argparse
import os
import sys

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate


def build_vector_store(pdf_path: str) -> FAISS:
    """Load PDF, split into chunks, embed chunks, and return an in-memory FAISS store."""

    # Step 1: Load PDF pages as LangChain Document objects.
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    if not documents:
        raise ValueError("No content found in the PDF. Please check the file.")

    # Step 2: Split long text into manageable chunks for embedding and retrieval.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were created from the PDF.")

    # Step 3: Use a free Hugging Face embedding model (not OpenAI).
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Step 4: Build an in-memory FAISS vector store from the chunks.
    vector_store = FAISS.from_documents(chunks, embedding_model)
    return vector_store


def build_prompt() -> ChatPromptTemplate:
    """Create a prompt that keeps answers grounded in retrieved context."""

    # This prompt asks Gemini to answer only from retrieved chunks.
    return ChatPromptTemplate.from_template(
        """
You are a helpful assistant for question answering over a PDF.
Use ONLY the context below to answer the question.
If the answer is not in the context, say: "I could not find that in the PDF."
Keep the answer concise and factual.

Context:
{context}

Question:
{question}

Answer:
""".strip()
    )


def answer_question(question: str, retriever, llm, prompt: ChatPromptTemplate) -> str:
    """Retrieve relevant chunks and ask Gemini to answer using those chunks."""

    # Step 5a: Retrieve the most relevant PDF chunks for the user's question.
    retrieved_docs = retriever.invoke(question)

    if not retrieved_docs:
        return "I could not find that in the PDF."

    # Join chunk text into one context block for the LLM.
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

    # Step 5b: Format the final prompt with context + question.
    messages = prompt.format_messages(context=context_text, question=question)

    # Step 5c: Call Gemini and return the final response text.
    response = llm.invoke(messages)
    return response.content if hasattr(response, "content") else str(response)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal LangChain RAG chatbot for PDFs")
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to the PDF file to index",
    )
    args = parser.parse_args()

    # Validate API key for Google Gemini.
    if not os.getenv("GOOGLE_API_KEY"):
        print("Error: GOOGLE_API_KEY is not set.")
        print('Set it first, e.g. in PowerShell: $env:GOOGLE_API_KEY="your_api_key_here"')
        sys.exit(1)

    if not os.path.exists(args.pdf):
        print(f"Error: PDF file not found: {args.pdf}")
        sys.exit(1)

    # Build vector store and retriever once at startup.
    print("Loading PDF and building FAISS index...")
    vector_store = build_vector_store(args.pdf)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # Initialize Gemini chat model.
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        temperature=0.2,
    )

    prompt = build_prompt()

    print("RAG chatbot is ready. Ask questions about your PDF.")
    print("Type 'exit' or 'quit' to stop.\n")

    # Simple interactive chat loop.
    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not question:
            continue

        try:
            answer = answer_question(question, retriever, llm, prompt)
            print(f"Bot: {answer}\n")
        except Exception as exc:
            print(f"Bot: An error occurred while answering: {exc}\n")


if __name__ == "__main__":
    main()
