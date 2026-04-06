from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_ollama import ChatOllama

from sentence_transformers import CrossEncoder
import faiss

from app.config import PDF_FOLDER, MODEL_NAME, OLLAMA_BASE_URL

# Global objects (load once)
retriever = None
llm = None
reranker = None


def initialize_rag():
    global retriever, llm, reranker

    print("🔄 Loading documents...")

    loader = DirectoryLoader(
        PDF_FOLDER,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    split_docs = splitter.split_documents(docs)

    print(f"✅ Documents loaded & split: {len(split_docs)}")

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2"
    )

    # FAISS
    dimension = len(embeddings.embed_query("test"))
    index = faiss.IndexFlatL2(dimension)

    vector_store = FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={}
    )

    vector_store.add_documents(split_docs)

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 6, "lambda_mult": 0.7}
    )

    # LLM
    llm = ChatOllama(
        model=MODEL_NAME,
        base_url=OLLAMA_BASE_URL
    )

    # Reranker
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    print("🚀 RAG system ready!")


def rerank(query, docs, top_k=3):
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(scores, docs),
        key=lambda x: x[0],
        reverse=True
    )

    return [doc for _, doc in ranked[:top_k]]


def ask_question(query: str):
    docs = retriever.invoke(query)

    # rerank
    docs = rerank(query, docs)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are an expert Indian law assistant.

Use ONLY the context below.
If not found, say "I don't know".

Context:
{context}

Question:
{query}

Answer clearly:
"""

    response = llm.invoke(prompt)
    return {
        "answer": response.content if hasattr(response, "content") else str(response),
        "sources": [doc.metadata.get("source", "Unknown") for doc in docs]
    }