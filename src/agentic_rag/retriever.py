import pandas as pd
from dotenv import load_dotenv
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.retrievers.bm25 import BM25Retriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langchain.tools import tool

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / 'data'
ENV_PATH = ROOT_DIR / '.env'
load_dotenv(ENV_PATH, override=True)
BASIC_DATA_PATH = DATA_DIR / "train-00000-of-00001.parquet"
DETAILED_DATA_DIR = DATA_DIR / "guest_list_rag"

# Load Basic Guest Data
def _load_basic_retriever() -> BM25Retriever:
    df = pd.read_parquet(BASIC_DATA_PATH)
    basic_documents = []
    for idx, record in df.iterrows():
        document = Document(
            page_content=
            f"Name: {record['name']}\nRelation: {record['relation']}\nDescription: {record['description']}\nEmail: {record['email']}",
            metadata={"name": record['name']}
        )
        basic_documents.append(document)

    bm25_retriever = BM25Retriever.from_documents(basic_documents)
    bm25_retriever.k = 1
    return bm25_retriever

# Load Detailed Guest Data
def _load_detailed_retriever() -> VectorStoreRetriever:
    pathlist = DETAILED_DATA_DIR.glob('*.pdf')
    detailed_documents = []
    for path in pathlist:
        detailed_documents += PyPDFLoader(path).load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=30)
    documents_split = text_splitter.split_documents(detailed_documents)

    # Turn into embeddings and create Vector Store
    embed_model = HuggingFaceEmbeddings()
    vector_store = InMemoryVectorStore(embedding=embed_model)
    vector_store.add_documents(documents_split)

    # Retriever
    detailed_retriever = vector_store.as_retriever()

    return detailed_retriever

# Basic guest info retriever
@tool
def basic_guest_info_retriever(query: str) -> str:
    """Retrieves basic information about gala guests based on their name or relation."""
    bm25_retriever = _load_basic_retriever()
    results = bm25_retriever.invoke(query)
    if results:
        text = "\n\n".join([doc.page_content for doc in results])
        return text
    else:
        return "No matching guest information found"

# Additional guest info retriever
@tool
def detailed_guest_info_retriever(query: str) -> str:
    """
    Returns detailed information about gala guests. Useful for finding additional information about a guest.
    """
    detailed_retriever = _load_detailed_retriever()
    retrieved_docs = detailed_retriever.invoke(query)
    if retrieved_docs:
        return '\n\n'.join([
            doc.page_content
            for doc in retrieved_docs
        ])
    else:
        return "No relevant documents found."

