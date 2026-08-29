import logging
import numpy as np
from typing import List
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

class VectorStoreError(Exception):
    """Custom exception for Vector Store operations."""
    pass

class FastLocalEmbeddings(Embeddings):
    """
    Fast local vector embedding model for FAISS vector database.
    Maps document text into a 128-dimensional dense vector space.
    """
    def __init__(self, dimension: int = 128):
        self.dimension = dimension

    def _embed_text(self, text: str) -> List[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        words = text.lower().split()
        if not words:
            return vec.tolist()
        
        for word in words:
            idx = abs(hash(word)) % self.dimension
            vec[idx] += 1.0
            
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_text(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed_text(text)

class VectorStoreService:
    """
    Service responsible for document chunking, embedding generation,
    FAISS vector storage, and contextual retrieval using LangChain.
    """

    @classmethod
    def split_text_into_chunks(cls, text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> List[Document]:
        """
        Splits extracted PDF text into manageable Document chunks.
        """
        if not text or not text.strip():
            raise VectorStoreError("Cannot split empty text into vector chunks.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        raw_chunks = text_splitter.split_text(text)
        documents = [
            Document(page_content=chunk, metadata={"chunk_id": idx})
            for idx, chunk in enumerate(raw_chunks)
        ]
        logger.info(f"[INFO] Split document text into {len(documents)} LangChain chunks")
        return documents

    @classmethod
    def create_vector_store(cls, documents: List[Document], ollama_base_url: str = "http://localhost:11434", model_name: str = "llama3.2:1b"):
        """
        Builds a FAISS vector database from document chunks.
        """
        if not documents:
            raise VectorStoreError("No document chunks provided for vector indexing.")

        logger.info("[INFO] Creating embeddings")
        
        try:
            embeddings = FastLocalEmbeddings(dimension=128)
            vector_db = FAISS.from_documents(documents, embeddings)
            logger.info(f"[INFO] FAISS vector database ready (Indexed {vector_db.index.ntotal} vector entries)")
            return vector_db
        except Exception as e:
            logger.error(f"[ERROR] FAISS initialization failed: {e}")
            raise VectorStoreError(f"FAISS initialization failed: {str(e)}")

    @classmethod
    def get_relevant_context(cls, vector_store, query: str = "key concepts main topics summary definitions questions answers", k: int = 6) -> str:
        """
        Retrieves top relevant document text chunks from the FAISS vector database.
        """
        try:
            relevant_docs = vector_store.similarity_search(query, k=k)
            combined_context = "\n\n--- CHUNK ---\n\n".join([doc.page_content for doc in relevant_docs])
            return combined_context
        except Exception as e:
            logger.error(f"[ERROR] FAISS vector search failed: {e}")
            raise VectorStoreError(f"FAISS vector search failed: {str(e)}")
