"""
Document Processing Pipeline
Handles PDF loading, text chunking, embedding generation, and vector store creation.
Supports both Google and HuggingFace multilingual embeddings.
"""

import os
import logging
from typing import List, Tuple, Optional, Union
from pathlib import Path

import tiktoken
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """
    Count the number of tokens in a text string using tiktoken.
    
    Args:
        text: The text to count tokens for
        encoding_name: The tiktoken encoding to use (default: cl100k_base for GPT-4)
        
    Returns:
        Number of tokens in the text
    """
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(text))


class DocumentProcessor:
    """
    Processes PDF documents into searchable vector stores.
    
    Handles:
    - PDF loading and text extraction
    - Text chunking with overlap
    - Embedding generation
    - FAISS vector store creation and persistence
    """
    
    def __init__(
        self,
        embedding_model: Union[GoogleGenerativeAIEmbeddings, HuggingFaceEmbeddings],
        chunk_size: int = 512,
        chunk_overlap: int = 100
    ):
        """
        Initialize the document processor.
        
        Args:
            embedding_model: Embedding model (Google or HuggingFace)
            chunk_size: Size of text chunks in tokens (default: 512)
            chunk_overlap: Overlap between chunks in tokens (default: 100)
        """
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Determine embedding model type
        if isinstance(embedding_model, GoogleGenerativeAIEmbeddings):
            self.embedding_type = "google"
            logger.info("Using Google Generative AI embeddings (text-embedding-004)")
        elif isinstance(embedding_model, HuggingFaceEmbeddings):
            self.embedding_type = "multilingual"
            logger.info("Using HuggingFace multilingual embeddings")
        else:
            self.embedding_type = "unknown"
            logger.warning(f"Unknown embedding model type: {type(embedding_model)}")
        
        # Initialize text splitter with recursive strategy and token counting
        # Separators are ordered to respect document structure:
        # 1. "\n\n" - paragraph boundaries (highest priority)
        # 2. "\n" - line breaks
        # 3. ". " - sentence boundaries
        # 4. " " - word boundaries
        # 5. "" - character boundaries (last resort)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=count_tokens,
            is_separator_regex=False,
        )
        
        # PDF paths in repository
        self.disease_pdf_path = "CitrusPlantPestsAndDiseases.pdf"
        self.scheme_pdf_path = "GovernmentSchemes.pdf"
        
        logger.info(
            f"DocumentProcessor initialized with chunk_size={chunk_size} tokens, "
            f"chunk_overlap={chunk_overlap} tokens, using tiktoken for token counting, "
            f"embedding_type={self.embedding_type}"
        )

    def load_pdf(self, pdf_path: str) -> List[Document]:
        """
        Load and extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of Document objects with page content and metadata
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If PDF loading fails
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        try:
            logger.info(f"Loading PDF: {pdf_path}")
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            
            logger.info(
                f"Successfully loaded {len(documents)} pages from {pdf_path}"
            )
            return documents
            
        except Exception as e:
            logger.error(f"Failed to load PDF {pdf_path}: {str(e)}")
            raise Exception(f"PDF loading failed: {str(e)}")

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks with overlap.
        
        Uses RecursiveCharacterTextSplitter with token counting to create
        chunks that respect paragraph and sentence boundaries.
        
        Enhances metadata with:
        - chunk_index: Sequential index of the chunk
        - token_count: Number of tokens in the chunk
        - page: Exact page number from PDF (0-indexed)
        - page_label: Human-readable page number from PDF
        - document_title: Filename of the source document
        
        Args:
            documents: List of Document objects to chunk
            
        Returns:
            List of chunked Document objects with enhanced metadata
        """
        try:
            logger.info(f"Chunking {len(documents)} documents...")
            chunks = self.text_splitter.split_documents(documents)
            
            # Add chunk index and enhanced metadata
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = idx
                # Calculate token count for the chunk
                chunk.metadata["token_count"] = count_tokens(chunk.page_content)
                
                # Extract document title from source path
                if "source" in chunk.metadata:
                    source_path = chunk.metadata["source"]
                    document_title = os.path.basename(source_path)
                    # Remove file extension for cleaner title
                    document_title_clean = os.path.splitext(document_title)[0]
                    chunk.metadata["document_title"] = document_title_clean
                
                # Ensure page number is preserved (from PyPDFLoader)
                # page: 0-indexed page number
                # page_label: human-readable page number (e.g., "1", "2", etc.)
                if "page" not in chunk.metadata:
                    logger.warning(f"Chunk {idx} missing 'page' metadata")
                if "page_label" not in chunk.metadata:
                    # Fallback: create page_label from page if not present
                    if "page" in chunk.metadata:
                        chunk.metadata["page_label"] = str(chunk.metadata["page"] + 1)
            
            logger.info(
                f"Created {len(chunks)} chunks from {len(documents)} documents with enhanced metadata"
            )
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to chunk documents: {str(e)}")
            raise Exception(f"Document chunking failed: {str(e)}")

    def generate_embeddings(self, chunks: List[Document]) -> List[Document]:
        """
        Generate embeddings for document chunks.
        
        Supports both Google Generative AI and HuggingFace multilingual embeddings.
        Includes error handling for embedding generation failures.
        
        Args:
            chunks: List of Document objects to generate embeddings for
            
        Returns:
            List of Document objects (same as input, embeddings handled by vector store)
            
        Raises:
            Exception: If embedding generation fails for any chunk
        """
        if not chunks:
            logger.warning("No chunks provided for embedding generation")
            return chunks
        
        try:
            logger.info(f"Generating embeddings for {len(chunks)} chunks using {self.embedding_type} model...")
            
            # Extract text content from chunks for embedding
            texts = [chunk.page_content for chunk in chunks]
            
            # Generate embeddings using the embedding model
            # The embedding model will be used by FAISS vector store
            # We validate here that embeddings can be generated
            try:
                # Test embedding generation with first chunk to validate model
                test_embedding = self.embedding_model.embed_query(texts[0])
                
                if not test_embedding or len(test_embedding) == 0:
                    raise ValueError("Embedding model returned empty embedding")
                
                logger.info(
                    f"Successfully validated embedding generation "
                    f"(dimension: {len(test_embedding)}, type: {self.embedding_type})"
                )
                
            except Exception as embed_error:
                logger.error(f"Embedding generation failed: {str(embed_error)}")
                
                if self.embedding_type == "google":
                    raise Exception(
                        f"Failed to generate embeddings. Please check your GEMINI_API_KEY "
                        f"and ensure the text-embedding-004 model is accessible. "
                        f"Error: {str(embed_error)}"
                    )
                else:
                    raise Exception(
                        f"Failed to generate embeddings with {self.embedding_type} model. "
                        f"Error: {str(embed_error)}"
                    )
            
            logger.info(
                f"Embedding generation validated for {len(chunks)} chunks"
            )
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {str(e)}")
            raise

    def process_pdf(
        self,
        pdf_path: str,
        collection_name: str
    ) -> FAISS:
        """
        Load PDF, chunk text, generate embeddings, and create vector store.
        
        This method orchestrates the complete document processing pipeline:
        1. Load PDF and extract text with metadata (page numbers, document info)
        2. Chunk text with overlap
        3. Add enhanced metadata:
           - source: Full path to source PDF
           - page: Exact page number (0-indexed)
           - page_label: Human-readable page number
           - chunk_index: Sequential chunk index
           - document_title: Clean document filename
           - collection: Collection name (disease/scheme)
        4. Generate embeddings
        5. Create FAISS vector store
        
        Args:
            pdf_path: Path to the PDF file to process
            collection_name: Name for the collection (e.g., "disease" or "scheme")
            
        Returns:
            FAISS vector store containing document embeddings with enhanced metadata
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If any processing step fails
        """
        try:
            logger.info(
                f"Processing PDF '{pdf_path}' for collection '{collection_name}'"
            )
            
            # Step 1: Load PDF (includes page numbers and document metadata)
            documents = self.load_pdf(pdf_path)
            
            # Step 2: Chunk documents (adds chunk_index, token_count, document_title)
            chunks = self.chunk_documents(documents)
            
            # Step 3: Add collection metadata to all chunks
            for chunk in chunks:
                chunk.metadata["collection"] = collection_name
                # Ensure source is set (should be from PDF loader)
                if "source" not in chunk.metadata:
                    chunk.metadata["source"] = os.path.basename(pdf_path)
                
                # Log metadata for first chunk as verification
                if chunk.metadata.get("chunk_index") == 0:
                    logger.info(f"Sample metadata for first chunk: {chunk.metadata}")
            
            # Step 4: Validate embedding generation
            chunks = self.generate_embeddings(chunks)
            
            # Step 5: Create FAISS vector store
            logger.info(f"Creating FAISS vector store for {len(chunks)} chunks...")
            vector_store = FAISS.from_documents(
                documents=chunks,
                embedding=self.embedding_model
            )
            
            logger.info(
                f"Successfully created vector store for collection '{collection_name}' "
                f"with {len(chunks)} chunks and enhanced metadata"
            )
            
            return vector_store
            
        except Exception as e:
            logger.error(
                f"Failed to process PDF '{pdf_path}' for collection "
                f"'{collection_name}': {str(e)}"
            )
            raise

    def create_vector_stores(
        self,
        vector_store_path: Optional[str] = None
    ) -> Tuple[FAISS, FAISS]:
        """
        Create both disease and scheme vector stores from repository PDFs.
        
        Processes CitrusPlantPestsAndDiseases.pdf and GovernmentSchemes.pdf
        to create two separate FAISS vector stores with full metadata.
        Optionally saves the vector stores to disk for persistence.
        
        Args:
            vector_store_path: Optional directory path to save vector stores.
                             If provided, stores will be saved to:
                             - {vector_store_path}/disease_vector_store
                             - {vector_store_path}/scheme_vector_store
        
        Returns:
            Tuple of (disease_vector_store, scheme_vector_store)
            
        Raises:
            FileNotFoundError: If PDF files don't exist
            Exception: If processing or saving fails
        """
        try:
            logger.info("Creating vector stores from repository PDFs...")
            
            # Process disease PDF
            logger.info("=" * 60)
            logger.info("Processing Citrus Pests & Diseases PDF...")
            logger.info("=" * 60)
            disease_vector_store = self.process_pdf(
                pdf_path=self.disease_pdf_path,
                collection_name="disease"
            )
            
            # Process scheme PDF
            logger.info("=" * 60)
            logger.info("Processing Government Schemes PDF...")
            logger.info("=" * 60)
            scheme_vector_store = self.process_pdf(
                pdf_path=self.scheme_pdf_path,
                collection_name="scheme"
            )
            
            # Save vector stores to disk if path provided
            if vector_store_path:
                self.save_vector_stores(
                    disease_vector_store=disease_vector_store,
                    scheme_vector_store=scheme_vector_store,
                    vector_store_path=vector_store_path
                )
            
            logger.info("=" * 60)
            logger.info("Successfully created both vector stores!")
            logger.info("=" * 60)
            
            return disease_vector_store, scheme_vector_store
            
        except Exception as e:
            logger.error(f"Failed to create vector stores: {str(e)}")
            raise

    def save_vector_stores(
        self,
        disease_vector_store: FAISS,
        scheme_vector_store: FAISS,
        vector_store_path: str
    ) -> None:
        """
        Save FAISS vector stores to disk for persistence.
        
        Creates the directory structure if it doesn't exist and saves
        both vector stores with their indexes and metadata.
        
        Args:
            disease_vector_store: FAISS vector store for disease documents
            scheme_vector_store: FAISS vector store for scheme documents
            vector_store_path: Base directory path for saving vector stores
            
        Raises:
            Exception: If directory creation or saving fails
        """
        try:
            # Create directory if it doesn't exist
            Path(vector_store_path).mkdir(parents=True, exist_ok=True)
            logger.info(f"Vector store directory: {vector_store_path}")
            
            # Define paths for each vector store
            disease_path = os.path.join(vector_store_path, "disease_vector_store")
            scheme_path = os.path.join(vector_store_path, "scheme_vector_store")
            
            # Save disease vector store
            logger.info(f"Saving disease vector store to: {disease_path}")
            disease_vector_store.save_local(disease_path)
            logger.info("Disease vector store saved successfully")
            
            # Save scheme vector store
            logger.info(f"Saving scheme vector store to: {scheme_path}")
            scheme_vector_store.save_local(scheme_path)
            logger.info("Scheme vector store saved successfully")
            
            logger.info(
                f"Both vector stores saved to {vector_store_path}"
            )
            
        except Exception as e:
            logger.error(f"Failed to save vector stores: {str(e)}")
            raise Exception(f"Vector store persistence failed: {str(e)}")

    @staticmethod
    def load_vector_stores(
        vector_store_path: str,
        embedding_model: Union[GoogleGenerativeAIEmbeddings, HuggingFaceEmbeddings]
    ) -> Tuple[FAISS, FAISS]:
        """
        Load FAISS vector stores from disk.
        
        Args:
            vector_store_path: Base directory path where vector stores are saved
            embedding_model: Embedding model to use for queries (must match the
                           model used during indexing)
            
        Returns:
            Tuple of (disease_vector_store, scheme_vector_store)
            
        Raises:
            FileNotFoundError: If vector store files don't exist
            Exception: If loading fails
        """
        try:
            logger.info(f"Loading vector stores from: {vector_store_path}")
            
            # Define paths for each vector store
            disease_path = os.path.join(vector_store_path, "disease_vector_store")
            scheme_path = os.path.join(vector_store_path, "scheme_vector_store")
            
            # Check if paths exist
            if not os.path.exists(disease_path):
                raise FileNotFoundError(
                    f"Disease vector store not found at: {disease_path}"
                )
            if not os.path.exists(scheme_path):
                raise FileNotFoundError(
                    f"Scheme vector store not found at: {scheme_path}"
                )
            
            # Load disease vector store
            logger.info(f"Loading disease vector store from: {disease_path}")
            disease_vector_store = FAISS.load_local(
                disease_path,
                embeddings=embedding_model,
                allow_dangerous_deserialization=True
            )
            logger.info("Disease vector store loaded successfully")
            
            # Load scheme vector store
            logger.info(f"Loading scheme vector store from: {scheme_path}")
            scheme_vector_store = FAISS.load_local(
                scheme_path,
                embeddings=embedding_model,
                allow_dangerous_deserialization=True
            )
            logger.info("Scheme vector store loaded successfully")
            
            logger.info("Both vector stores loaded successfully")
            
            return disease_vector_store, scheme_vector_store
            
        except Exception as e:
            logger.error(f"Failed to load vector stores: {str(e)}")
            raise
