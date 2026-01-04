"""
Script to create and save FAISS vector stores and BM25 indexes from PDF documents.
Run this script to initialize the vector stores and BM25 indexes for the application.
Task 18.1: Added BM25 index creation alongside FAISS vector stores
"""

import os
import sys
import logging
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.document_processor import DocumentProcessor
from app.hybrid_retriever import HybridRetriever

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Create and save vector stores."""
    try:
        # Load environment variables
        load_dotenv()
        
        # Get configuration
        api_key = os.getenv("GEMINI_API_KEY")
        vector_store_path = os.getenv("VECTOR_STORE_PATH", "./data/vector_stores")
        
        if not api_key:
            logger.error("GEMINI_API_KEY not found in environment variables")
            logger.error("Please set it in your .env file")
            sys.exit(1)
        
        logger.info("=" * 70)
        logger.info("AGRICULTURE CHATBOT - VECTOR STORE CREATION")
        logger.info("=" * 70)
        logger.info(f"Vector store path: {vector_store_path}")
        logger.info("")
        
        # Initialize embedding model
        logger.info("Initializing Google Generative AI embedding model...")
        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key
        )
        logger.info("✓ Embedding model initialized")
        logger.info("")
        
        # Initialize document processor
        logger.info("Initializing document processor...")
        processor = DocumentProcessor(
            embedding_model=embedding_model,
            chunk_size=512,
            chunk_overlap=100
        )
        logger.info("✓ Document processor initialized")
        logger.info("")
        
        # Create vector stores
        logger.info("Creating vector stores from PDF documents...")
        logger.info("This may take a few minutes...")
        logger.info("")
        
        disease_vs, scheme_vs = processor.create_vector_stores(
            vector_store_path=vector_store_path
        )
        
        # Create BM25 indexes (Task 18.1)
        logger.info("")
        logger.info("Creating BM25 indexes for hybrid search...")
        logger.info("")
        
        # Load documents for BM25 indexing
        logger.info("Loading disease documents for BM25 indexing...")
        disease_docs = processor.load_pdf(processor.disease_pdf_path)
        disease_chunks = processor.chunk_documents(disease_docs)
        
        logger.info("Loading scheme documents for BM25 indexing...")
        scheme_docs = processor.load_pdf(processor.scheme_pdf_path)
        scheme_chunks = processor.chunk_documents(scheme_docs)
        
        # Create hybrid retrievers with BM25 indexes
        logger.info("Building BM25 index for disease collection...")
        disease_hybrid = HybridRetriever(
            vector_store=disease_vs,
            documents=disease_chunks,
            collection_name="disease",
            k=10
        )
        disease_hybrid.save_bm25_index(vector_store_path)
        logger.info("✓ Disease BM25 index created and saved")
        
        logger.info("Building BM25 index for scheme collection...")
        scheme_hybrid = HybridRetriever(
            vector_store=scheme_vs,
            documents=scheme_chunks,
            collection_name="scheme",
            k=10
        )
        scheme_hybrid.save_bm25_index(vector_store_path)
        logger.info("✓ Scheme BM25 index created and saved")
        
        # Verification
        logger.info("")
        logger.info("=" * 70)
        logger.info("VERIFICATION")
        logger.info("=" * 70)
        
        # Test disease vector store
        logger.info("\n✓ Testing disease vector store...")
        test_query = "What are the symptoms of citrus canker?"
        disease_results = disease_vs.similarity_search(test_query, k=2)
        logger.info(f"  Query: '{test_query}'")
        logger.info(f"  Retrieved {len(disease_results)} relevant chunks")
        
        if disease_results:
            doc = disease_results[0]
            logger.info(f"  Sample result metadata:")
            logger.info(f"    - Source: {doc.metadata.get('source')}")
            logger.info(f"    - Page: {doc.metadata.get('page')}")
            logger.info(f"    - Chunk Index: {doc.metadata.get('chunk_index')}")
            logger.info(f"    - Collection: {doc.metadata.get('collection')}")
        
        # Test scheme vector store
        logger.info("\n✓ Testing scheme vector store...")
        test_query = "What government schemes are available for farmers?"
        scheme_results = scheme_vs.similarity_search(test_query, k=2)
        logger.info(f"  Query: '{test_query}'")
        logger.info(f"  Retrieved {len(scheme_results)} relevant chunks")
        
        if scheme_results:
            doc = scheme_results[0]
            logger.info(f"  Sample result metadata:")
            logger.info(f"    - Source: {doc.metadata.get('source')}")
            logger.info(f"    - Page: {doc.metadata.get('page')}")
            logger.info(f"    - Chunk Index: {doc.metadata.get('chunk_index')}")
            logger.info(f"    - Collection: {doc.metadata.get('collection')}")
        
        logger.info("")
        logger.info("=" * 70)
        logger.info("✓ SUCCESS! Vector stores and BM25 indexes created successfully")
        logger.info("=" * 70)
        logger.info(f"\nVector stores and BM25 indexes saved to: {vector_store_path}")
        logger.info("  - disease_vector_store/ (FAISS)")
        logger.info("  - scheme_vector_store/ (FAISS)")
        logger.info("  - disease_bm25.pkl (BM25 index)")
        logger.info("  - disease_docs.pkl (BM25 documents)")
        logger.info("  - scheme_bm25.pkl (BM25 index)")
        logger.info("  - scheme_docs.pkl (BM25 documents)")
        logger.info("\nYou can now use hybrid search (BM25 + semantic) in the application.")
        
    except Exception as e:
        logger.error("")
        logger.error("=" * 70)
        logger.error("✗ ERROR: Vector store creation failed")
        logger.error("=" * 70)
        logger.error(f"Error: {str(e)}")
        logger.error("")
        sys.exit(1)


if __name__ == "__main__":
    main()
