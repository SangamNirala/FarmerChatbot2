"""
Create Multilingual Vector Stores
Regenerates vector stores using multilingual embeddings for better cross-lingual semantic search.

This script:
1. Loads configuration
2. Creates multilingual embedding model (multilingual-e5-large)
3. Processes PDFs and generates embeddings
4. Saves vector stores to disk

Usage:
    python create_multilingual_vector_stores.py
"""

import os
import sys
import logging
from pathlib import Path

# Add app directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.config import get_config, ConfigurationError
from app.embedding_factory import EmbeddingModelFactory
from app.document_processor import DocumentProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """
    Main function to create multilingual vector stores.
    """
    try:
        logger.info("=" * 80)
        logger.info("CREATING MULTILINGUAL VECTOR STORES")
        logger.info("=" * 80)
        
        # Step 1: Load configuration
        logger.info("\nStep 1: Loading configuration...")
        try:
            config = get_config()
        except ConfigurationError as e:
            logger.error(f"Configuration error: {str(e)}")
            logger.error("Please ensure GEMINI_API_KEY is set in .env file")
            return 1
        
        # Get embedding model configuration
        model_type = config.get("EMBEDDING_MODEL_TYPE", "multilingual")
        model_name = config.get("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-large")
        vector_store_path = config.get("VECTOR_STORE_PATH", "./data/vector_stores")
        
        logger.info(f"✓ Configuration loaded")
        logger.info(f"  Embedding model type: {model_type}")
        logger.info(f"  Embedding model name: {model_name}")
        logger.info(f"  Vector store path: {vector_store_path}")
        
        # Step 2: Create multilingual embedding model
        logger.info("\nStep 2: Creating multilingual embedding model...")
        logger.info("Note: First run will download the model (~2GB)")
        logger.info("This may take a few minutes...")
        
        try:
            embedding_model = EmbeddingModelFactory.create_embedding_model(
                model_type=model_type,
                model_name=model_name,
                api_key=config.get("GEMINI_API_KEY")
            )
            logger.info("✓ Embedding model created successfully")
            
            # Get model info
            model_info = EmbeddingModelFactory.get_model_info(model_type)
            logger.info(f"  Model: {model_info['name']}")
            logger.info(f"  Dimension: {model_info['dimension']}")
            logger.info(f"  Languages: {', '.join(model_info['languages'])}")
            
        except Exception as e:
            logger.error(f"Failed to create embedding model: {str(e)}")
            return 1
        
        # Step 3: Create document processor
        logger.info("\nStep 3: Creating document processor...")
        processor = DocumentProcessor(
            embedding_model=embedding_model,
            chunk_size=512,
            chunk_overlap=100
        )
        logger.info("✓ Document processor created")
        
        # Step 4: Check if PDF files exist
        logger.info("\nStep 4: Checking PDF files...")
        disease_pdf = "CitrusPlantPestsAndDiseases.pdf"
        scheme_pdf = "GovernmentSchemes.pdf"
        
        if not os.path.exists(disease_pdf):
            logger.error(f"PDF file not found: {disease_pdf}")
            logger.error("Please ensure the PDF is in the current directory")
            return 1
        
        if not os.path.exists(scheme_pdf):
            logger.error(f"PDF file not found: {scheme_pdf}")
            logger.error("Please ensure the PDF is in the current directory")
            return 1
        
        logger.info(f"✓ Found {disease_pdf}")
        logger.info(f"✓ Found {scheme_pdf}")
        
        # Step 5: Process PDFs and create vector stores
        logger.info("\nStep 5: Processing PDFs and creating vector stores...")
        logger.info("This will take several minutes...")
        
        try:
            disease_vector_store, scheme_vector_store = processor.create_vector_stores(
                vector_store_path=vector_store_path
            )
            logger.info("✓ Vector stores created successfully")
            
        except Exception as e:
            logger.error(f"Failed to create vector stores: {str(e)}")
            return 1
        
        # Step 6: Verify vector stores
        logger.info("\nStep 6: Verifying vector stores...")
        
        disease_path = os.path.join(vector_store_path, "disease_vector_store")
        scheme_path = os.path.join(vector_store_path, "scheme_vector_store")
        
        if os.path.exists(disease_path):
            logger.info(f"✓ Disease vector store saved: {disease_path}")
        else:
            logger.error(f"✗ Disease vector store not found: {disease_path}")
            return 1
        
        if os.path.exists(scheme_path):
            logger.info(f"✓ Scheme vector store saved: {scheme_path}")
        else:
            logger.error(f"✗ Scheme vector store not found: {scheme_path}")
            return 1
        
        # Success!
        logger.info("\n" + "=" * 80)
        logger.info("SUCCESS! Multilingual vector stores created successfully")
        logger.info("=" * 80)
        logger.info("\nNext steps:")
        logger.info("1. Update your .env file:")
        logger.info("   EMBEDDING_MODEL_TYPE=multilingual")
        logger.info("   EMBEDDING_MODEL_NAME=intfloat/multilingual-e5-large")
        logger.info("2. Restart your FastAPI application")
        logger.info("3. Test with non-English queries (Hindi, Tamil, Telugu, etc.)")
        logger.info("\nThe multilingual embeddings will provide better semantic search")
        logger.info("for queries in regional Indian languages!")
        logger.info("=" * 80)
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("\n\nProcess interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"\nUnexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
