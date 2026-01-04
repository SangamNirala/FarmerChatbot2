"""
Unit tests for FAISS vector store creation.
Tests Requirements 1.4 and 1.5.
"""

import os
import pytest
import tempfile
import shutil
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from app.document_processor import DocumentProcessor

# Load environment variables
load_dotenv()


@pytest.fixture
def embedding_model():
    """Create embedding model for testing."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        pytest.skip("GEMINI_API_KEY not set")
    
    return GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004",
        google_api_key=api_key
    )


@pytest.fixture
def document_processor(embedding_model):
    """Create document processor for testing."""
    return DocumentProcessor(
        embedding_model=embedding_model,
        chunk_size=512,
        chunk_overlap=100
    )


@pytest.fixture
def temp_vector_store_path():
    """Create temporary directory for vector stores."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    # Cleanup after test
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_process_pdf_creates_vector_store(document_processor):
    """
    Test that process_pdf creates a FAISS vector store with proper metadata.
    Requirements: 1.4, 1.5
    """
    # Process the disease PDF
    vector_store = document_processor.process_pdf(
        pdf_path="CitrusPlantPestsAndDiseases.pdf",
        collection_name="disease"
    )
    
    # Verify vector store was created
    assert vector_store is not None
    assert isinstance(vector_store, FAISS)
    
    # Test similarity search to verify it works
    results = vector_store.similarity_search("citrus", k=1)
    assert len(results) > 0
    
    # Verify metadata is present
    doc = results[0]
    assert "source" in doc.metadata
    assert "page" in doc.metadata
    assert "chunk_index" in doc.metadata
    assert "collection" in doc.metadata
    assert doc.metadata["collection"] == "disease"


def test_create_vector_stores_creates_both_collections(document_processor, temp_vector_store_path):
    """
    Test that create_vector_stores creates both disease and scheme collections.
    Requirements: 1.4
    """
    # Create both vector stores
    disease_vs, scheme_vs = document_processor.create_vector_stores(
        vector_store_path=temp_vector_store_path
    )
    
    # Verify both vector stores were created
    assert disease_vs is not None
    assert scheme_vs is not None
    assert isinstance(disease_vs, FAISS)
    assert isinstance(scheme_vs, FAISS)
    
    # Test disease vector store
    disease_results = disease_vs.similarity_search("citrus disease", k=1)
    assert len(disease_results) > 0
    assert disease_results[0].metadata["collection"] == "disease"
    
    # Test scheme vector store
    scheme_results = scheme_vs.similarity_search("government scheme", k=1)
    assert len(scheme_results) > 0
    assert scheme_results[0].metadata["collection"] == "scheme"


def test_vector_store_metadata_includes_required_fields(document_processor):
    """
    Test that stored embeddings include all required metadata fields.
    Requirements: 1.5
    """
    # Process a PDF
    vector_store = document_processor.process_pdf(
        pdf_path="CitrusPlantPestsAndDiseases.pdf",
        collection_name="disease"
    )
    
    # Retrieve some documents
    results = vector_store.similarity_search("citrus", k=5)
    
    # Verify all results have required metadata
    for doc in results:
        assert "source" in doc.metadata, "Missing 'source' in metadata"
        assert "page" in doc.metadata, "Missing 'page' in metadata"
        assert "chunk_index" in doc.metadata, "Missing 'chunk_index' in metadata"
        assert "collection" in doc.metadata, "Missing 'collection' in metadata"
        
        # Verify metadata values are valid
        assert isinstance(doc.metadata["source"], str)
        assert isinstance(doc.metadata["page"], int)
        assert isinstance(doc.metadata["chunk_index"], int)
        assert doc.metadata["collection"] == "disease"


def test_save_and_load_vector_stores(document_processor, embedding_model, temp_vector_store_path):
    """
    Test that vector stores can be saved to disk and loaded back.
    Requirements: 1.4
    """
    # Create vector stores
    disease_vs, scheme_vs = document_processor.create_vector_stores(
        vector_store_path=temp_vector_store_path
    )
    
    # Verify files were created
    disease_path = os.path.join(temp_vector_store_path, "disease_vector_store")
    scheme_path = os.path.join(temp_vector_store_path, "scheme_vector_store")
    
    assert os.path.exists(disease_path), "Disease vector store directory not created"
    assert os.path.exists(scheme_path), "Scheme vector store directory not created"
    
    # Verify FAISS index files exist
    assert os.path.exists(os.path.join(disease_path, "index.faiss"))
    assert os.path.exists(os.path.join(scheme_path, "index.faiss"))
    
    # Load vector stores back
    loaded_disease_vs, loaded_scheme_vs = DocumentProcessor.load_vector_stores(
        vector_store_path=temp_vector_store_path,
        embedding_model=embedding_model
    )
    
    # Verify loaded vector stores work
    assert loaded_disease_vs is not None
    assert loaded_scheme_vs is not None
    
    # Test similarity search on loaded stores
    disease_results = loaded_disease_vs.similarity_search("citrus", k=1)
    scheme_results = loaded_scheme_vs.similarity_search("scheme", k=1)
    
    assert len(disease_results) > 0
    assert len(scheme_results) > 0
    
    # Verify metadata is preserved after loading
    assert disease_results[0].metadata["collection"] == "disease"
    assert scheme_results[0].metadata["collection"] == "scheme"


def test_vector_store_persistence_directory_creation(document_processor, temp_vector_store_path):
    """
    Test that vector store directory is created if it doesn't exist.
    Requirements: 1.4
    """
    # Use a nested path that doesn't exist
    nested_path = os.path.join(temp_vector_store_path, "nested", "path", "vector_stores")
    
    # Create vector stores with nested path
    disease_vs, scheme_vs = document_processor.create_vector_stores(
        vector_store_path=nested_path
    )
    
    # Verify directory was created
    assert os.path.exists(nested_path)
    assert os.path.exists(os.path.join(nested_path, "disease_vector_store"))
    assert os.path.exists(os.path.join(nested_path, "scheme_vector_store"))
