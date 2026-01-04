"""
Test for embedding generation functionality.
"""

import sys
import os
import pytest
from unittest.mock import Mock, MagicMock

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.document_processor import DocumentProcessor
from langchain_core.documents import Document


def test_generate_embeddings_with_mock():
    """Test embedding generation with mock embedding model."""
    # Create a mock embedding model
    mock_embedding = Mock()
    mock_embedding.embed_query = Mock(return_value=[0.1] * 768)  # 768-dim vector
    
    processor = DocumentProcessor(embedding_model=mock_embedding)
    
    # Create test chunks
    test_chunks = [
        Document(
            page_content="Test content 1",
            metadata={"source": "test.pdf", "page": 1, "chunk_index": 0}
        ),
        Document(
            page_content="Test content 2",
            metadata={"source": "test.pdf", "page": 1, "chunk_index": 1}
        )
    ]
    
    # Generate embeddings
    result = processor.generate_embeddings(test_chunks)
    
    # Verify results
    assert len(result) == len(test_chunks)
    assert mock_embedding.embed_query.called
    print(f"✓ Generated embeddings for {len(result)} chunks")


def test_generate_embeddings_empty_list():
    """Test embedding generation with empty chunk list."""
    mock_embedding = Mock()
    processor = DocumentProcessor(embedding_model=mock_embedding)
    
    # Test with empty list
    result = processor.generate_embeddings([])
    
    # Should return empty list without calling embedding model
    assert result == []
    assert not mock_embedding.embed_query.called
    print("✓ Empty chunk list handled correctly")


def test_generate_embeddings_error_handling():
    """Test error handling when embedding generation fails."""
    # Create a mock that raises an error
    mock_embedding = Mock()
    mock_embedding.embed_query = Mock(side_effect=Exception("API Error"))
    
    processor = DocumentProcessor(embedding_model=mock_embedding)
    
    test_chunks = [
        Document(
            page_content="Test content",
            metadata={"source": "test.pdf", "page": 1, "chunk_index": 0}
        )
    ]
    
    # Should raise an exception with helpful error message
    with pytest.raises(Exception) as exc_info:
        processor.generate_embeddings(test_chunks)
    
    # Verify error message mentions API key and model
    error_msg = str(exc_info.value)
    assert "GEMINI_API_KEY" in error_msg or "text-embedding-004" in error_msg
    print("✓ Error handling works correctly")


def test_generate_embeddings_empty_embedding():
    """Test error handling when embedding model returns empty embedding."""
    # Create a mock that returns empty embedding
    mock_embedding = Mock()
    mock_embedding.embed_query = Mock(return_value=[])
    
    processor = DocumentProcessor(embedding_model=mock_embedding)
    
    test_chunks = [
        Document(
            page_content="Test content",
            metadata={"source": "test.pdf", "page": 1, "chunk_index": 0}
        )
    ]
    
    # Should raise an exception
    with pytest.raises(Exception) as exc_info:
        processor.generate_embeddings(test_chunks)
    
    error_msg = str(exc_info.value)
    assert "empty embedding" in error_msg.lower() or "GEMINI_API_KEY" in error_msg
    print("✓ Empty embedding detection works correctly")


if __name__ == "__main__":
    print("Testing embedding generation implementation...\n")
    
    test_generate_embeddings_with_mock()
    print()
    
    test_generate_embeddings_empty_list()
    print()
    
    test_generate_embeddings_error_handling()
    print()
    
    test_generate_embeddings_empty_embedding()
    print()
    
    print("All tests passed! ✓")
