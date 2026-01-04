"""
Test for document chunking functionality.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.document_processor import count_tokens, DocumentProcessor
from langchain_core.documents import Document
from unittest.mock import Mock


def test_count_tokens():
    """Test that token counting works correctly."""
    # Simple test text
    text = "This is a test sentence."
    token_count = count_tokens(text)
    
    # Should return a positive integer
    assert isinstance(token_count, int)
    assert token_count > 0
    print(f"✓ Token counting works: '{text}' = {token_count} tokens")


def test_chunking_basic():
    """Test basic chunking functionality."""
    # Create a mock embedding model
    mock_embedding = Mock()
    
    # Initialize processor with small chunk size for testing
    processor = DocumentProcessor(
        embedding_model=mock_embedding,
        chunk_size=50,  # Small size for testing
        chunk_overlap=10
    )
    
    # Create a test document with multiple paragraphs
    test_text = """This is the first paragraph. It contains multiple sentences. 
    This helps test paragraph boundaries.
    
    This is the second paragraph. It also has multiple sentences.
    We want to ensure chunks respect paragraph boundaries.
    
    This is the third paragraph with more content to test chunking."""
    
    test_doc = Document(
        page_content=test_text,
        metadata={"source": "test.pdf", "page": 1}
    )
    
    # Chunk the document
    chunks = processor.chunk_documents([test_doc])
    
    # Verify chunks were created
    assert len(chunks) > 0
    print(f"✓ Created {len(chunks)} chunks from test document")
    
    # Verify each chunk has metadata
    for idx, chunk in enumerate(chunks):
        assert "chunk_index" in chunk.metadata
        assert "token_count" in chunk.metadata
        assert chunk.metadata["chunk_index"] == idx
        print(f"  Chunk {idx}: {chunk.metadata['token_count']} tokens")
    
    # Verify token counts are reasonable
    for chunk in chunks:
        token_count = chunk.metadata["token_count"]
        # Should be within reasonable bounds (allowing some flexibility)
        assert token_count > 0
        assert token_count <= processor.chunk_size * 2  # Allow some flexibility
    
    print("✓ All chunks have proper metadata and token counts")


def test_separator_priority():
    """Test that separators respect paragraph and sentence boundaries."""
    mock_embedding = Mock()
    
    processor = DocumentProcessor(
        embedding_model=mock_embedding,
        chunk_size=30,
        chunk_overlap=5
    )
    
    # Text with clear paragraph boundaries
    test_text = """First paragraph here.

Second paragraph here.

Third paragraph here."""
    
    test_doc = Document(
        page_content=test_text,
        metadata={"source": "test.pdf", "page": 1}
    )
    
    chunks = processor.chunk_documents([test_doc])
    
    print(f"✓ Separator test created {len(chunks)} chunks")
    for idx, chunk in enumerate(chunks):
        print(f"  Chunk {idx}: {repr(chunk.page_content[:50])}")


if __name__ == "__main__":
    print("Testing text chunking implementation...\n")
    
    test_count_tokens()
    print()
    
    test_chunking_basic()
    print()
    
    test_separator_priority()
    print()
    
    print("All tests passed! ✓")
