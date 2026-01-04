"""
Hybrid Retriever with BM25 Keyword Search
Combines BM25 keyword search with semantic search for improved retrieval.
Task 18.1: Implement BM25 Keyword Search
"""

import logging
import pickle
from typing import List, Tuple, Optional, Dict
from pathlib import Path

from rank_bm25 import BM25Okapi
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retriever combining BM25 keyword search with semantic search.
    
    BM25 (Best Matching 25) is a probabilistic ranking function used for keyword-based
    information retrieval. It's particularly effective for:
    - Exact term matching (e.g., disease names like "Citrus Canker")
    - Scheme names and specific terminology
    - Queries with important keywords that should be matched exactly
    
    This class provides:
    - BM25 indexing for document collections
    - BM25 search with configurable top-k results
    - Score normalization for combining with semantic search
    - Persistence of BM25 indexes to disk
    
    Task 18.1: Implement BM25 Keyword Search
    - Better exact term matching for disease/scheme names
    - Improved recall for specific queries
    """
    
    def __init__(
        self,
        vector_store: FAISS,
        documents: List[Document],
        collection_name: str,
        k: int = 10
    ):
        """
        Initialize the hybrid retriever with BM25 and semantic search.
        
        Args:
            vector_store: FAISS vector store for semantic search
            documents: List of documents to index with BM25
            collection_name: Name of the collection (e.g., "disease", "scheme")
            k: Number of top results to retrieve (default: 10)
        """
        self.vector_store = vector_store
        self.documents = documents
        self.collection_name = collection_name
        self.k = k
        
        # Build BM25 index
        self.bm25_index = self._build_bm25_index(documents)
        
        logger.info(
            f"HybridRetriever initialized for '{collection_name}' collection "
            f"with {len(documents)} documents, k={k}"
        )
    
    def _build_bm25_index(self, documents: List[Document]) -> BM25Okapi:
        """
        Build BM25 index from documents.
        
        BM25 requires tokenized documents (list of words for each document).
        We use simple whitespace tokenization and lowercase normalization.
        
        Args:
            documents: List of Document objects to index
            
        Returns:
            BM25Okapi index
        """
        logger.info(f"Building BM25 index for {len(documents)} documents...")
        
        # Tokenize documents: split by whitespace and lowercase
        # This simple tokenization works well for agricultural terms
        tokenized_corpus = [
            doc.page_content.lower().split() for doc in documents
        ]
        
        # Build BM25 index
        bm25_index = BM25Okapi(tokenized_corpus)
        
        logger.info(
            f"BM25 index built successfully with {len(tokenized_corpus)} documents"
        )
        
        return bm25_index
    
    def bm25_search(self, query: str, k: Optional[int] = None) -> List[Tuple[Document, float]]:
        """
        Perform BM25 keyword search.
        
        BM25 scores documents based on term frequency and inverse document frequency.
        Higher scores indicate better matches for the query keywords.
        
        Args:
            query: Search query
            k: Number of top results to return (default: self.k)
            
        Returns:
            List of tuples (Document, bm25_score) sorted by score (highest first)
        """
        if k is None:
            k = self.k
        
        logger.info(f"Performing BM25 search for query: '{query[:100]}...'")
        
        # Tokenize query
        tokenized_query = query.lower().split()
        
        # Get BM25 scores for all documents
        bm25_scores = self.bm25_index.get_scores(tokenized_query)
        
        # Get top-k document indices
        top_k_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:k]
        
        # Create results with documents and scores
        results = [
            (self.documents[idx], float(bm25_scores[idx]))
            for idx in top_k_indices
        ]
        
        # Filter out zero scores (no keyword matches)
        results = [(doc, score) for doc, score in results if score > 0]
        
        top_score = results[0][1] if results else None
        score_str = f"{top_score:.4f}" if top_score is not None else "N/A"
        logger.info(
            f"BM25 search returned {len(results)} documents with non-zero scores "
            f"(top score: {score_str})"
        )
        
        return results
    
    def semantic_search(self, query: str, k: Optional[int] = None) -> List[Tuple[Document, float]]:
        """
        Perform semantic similarity search using FAISS.
        
        Args:
            query: Search query
            k: Number of top results to return (default: self.k)
            
        Returns:
            List of tuples (Document, similarity_score)
        """
        if k is None:
            k = self.k
        
        logger.info(f"Performing semantic search for query: '{query[:100]}...'")
        
        # FAISS similarity search with scores
        # Note: FAISS returns L2 distance (lower is better)
        results = self.vector_store.similarity_search_with_score(query, k=k)
        
        top_distance = results[0][1] if results else None
        distance_str = f"{top_distance:.4f}" if top_distance is not None else "N/A"
        logger.info(
            f"Semantic search returned {len(results)} documents "
            f"(top distance: {distance_str})"
        )
        
        return results
    
    def normalize_scores(
        self,
        results: List[Tuple[Document, float]],
        score_type: str = "bm25"
    ) -> List[Tuple[Document, float]]:
        """
        Normalize scores to [0, 1] range for combining different search methods.
        
        Args:
            results: List of (Document, score) tuples
            score_type: Type of score ("bm25" or "semantic")
            
        Returns:
            List of (Document, normalized_score) tuples
        """
        if not results:
            return []
        
        scores = [score for _, score in results]
        
        if score_type == "bm25":
            # BM25 scores: higher is better, normalize to [0, 1]
            max_score = max(scores) if scores else 1.0
            if max_score > 0:
                normalized = [
                    (doc, score / max_score) for doc, score in results
                ]
            else:
                normalized = [(doc, 0.0) for doc, _ in results]
        
        elif score_type == "semantic":
            # FAISS L2 distance: lower is better, convert to similarity [0, 1]
            # Use exponential decay: similarity = exp(-distance)
            import math
            normalized = [
                (doc, math.exp(-distance)) for doc, distance in results
            ]
        
        else:
            raise ValueError(f"Unknown score type: {score_type}")
        
        return normalized
    
    def save_bm25_index(self, save_path: str):
        """
        Save BM25 index to disk for persistence.
        
        Args:
            save_path: Directory path to save the index
        """
        save_dir = Path(save_path)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save BM25 index
        bm25_file = save_dir / f"{self.collection_name}_bm25.pkl"
        with open(bm25_file, 'wb') as f:
            pickle.dump(self.bm25_index, f)
        
        # Save documents for reconstruction
        docs_file = save_dir / f"{self.collection_name}_docs.pkl"
        with open(docs_file, 'wb') as f:
            pickle.dump(self.documents, f)
        
        logger.info(
            f"BM25 index and documents saved to {save_dir} "
            f"for collection '{self.collection_name}'"
        )
    
    @classmethod
    def load(
        cls,
        vector_store_path: str,
        collection: str,
        k: int = 10
    ) -> 'HybridRetriever':
        """
        Load BM25 index from disk (simplified interface).
        
        Args:
            vector_store_path: Directory path containing vector stores and BM25 indexes
            collection: Collection name ("disease" or "scheme")
            k: Number of top results to retrieve (default: 10)
            
        Returns:
            HybridRetriever instance with loaded BM25 index
            
        Raises:
            FileNotFoundError: If BM25 index files not found
        """
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from app.config import get_config
        
        # Load configuration
        config = get_config()
        api_key = config.get("GEMINI_API_KEY")
        
        # Initialize embedding model
        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key
        )
        
        # Load vector store
        vector_store_file = Path(vector_store_path) / f"{collection}_vector_store"
        if not vector_store_file.exists():
            raise FileNotFoundError(
                f"Vector store not found: {vector_store_file}"
            )
        
        vector_store = FAISS.load_local(
            str(vector_store_file),
            embedding_model,
            allow_dangerous_deserialization=True
        )
        
        # Load BM25 index using the existing method
        return cls.load_bm25_index(
            vector_store=vector_store,
            load_path=vector_store_path,
            collection_name=collection,
            k=k
        )
    
    @classmethod
    def load_bm25_index(
        cls,
        vector_store: FAISS,
        load_path: str,
        collection_name: str,
        k: int = 10
    ) -> 'HybridRetriever':
        """
        Load BM25 index from disk.
        
        Args:
            vector_store: FAISS vector store for semantic search
            load_path: Directory path to load the index from
            collection_name: Name of the collection (e.g., "disease", "scheme")
            k: Number of top results to retrieve (default: 10)
            
        Returns:
            HybridRetriever instance with loaded BM25 index
        """
        load_dir = Path(load_path)
        
        # Load BM25 index
        bm25_file = load_dir / f"{collection_name}_bm25.pkl"
        with open(bm25_file, 'rb') as f:
            bm25_index = pickle.load(f)
        
        # Load documents
        docs_file = load_dir / f"{collection_name}_docs.pkl"
        with open(docs_file, 'rb') as f:
            documents = pickle.load(f)
        
        # Create instance
        instance = cls(vector_store, documents, collection_name, k)
        instance.bm25_index = bm25_index
        
        logger.info(
            f"BM25 index and documents loaded from {load_dir} "
            f"for collection '{collection_name}'"
        )
        
        return instance
    
    def get_statistics(self) -> Dict[str, any]:
        """
        Get statistics about the BM25 index.
        
        Returns:
            Dictionary with index statistics
        """
        return {
            "collection_name": self.collection_name,
            "num_documents": len(self.documents),
            "k": self.k,
            "avg_doc_length": sum(len(doc.page_content.split()) for doc in self.documents) / len(self.documents) if self.documents else 0,
            "total_tokens": sum(len(doc.page_content.split()) for doc in self.documents)
        }
    
    def hybrid_search(
        self,
        query: str,
        vector_store: Optional[FAISS] = None,
        k: Optional[int] = None,
        bm25_weight: float = 0.4,
        semantic_weight: float = 0.6,
        fusion_method: str = "rrf",
        rrf_k: int = 60
    ) -> List[Document]:
        """
        Perform hybrid search combining BM25 and semantic search.
        
        Task 18.2: Implement Hybrid Search (BM25 + Semantic)
        
        This method combines BM25 keyword search with semantic similarity search
        using either weighted score fusion or Reciprocal Rank Fusion (RRF).
        
        Reciprocal Rank Fusion (RRF):
        - Combines rankings from multiple retrieval methods
        - Formula: RRF_score = sum(1 / (k + rank_i)) for each method
        - More robust than score fusion (doesn't require score normalization)
        - Default k=60 is standard in literature
        
        Weighted Score Fusion:
        - Combines normalized scores with configurable weights
        - Formula: final_score = w1 * bm25_score + w2 * semantic_score
        - Requires score normalization to [0, 1] range
        
        Args:
            query: Search query
            vector_store: Optional FAISS vector store (uses self.vector_store if not provided)
            k: Number of top results to return (default: self.k)
            bm25_weight: Weight for BM25 scores (default: 0.4)
            semantic_weight: Weight for semantic scores (default: 0.6)
            fusion_method: Fusion method - 'rrf' or 'weighted' (default: 'rrf')
            rrf_k: RRF constant (default: 60)
            
        Returns:
            List of Document objects sorted by combined score (highest first)
        """
        if k is None:
            k = self.k
        
        if vector_store is None:
            vector_store = self.vector_store
        
        use_rrf = (fusion_method == "rrf")
        
        logger.info(
            f"Performing hybrid search for query: '{query[:100]}...' "
            f"(BM25 weight: {bm25_weight}, Semantic weight: {semantic_weight}, "
            f"Fusion: {fusion_method})"
        )
        
        # Retrieve more candidates for better fusion
        # Retrieve 2x k to ensure good coverage after fusion
        retrieval_k = k * 2
        
        # Perform BM25 search
        bm25_results = self.bm25_search(query, k=retrieval_k)
        
        # Perform semantic search using provided or default vector store
        # Temporarily update vector store if provided
        original_vs = self.vector_store
        if vector_store is not None:
            self.vector_store = vector_store
        
        semantic_results = self.semantic_search(query, k=retrieval_k)
        
        # Restore original vector store
        self.vector_store = original_vs
        
        if use_rrf:
            # Use Reciprocal Rank Fusion
            combined_results = self._reciprocal_rank_fusion(
                bm25_results,
                semantic_results,
                k=rrf_k,
                bm25_weight=bm25_weight,
                semantic_weight=semantic_weight
            )
        else:
            # Use weighted score fusion
            combined_results = self._weighted_score_fusion(
                bm25_results,
                semantic_results,
                bm25_weight=bm25_weight,
                semantic_weight=semantic_weight
            )
        
        # Return top-k results (documents only, not scores)
        final_results = [doc for doc, _ in combined_results[:k]]
        
        logger.info(
            f"Hybrid search returned {len(final_results)} documents"
        )
        
        return final_results
    
    def _reciprocal_rank_fusion(
        self,
        bm25_results: List[Tuple[Document, float]],
        semantic_results: List[Tuple[Document, float]],
        k: int = 60,
        bm25_weight: float = 0.4,
        semantic_weight: float = 0.6
    ) -> List[Tuple[Document, float]]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF is a simple yet effective method for combining rankings from multiple
        retrieval systems. It's more robust than score fusion because it doesn't
        require score normalization.
        
        Formula: RRF_score(d) = sum_i(weight_i / (k + rank_i(d)))
        
        where:
        - d is a document
        - rank_i(d) is the rank of document d in retrieval method i
        - k is a constant (typically 60)
        - weight_i is the weight for retrieval method i
        
        Args:
            bm25_results: Results from BM25 search
            semantic_results: Results from semantic search
            k: RRF constant (default: 60)
            bm25_weight: Weight for BM25 rankings (default: 0.4)
            semantic_weight: Weight for semantic rankings (default: 0.6)
            
        Returns:
            List of (Document, rrf_score) tuples sorted by score (highest first)
        """
        # Create document ID mapping (use page_content as unique identifier)
        doc_scores = {}
        
        # Process BM25 results
        for rank, (doc, _) in enumerate(bm25_results, start=1):
            doc_id = id(doc)  # Use object id as unique identifier
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "score": 0.0}
            
            # Add weighted RRF score from BM25
            rrf_score = bm25_weight / (k + rank)
            doc_scores[doc_id]["score"] += rrf_score
        
        # Process semantic results
        for rank, (doc, _) in enumerate(semantic_results, start=1):
            doc_id = id(doc)
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "score": 0.0}
            
            # Add weighted RRF score from semantic search
            rrf_score = semantic_weight / (k + rank)
            doc_scores[doc_id]["score"] += rrf_score
        
        # Sort by combined RRF score
        sorted_results = sorted(
            doc_scores.values(),
            key=lambda x: x["score"],
            reverse=True
        )
        
        # Convert to list of tuples
        combined_results = [
            (item["doc"], item["score"]) for item in sorted_results
        ]
        
        logger.info(
            f"RRF fusion combined {len(bm25_results)} BM25 results and "
            f"{len(semantic_results)} semantic results into "
            f"{len(combined_results)} unique documents"
        )
        
        return combined_results
    
    def _weighted_score_fusion(
        self,
        bm25_results: List[Tuple[Document, float]],
        semantic_results: List[Tuple[Document, float]],
        bm25_weight: float = 0.4,
        semantic_weight: float = 0.6
    ) -> List[Tuple[Document, float]]:
        """
        Combine results using weighted score fusion.
        
        This method normalizes scores from both retrieval methods to [0, 1]
        and combines them using weighted averaging.
        
        Formula: final_score(d) = w1 * norm_bm25(d) + w2 * norm_semantic(d)
        
        Args:
            bm25_results: Results from BM25 search
            semantic_results: Results from semantic search
            bm25_weight: Weight for BM25 scores (default: 0.4)
            semantic_weight: Weight for semantic scores (default: 0.6)
            
        Returns:
            List of (Document, combined_score) tuples sorted by score (highest first)
        """
        # Normalize scores
        bm25_normalized = self.normalize_scores(bm25_results, score_type="bm25")
        semantic_normalized = self.normalize_scores(semantic_results, score_type="semantic")
        
        # Create document score mapping
        doc_scores = {}
        
        # Add BM25 scores
        for doc, score in bm25_normalized:
            doc_id = id(doc)
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "bm25": 0.0, "semantic": 0.0}
            doc_scores[doc_id]["bm25"] = score
        
        # Add semantic scores
        for doc, score in semantic_normalized:
            doc_id = id(doc)
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {"doc": doc, "bm25": 0.0, "semantic": 0.0}
            doc_scores[doc_id]["semantic"] = score
        
        # Calculate weighted combined scores
        for doc_id in doc_scores:
            bm25_score = doc_scores[doc_id]["bm25"]
            semantic_score = doc_scores[doc_id]["semantic"]
            combined_score = (bm25_weight * bm25_score) + (semantic_weight * semantic_score)
            doc_scores[doc_id]["combined"] = combined_score
        
        # Sort by combined score
        sorted_results = sorted(
            doc_scores.values(),
            key=lambda x: x["combined"],
            reverse=True
        )
        
        # Convert to list of tuples
        combined_results = [
            (item["doc"], item["combined"]) for item in sorted_results
        ]
        
        logger.info(
            f"Weighted fusion combined {len(bm25_results)} BM25 results and "
            f"{len(semantic_results)} semantic results into "
            f"{len(combined_results)} unique documents"
        )
        
        return combined_results
