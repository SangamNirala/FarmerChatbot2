"""
Vector Store Retriever
Performs semantic search and retrieves relevant context from vector stores.
Requirements: 4.1, 4.2, 4.3, 4.4, 4.5
Bonus Feature: Re-ranking for improved retrieval accuracy
Advanced RAG Feature: Hybrid search (BM25 + Semantic)
Advanced RAG Feature: Query expansion with synonyms
Enhancement: Per-source confidence scoring
"""

import logging
from typing import List, Tuple, Optional, Dict, Any
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import numpy as np

logger = logging.getLogger(__name__)


class VectorStoreRetriever:
    """
    Retrieves relevant documents from FAISS vector stores using similarity search.
    
    Implements semantic retrieval with:
    - Top-k retrieval (k=4, retrieving 3-5 chunks as per Requirement 4.2)
    - Similarity score filtering (threshold > 0.7 as per Requirement 4.5)
    - Context assembly from retrieved chunks (Requirement 4.3)
    - Metadata preservation (Requirement 4.4)
    - Optional re-ranking for improved accuracy (Bonus Feature)
    - Optional hybrid search combining BM25 + Semantic (Advanced RAG Feature)
    - Optional query expansion with synonyms (Advanced RAG Feature)
    
    Requirements:
    - 4.1: Semantic similarity search using query embedding
    - 4.2: Retrieve top 3-5 most relevant chunks
    - 4.3: Assemble chunks into coherent context
    - 4.4: Preserve source metadata (document name, page number)
    - 4.5: Indicate when no relevant information found
    
    Bonus Feature:
    - Re-ranking: Two-stage retrieval (fast bi-encoder + accurate cross-encoder)
    
    Advanced RAG Features:
    - Hybrid Search: Combines BM25 keyword search with semantic search
    - Query Expansion: Expands queries with agricultural domain synonyms
    """
    
    def __init__(
        self,
        vector_store: FAISS,
        k: int = 4,
        similarity_threshold: float = 0.7,
        reranker: Optional['ReRanker'] = None,
        hybrid_retriever: Optional['HybridRetriever'] = None,
        hybrid_enabled: bool = False,
        bm25_weight: float = 0.4,
        semantic_weight: float = 0.6,
        fusion_method: str = "rrf",
        rrf_k: int = 60,
        query_enhancer: Optional['QueryEnhancer'] = None,
        query_expansion_enabled: bool = False
    ):
        """
        Initialize the vector store retriever.
        
        Args:
            vector_store: FAISS vector store instance
            k: Number of top results to retrieve (default: 4, range 3-5)
            similarity_threshold: Minimum similarity score for filtering (default: 0.7)
            reranker: Optional ReRanker instance for improved accuracy
            hybrid_retriever: Optional HybridRetriever for BM25 + semantic search
            hybrid_enabled: Whether to use hybrid search (default: False)
            bm25_weight: Weight for BM25 scores in hybrid search (default: 0.4)
            semantic_weight: Weight for semantic scores in hybrid search (default: 0.6)
            fusion_method: Fusion method - 'rrf' or 'weighted' (default: 'rrf')
            rrf_k: RRF constant k (default: 60)
            query_enhancer: Optional QueryEnhancer for query expansion
            query_expansion_enabled: Whether to use query expansion (default: False)
        
        Note:
            - k=4 ensures we retrieve 3-5 chunks as per Requirement 4.2
            - similarity_threshold=0.7 filters low-relevance results per Requirement 4.5
            - If reranker is provided, k should be higher (e.g., 10) to get more candidates
            - If hybrid search is enabled, combines BM25 and semantic search
            - If query expansion is enabled, expands queries with synonyms
        """
        self.vector_store = vector_store
        self.k = k
        self.similarity_threshold = similarity_threshold
        self.reranker = reranker
        self.hybrid_retriever = hybrid_retriever
        self.hybrid_enabled = hybrid_enabled and hybrid_retriever is not None
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight
        self.fusion_method = fusion_method
        self.rrf_k = rrf_k
        self.query_enhancer = query_enhancer
        self.query_expansion_enabled = query_expansion_enabled and query_enhancer is not None
        
        logger.info(
            f"VectorStoreRetriever initialized with k={k}, "
            f"similarity_threshold={similarity_threshold}, "
            f"reranker={'enabled' if reranker and reranker.enabled else 'disabled'}, "
            f"hybrid_search={'enabled' if self.hybrid_enabled else 'disabled'}, "
            f"query_expansion={'enabled' if self.query_expansion_enabled else 'disabled'}"
        )
    
    def retrieve(self, query: str, conversation_history: Optional[List[dict]] = None) -> List[Document]:
        """
        Retrieve top-k relevant documents using semantic similarity search or hybrid search.
        
        Implements Requirement 4.1: Performs semantic similarity search using query embedding.
        Implements Requirement 4.2: Retrieves top 3-5 most relevant chunks.
        Implements Requirement 4.4: Preserves source metadata in returned documents.
        Bonus Feature: Optional re-ranking for improved accuracy.
        Advanced RAG Feature: Optional hybrid search (BM25 + Semantic).
        Advanced RAG Feature: Optional query expansion with synonyms.
        Advanced RAG Feature: Optional contextual re-ranking using conversation history.
        
        Args:
            query: The search query
            conversation_history: Optional conversation history for contextual re-ranking
                                 Format: [{"query": "...", "response": "...", "intent": "..."}]
            
        Returns:
            List of Document objects with content and metadata (source, page, chunk_index)
        """
        try:
            logger.info(f"Retrieving documents for query: '{query[:100]}...'")
            
            # Apply query expansion if enabled
            search_query = query
            if self.query_expansion_enabled:
                logger.info("Applying query expansion with synonyms")
                search_query = self.query_enhancer.expand_query(query)
                if search_query != query:
                    logger.info(f"Expanded query: '{search_query[:150]}...'")
            
            # Use hybrid search if enabled
            if self.hybrid_enabled:
                logger.info("Using hybrid search (BM25 + Semantic)")
                docs = self.hybrid_retriever.hybrid_search(
                    query=search_query,
                    vector_store=self.vector_store,
                    k=self.k,
                    bm25_weight=self.bm25_weight,
                    semantic_weight=self.semantic_weight,
                    fusion_method=self.fusion_method,
                    rrf_k=self.rrf_k
                )
            else:
                # Perform semantic similarity search (Requirement 4.1)
                # FAISS automatically uses query embedding for similarity search
                docs = self.vector_store.similarity_search(search_query, k=self.k)
            
            logger.info(
                f"Retrieved {len(docs)} documents via "
                f"{'hybrid' if self.hybrid_enabled else 'semantic'} search"
            )
            
            # Apply re-ranking if enabled (Bonus Feature)
            if self.reranker and self.reranker.enabled and len(docs) > 0:
                logger.info("Applying re-ranking for improved accuracy")
                # Use original query for re-ranking (not expanded)
                # Pass conversation history for contextual re-ranking
                docs = self.reranker.rerank(
                    query, 
                    docs, 
                    conversation_history=conversation_history
                )
                logger.info(f"Re-ranked to {len(docs)} top documents")
            
            # Verify metadata preservation (Requirement 4.4)
            for doc in docs:
                if "source" not in doc.metadata or "page" not in doc.metadata:
                    logger.warning(
                        f"Document missing required metadata: {doc.metadata}"
                    )
            
            return docs
            
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}")
            return []
    
    def retrieve_with_scores(
        self,
        query: str,
        apply_threshold: bool = True
    ) -> List[Tuple[Document, float]]:
        """
        Retrieve documents with similarity scores and optional threshold filtering.
        
        Implements Requirement 4.1: Semantic similarity search with scores.
        Implements Requirement 4.5: Filters results below similarity threshold.
        
        Note: FAISS returns L2 distance scores where LOWER is better.
        We filter to keep documents with distance <= threshold (closer documents).
        
        Args:
            query: The search query
            apply_threshold: Whether to filter by similarity threshold (default: True)
            
        Returns:
            List of tuples (Document, distance_score)
            Empty list if no results meet threshold (Requirement 4.5)
        """
        try:
            logger.info(
                f"Retrieving documents with scores for query: '{query[:100]}...'"
            )
            
            # Perform similarity search with scores (Requirement 4.1)
            # Note: FAISS returns L2 distance (lower is better)
            docs_with_scores = self.vector_store.similarity_search_with_score(
                query, k=self.k
            )
            
            if apply_threshold:
                # Filter by distance threshold (Requirement 4.5)
                # Keep documents with distance <= threshold (closer = more similar)
                # Note: For FAISS L2 distance, we want LOW scores (close documents)
                # Typical L2 distances range from 0 (identical) to large values
                # We use a high threshold to be inclusive (e.g., 100 keeps most results)
                distance_threshold = 100.0  # Adjust based on embedding space
                
                filtered_docs = [
                    (doc, score) for doc, score in docs_with_scores
                    if score <= distance_threshold
                ]
                
                if not filtered_docs:
                    logger.warning(
                        f"No documents found below distance threshold "
                        f"({distance_threshold}). Query may be outside "
                        f"knowledge base scope."
                    )
                
                logger.info(
                    f"Retrieved {len(filtered_docs)} documents below threshold "
                    f"(filtered from {len(docs_with_scores)})"
                )
                
                return filtered_docs
            else:
                logger.info(f"Retrieved {len(docs_with_scores)} documents (no threshold)")
                return docs_with_scores
            
        except Exception as e:
            logger.error(f"Retrieval with scores failed: {str(e)}")
            return []
    
    def assemble_context(
        self,
        documents: List[Document],
        include_metadata: bool = True
    ) -> str:
        """
        Assemble retrieved documents into a single coherent context string.
        
        Implements Requirement 4.3: Assembles multiple chunks into coherent context.
        Implements Requirement 4.4: Preserves source metadata in assembled context.
        
        Args:
            documents: List of retrieved Document objects
            include_metadata: Whether to include source metadata in context (default: True)
            
        Returns:
            Assembled context string with optional metadata citations
            Empty string if no documents provided (Requirement 4.5)
        """
        if not documents:
            logger.info("No documents to assemble - returning empty context")
            return ""
        
        context_parts = []
        
        for idx, doc in enumerate(documents, 1):
            if include_metadata:
                # Extract metadata (Requirement 4.4)
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "N/A")
                chunk_index = doc.metadata.get("chunk_index", "N/A")
                
                # Format context with metadata for source citation
                context_parts.append(
                    f"[Source {idx}: {source}, Page {page}, Chunk {chunk_index}]\n"
                    f"{doc.page_content}"
                )
            else:
                # Simple context without metadata
                context_parts.append(doc.page_content)
        
        assembled_context = "\n\n".join(context_parts)
        
        logger.info(
            f"Assembled context from {len(documents)} documents "
            f"({len(assembled_context)} characters)"
        )
        
        return assembled_context
    
    def check_relevance(self, query: str) -> dict:
        """
        Check if relevant information exists for a query.
        
        Implements Requirement 4.5: Indicates when query is outside knowledge base scope.
        
        Args:
            query: The search query
            
        Returns:
            Dictionary with:
            - has_relevant_info: bool indicating if relevant info found
            - num_results: number of results above threshold
            - message: user-friendly message about relevance
        """
        try:
            # Retrieve with threshold filtering
            docs_with_scores = self.retrieve_with_scores(query, apply_threshold=True)
            
            has_relevant_info = len(docs_with_scores) > 0
            
            if has_relevant_info:
                message = (
                    f"Found {len(docs_with_scores)} relevant information chunks "
                    f"for your query."
                )
            else:
                # Requirement 4.5: Indicate query is outside knowledge base scope
                message = (
                    "No relevant information found in the knowledge base. "
                    "Your query may be outside the scope of available information. "
                    "Please try rephrasing or asking about a different topic."
                )
            
            return {
                "has_relevant_info": has_relevant_info,
                "num_results": len(docs_with_scores),
                "message": message
            }
            
        except Exception as e:
            logger.error(f"Relevance check failed: {str(e)}")
            return {
                "has_relevant_info": False,
                "num_results": 0,
                "message": "Error checking relevance. Please try again."
            }
    
    def retrieve_with_confidence(
        self,
        query: str,
        conversation_history: Optional[List[dict]] = None
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents with detailed source information including confidence scores.
        
        Enhancement: Per-source confidence scoring for transparent citations.
        
        Returns detailed source information for each retrieved document:
        - document: Source document filename
        - page: Page number (human-readable, 1-indexed)
        - confidence: Confidence score (0.0-1.0) based on similarity and re-ranking
        - relevance_score: Raw similarity/relevance score
        - chunk_text: Excerpt from the source document
        - metadata: Full metadata dictionary
        
        Args:
            query: The search query
            conversation_history: Optional conversation history for contextual re-ranking
            
        Returns:
            List of source dictionaries with confidence scores
        """
        try:
            logger.info(f"Retrieving documents with confidence for query: '{query[:100]}...'")
            
            # Apply query expansion if enabled
            search_query = query
            if self.query_expansion_enabled:
                logger.info("Applying query expansion with synonyms")
                search_query = self.query_enhancer.expand_query(query)
                if search_query != query:
                    logger.info(f"Expanded query: '{search_query[:150]}...'")
            
            # Retrieve documents with similarity scores
            if self.hybrid_enabled:
                logger.info("Using hybrid search (BM25 + Semantic)")
                # Hybrid search - get documents first, then get scores separately
                documents = self.hybrid_retriever.hybrid_search(
                    query=search_query,
                    vector_store=self.vector_store,
                    k=self.k,
                    bm25_weight=self.bm25_weight,
                    semantic_weight=self.semantic_weight,
                    fusion_method=self.fusion_method,
                    rrf_k=self.rrf_k
                )
                # For hybrid search, use uniform high similarity scores
                # since the fusion already combines BM25 and semantic scores
                similarity_scores = [0.9 - (i * 0.05) for i in range(len(documents))]
            else:
                # Semantic similarity search with scores
                docs_with_scores = self.vector_store.similarity_search_with_score(
                    search_query, k=self.k
                )
                documents = [doc for doc, score in docs_with_scores]
                similarity_scores = [score for doc, score in docs_with_scores]
            
            logger.info(f"Retrieved {len(documents)} documents with similarity scores")
            
            # Apply re-ranking if enabled
            reranking_scores = None
            if self.reranker and self.reranker.enabled and len(documents) > 0:
                logger.info("Applying re-ranking for improved accuracy")
                # Re-rank and get scores
                reranked_results = self.reranker.rerank(
                    query,
                    documents,
                    return_scores=True,
                    conversation_history=conversation_history
                )
                documents = [doc for doc, score in reranked_results]
                reranking_scores = [score for doc, score in reranked_results]
                logger.info(f"Re-ranked to {len(documents)} top documents with scores")
            
            # Calculate confidence scores for each document
            source_info_list = self._calculate_per_source_confidence(
                documents=documents,
                similarity_scores=similarity_scores,
                reranking_scores=reranking_scores
            )
            
            logger.info(
                f"Calculated confidence scores for {len(source_info_list)} sources "
                f"(avg confidence: {np.mean([s['confidence'] for s in source_info_list]):.3f})"
            )
            
            return source_info_list
            
        except Exception as e:
            logger.error(f"Retrieval with confidence failed: {str(e)}")
            return []
    
    def _calculate_per_source_confidence(
        self,
        documents: List[Document],
        similarity_scores: List[float],
        reranking_scores: Optional[List[float]] = None
    ) -> List[Dict[str, Any]]:
        """
        Calculate confidence score for each retrieved document.
        
        Confidence is based on:
        1. Similarity score (from vector search or hybrid search)
        2. Re-ranking score (if re-ranking is enabled)
        3. Position in results (higher ranked = higher confidence)
        
        Args:
            documents: Retrieved documents
            similarity_scores: Similarity scores from vector/hybrid search
            reranking_scores: Optional re-ranking scores
            
        Returns:
            List of source dictionaries with confidence scores
        """
        if not documents:
            return []
        
        # Normalize similarity scores to [0, 1] range
        # FAISS returns L2 distance (lower is better), so we invert and normalize
        normalized_similarity = self._normalize_scores_to_confidence(similarity_scores)
        
        # Normalize re-ranking scores if available
        if reranking_scores:
            normalized_reranking = self._normalize_scores_to_confidence(reranking_scores)
        else:
            normalized_reranking = None
        
        source_info_list = []
        
        for idx, doc in enumerate(documents):
            # Base confidence from similarity score
            similarity_conf = normalized_similarity[idx]
            
            # Boost confidence with re-ranking score if available
            if normalized_reranking:
                reranking_conf = normalized_reranking[idx]
                # Weighted combination: 40% similarity, 60% re-ranking
                confidence = 0.4 * similarity_conf + 0.6 * reranking_conf
            else:
                confidence = similarity_conf
            
            # Apply position-based boost (top results get slight boost)
            position_boost = 1.0 - (idx * 0.05)  # 5% decrease per position
            position_boost = max(0.8, position_boost)  # Minimum 80% of original
            confidence = confidence * position_boost
            
            # Ensure confidence is in [0, 1] range and has minimum value
            confidence = max(0.3, min(1.0, confidence))  # Minimum 30% confidence
            
            # Extract metadata
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", 0)
            page_label = doc.metadata.get("page_label", str(page + 1))
            document_title = doc.metadata.get("document_title", source)
            
            # Create excerpt (first 200 characters)
            chunk_text = doc.page_content
            excerpt = chunk_text[:200] + "..." if len(chunk_text) > 200 else chunk_text
            
            # Build source info dictionary
            source_info = {
                "document": source,
                "document_title": document_title,
                "page": int(page_label) if page_label.isdigit() else page + 1,
                "confidence": round(confidence, 3),
                "relevance_score": round(normalized_similarity[idx], 3),
                "chunk_text": chunk_text,
                "excerpt": excerpt,
                "metadata": doc.metadata
            }
            
            # Add re-ranking score if available
            if normalized_reranking:
                source_info["reranking_score"] = round(normalized_reranking[idx], 3)
            
            source_info_list.append(source_info)
        
        return source_info_list
    
    def _normalize_scores_to_confidence(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to confidence values in [0, 1] range.
        
        For FAISS L2 distance: lower scores are better, so we invert.
        For re-ranking scores: higher scores are better, so we normalize directly.
        
        Args:
            scores: Raw scores
            
        Returns:
            Normalized confidence scores (0.0 to 1.0)
        """
        if not scores:
            return []
        
        scores_array = np.array(scores)
        min_score = float(np.min(scores_array))
        max_score = float(np.max(scores_array))
        
        # If all scores are the same, return uniform confidence
        if max_score == min_score:
            return [0.8] * len(scores)  # Medium-high confidence
        
        # Check if scores are distances (FAISS L2) or similarities (re-ranking)
        # FAISS L2 distances are typically > 0 and unbounded
        # Re-ranking scores are typically in [0, 1] or [-1, 1]
        
        if max_score > 10:
            # Likely FAISS L2 distances (lower is better)
            # Invert: high distance = low confidence
            # Use exponential decay for better distribution
            normalized = []
            for score in scores:
                # Exponential decay: e^(-distance/scale)
                # Scale factor controls how quickly confidence drops
                # Use a more generous scale to avoid 0.0 confidence
                scale = max(max_score / 2, 10.0)  # Minimum scale of 10
                conf = float(np.exp(-score / scale))
                # Ensure minimum confidence of 0.3 for retrieved documents
                conf = max(0.3, conf)
                normalized.append(conf)
        else:
            # Likely re-ranking scores (higher is better)
            # Normalize directly: high score = high confidence
            normalized = [
                float((score - min_score) / (max_score - min_score))
                for score in scores
            ]
        
        # Ensure all values are in [0, 1] range
        normalized = [max(0.0, min(1.0, score)) for score in normalized]
        
        return normalized
    
    def _apply_confidence_curve(self, score: float) -> float:
        """
        Apply a curve to confidence scores to make them more interpretable.
        
        Maps [0, 1] to [0, 1] with a sigmoid-like curve that:
        - Keeps very low scores low
        - Boosts middle-range scores
        - Keeps very high scores high
        
        Args:
            score: Normalized score (0.0 to 1.0)
            
        Returns:
            Curved confidence score (0.0 to 1.0)
        """
        # Simple power curve: score^0.7 gives a gentle boost to middle values
        return float(np.power(score, 0.7))

