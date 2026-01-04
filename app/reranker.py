"""
Re-Ranker for Improved Retrieval Accuracy
Uses cross-encoder models to re-rank retrieved documents for better relevance.
Supports contextual re-ranking using conversation history for multi-turn coherence.
Supports diversity re-ranking using Maximal Marginal Relevance (MMR) algorithm.
Bonus Feature: Improved retrieval accuracy
"""

import logging
from typing import List, Tuple, Optional, Dict
from langchain_core.documents import Document
from collections import Counter
import re
import numpy as np

logger = logging.getLogger(__name__)


class ReRanker:
    """
    Re-ranks retrieved documents using cross-encoder models for improved relevance.
    
    Cross-encoders provide more accurate relevance scoring than bi-encoders (embeddings)
    by jointly encoding the query and document together. This is computationally more
    expensive but provides better ranking quality.
    
    Strategy:
    - Retrieve top-10 candidates using fast bi-encoder (FAISS similarity search)
    - Re-rank using cross-encoder to select top-3 most relevant
    - This two-stage approach balances speed and accuracy
    
    Bonus Feature: Improved retrieval accuracy through semantic re-ranking
    """
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 3,
        enabled: bool = True,
        contextual_reranking_enabled: bool = False,
        context_boost_factor: float = 0.15,
        diversity_reranking_enabled: bool = False,
        relevance_weight: float = 0.7,
        diversity_weight: float = 0.3
    ):
        """
        Initialize the re-ranker with a cross-encoder model.
        
        Args:
            model_name: HuggingFace cross-encoder model name
                       Default: "cross-encoder/ms-marco-MiniLM-L-6-v2"
                       - Fast and accurate for semantic search
                       - Trained on MS MARCO passage ranking dataset
                       - 22M parameters, good balance of speed/quality
            top_k: Number of top documents to return after re-ranking (default: 3)
            enabled: Whether re-ranking is enabled (default: True)
            contextual_reranking_enabled: Whether to use conversation history for re-ranking (default: False)
            context_boost_factor: Boost factor for contextually relevant documents (default: 0.15)
            diversity_reranking_enabled: Whether to use diversity re-ranking (MMR) (default: False)
            relevance_weight: Weight for relevance in MMR (default: 0.7)
            diversity_weight: Weight for diversity in MMR (default: 0.3)
        """
        self.model_name = model_name
        self.top_k = top_k
        self.enabled = enabled
        self.contextual_reranking_enabled = contextual_reranking_enabled
        self.context_boost_factor = context_boost_factor
        self.diversity_reranking_enabled = diversity_reranking_enabled
        self.relevance_weight = relevance_weight
        self.diversity_weight = diversity_weight
        self.model = None
        
        if self.enabled:
            self._load_model()
        else:
            logger.info("Re-ranking is disabled")
        
        if self.contextual_reranking_enabled:
            logger.info(
                f"Contextual re-ranking enabled with boost factor: {self.context_boost_factor}"
            )
        
        if self.diversity_reranking_enabled:
            logger.info(
                f"Diversity re-ranking enabled (relevance: {self.relevance_weight}, "
                f"diversity: {self.diversity_weight})"
            )
    
    def _load_model(self):
        """
        Lazy load the cross-encoder model.
        
        Models are loaded on-demand to avoid startup delays if re-ranking is disabled.
        """
        try:
            from sentence_transformers import CrossEncoder
            
            logger.info(f"Loading cross-encoder model: {self.model_name}")
            self.model = CrossEncoder(self.model_name)
            logger.info(f"✓ Cross-encoder model loaded successfully")
            
        except ImportError as e:
            logger.error(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
            raise ImportError(
                "sentence-transformers is required for re-ranking. "
                "Install with: pip install sentence-transformers"
            ) from e
        except Exception as e:
            logger.error(f"Failed to load cross-encoder model: {str(e)}")
            raise
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        return_scores: bool = False,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> List[Document] | List[Tuple[Document, float]]:
        """
        Re-rank documents using cross-encoder scoring with optional contextual and diversity boosting.
        
        Args:
            query: The search query
            documents: List of candidate documents to re-rank
            return_scores: Whether to return scores with documents (default: False)
            conversation_history: Optional list of conversation turns for contextual re-ranking
                                 Format: [{"query": "...", "response": "...", "intent": "..."}]
            
        Returns:
            Top-k re-ranked documents (or tuples of (document, score) if return_scores=True)
            
        Note:
            - If re-ranking is disabled, returns original documents (limited to top_k)
            - If fewer documents than top_k, returns all documents
            - Scores are relevance scores (higher is better)
            - If contextual re-ranking is enabled and conversation history is provided,
              documents related to recent topics receive a score boost
            - If diversity re-ranking is enabled, uses MMR to balance relevance and diversity
        """
        if not self.enabled:
            logger.info("Re-ranking disabled, returning original documents")
            limited_docs = documents[:self.top_k]
            if return_scores:
                return [(doc, 0.0) for doc in limited_docs]
            return limited_docs
        
        if not documents:
            logger.info("No documents to re-rank")
            return []
        
        if len(documents) <= self.top_k:
            logger.info(
                f"Document count ({len(documents)}) <= top_k ({self.top_k}), "
                f"skipping re-ranking"
            )
            if return_scores:
                return [(doc, 0.0) for doc in documents]
            return documents
        
        try:
            # Ensure model is loaded
            if self.model is None:
                self._load_model()
            
            logger.info(
                f"Re-ranking {len(documents)} documents to select top {self.top_k}"
            )
            
            # Prepare query-document pairs for cross-encoder
            query_doc_pairs = [
                [query, doc.page_content] for doc in documents
            ]
            
            # Score all pairs using cross-encoder
            # Higher scores indicate better relevance
            scores = self.model.predict(query_doc_pairs)
            
            # Apply contextual boosting if enabled and history provided
            if self.contextual_reranking_enabled and conversation_history:
                scores = self._apply_contextual_boost(
                    documents, scores, conversation_history, query
                )
            
            # Apply diversity re-ranking if enabled
            if self.diversity_reranking_enabled:
                logger.info("Applying diversity re-ranking (MMR)")
                selected_docs, selected_scores = self._apply_mmr_reranking(
                    query, documents, scores
                )
            else:
                # Standard re-ranking: sort by score and select top-k
                doc_score_pairs = list(zip(documents, scores))
                doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
                top_docs = doc_score_pairs[:self.top_k]
                selected_docs = [doc for doc, _ in top_docs]
                selected_scores = [score for _, score in top_docs]
            
            logger.info(
                f"Re-ranking complete. Top {len(selected_docs)} scores: "
                f"{[f'{score:.4f}' for score in selected_scores]}"
            )
            
            if return_scores:
                return list(zip(selected_docs, selected_scores))
            else:
                return selected_docs
            
        except Exception as e:
            logger.error(f"Re-ranking failed: {str(e)}")
            logger.warning("Falling back to original document order")
            
            # Fallback: return original documents (limited to top_k)
            limited_docs = documents[:self.top_k]
            if return_scores:
                return [(doc, 0.0) for doc in limited_docs]
            return limited_docs
    
    def _apply_contextual_boost(
        self,
        documents: List[Document],
        scores: List[float],
        conversation_history: List[Dict[str, str]],
        current_query: str
    ) -> List[float]:
        """
        Apply contextual boosting to document scores based on conversation history.
        
        This method boosts relevance scores for documents that are related to topics
        discussed in recent conversation turns. This improves multi-turn conversation
        coherence by prioritizing contextually relevant information.
        
        Strategy:
        1. Extract key topics from conversation history (recent queries and responses)
        2. For each document, check if it contains these topics
        3. Boost scores for documents that match recent topics
        4. Apply recency weighting (more recent topics get higher boost)
        
        Args:
            documents: List of documents being re-ranked
            scores: Original relevance scores from cross-encoder
            conversation_history: List of conversation turns
            current_query: Current user query
            
        Returns:
            Adjusted scores with contextual boosting applied
        """
        if not conversation_history:
            logger.debug("No conversation history, skipping contextual boost")
            return scores
        
        logger.info(
            f"Applying contextual boost based on {len(conversation_history)} "
            f"conversation turns"
        )
        
        # Extract key topics from conversation history
        context_topics = self._extract_context_topics(conversation_history)
        
        if not context_topics:
            logger.debug("No context topics extracted, skipping boost")
            return scores
        
        logger.debug(f"Context topics: {context_topics}")
        
        # Apply boosting to each document
        boosted_scores = []
        for doc, score in zip(documents, scores):
            boost = self._calculate_context_boost(
                doc, context_topics, current_query
            )
            
            # Apply boost as a percentage increase
            boosted_score = score * (1.0 + boost)
            boosted_scores.append(boosted_score)
            
            if boost > 0:
                logger.debug(
                    f"Document boosted: original={score:.4f}, "
                    f"boost={boost:.4f}, final={boosted_score:.4f}"
                )
        
        return boosted_scores
    
    def _extract_context_topics(
        self,
        conversation_history: List[Dict[str, str]]
    ) -> Dict[str, float]:
        """
        Extract key topics from conversation history with recency weighting.
        
        Topics are extracted from both queries and responses, with more recent
        turns receiving higher weights. This ensures the system prioritizes
        the most recent context.
        
        Args:
            conversation_history: List of conversation turns
            
        Returns:
            Dictionary mapping topics to their weighted importance scores
        """
        topics = Counter()
        
        # Process conversation history in reverse (most recent first)
        for idx, turn in enumerate(reversed(conversation_history)):
            # Recency weight: most recent turn gets weight 1.0, older turns decay
            recency_weight = 1.0 / (idx + 1)
            
            # Extract topics from query
            query_topics = self._extract_topics_from_text(turn.get("query", ""))
            for topic in query_topics:
                topics[topic] += recency_weight
            
            # Extract topics from response (with lower weight)
            response_topics = self._extract_topics_from_text(
                turn.get("response", "")[:500]  # Limit response length
            )
            for topic in response_topics:
                topics[topic] += recency_weight * 0.5  # Response topics weighted less
        
        # Normalize weights
        if topics:
            max_weight = max(topics.values())
            topics = {
                topic: weight / max_weight
                for topic, weight in topics.items()
            }
        
        return dict(topics)
    
    def _extract_topics_from_text(self, text: str) -> List[str]:
        """
        Extract key topics (important terms) from text.
        
        Focuses on agricultural domain terms, disease names, scheme names,
        and other important keywords.
        
        Args:
            text: Text to extract topics from
            
        Returns:
            List of extracted topics (lowercase)
        """
        if not text:
            return []
        
        # Convert to lowercase for matching
        text_lower = text.lower()
        
        # Agricultural domain keywords to extract
        # These are common disease names, pests, schemes, and agricultural terms
        domain_keywords = [
            # Diseases
            "canker", "citrus canker", "greening", "hlb", "huanglongbing",
            "tristeza", "ctv", "melanose", "scab", "anthracnose",
            "phytophthora", "root rot", "gummosis", "citrus psyllid",
            "aphid", "mite", "scale", "whitefly", "leafminer",
            
            # Schemes and financial terms
            "scheme", "subsidy", "pmksy", "pradhan mantri", "krishi",
            "yojana", "assistance", "loan", "credit", "insurance",
            "pmfby", "fasal bima", "kisan", "rkvy", "horticulture",
            "mission", "grant", "support", "benefit", "eligibility",
            
            # General agricultural terms
            "citrus", "orange", "lemon", "lime", "mandarin",
            "orchard", "plantation", "crop", "yield", "harvest",
            "pesticide", "fungicide", "spray", "treatment", "control",
            "management", "prevention", "disease", "pest", "farmer"
        ]
        
        # Extract matching keywords
        topics = []
        for keyword in domain_keywords:
            if keyword in text_lower:
                topics.append(keyword)
        
        # Also extract capitalized words (likely proper nouns/important terms)
        # This catches scheme names and specific disease names
        words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
        topics.extend([word.lower() for word in words if len(word) > 3])
        
        # Remove duplicates while preserving order
        seen = set()
        unique_topics = []
        for topic in topics:
            if topic not in seen:
                seen.add(topic)
                unique_topics.append(topic)
        
        return unique_topics
    
    def _calculate_context_boost(
        self,
        document: Document,
        context_topics: Dict[str, float],
        current_query: str
    ) -> float:
        """
        Calculate contextual boost for a document based on topic overlap.
        
        Documents that contain topics from recent conversation history receive
        a boost. The boost is proportional to:
        1. Number of matching topics
        2. Importance weight of matching topics
        3. Whether topics appear in current query (disambiguation)
        
        Args:
            document: Document to calculate boost for
            context_topics: Dictionary of topics with importance weights
            current_query: Current user query
            
        Returns:
            Boost factor (0.0 to context_boost_factor)
        """
        if not context_topics:
            return 0.0
        
        doc_text = document.page_content.lower()
        query_lower = current_query.lower()
        
        # Calculate topic overlap
        matching_topics = []
        total_weight = 0.0
        
        for topic, weight in context_topics.items():
            if topic in doc_text:
                matching_topics.append(topic)
                
                # Extra boost if topic also appears in current query
                # This helps disambiguate queries like "tell me more about that"
                if topic in query_lower:
                    total_weight += weight * 1.5  # 50% extra boost
                else:
                    total_weight += weight
        
        if not matching_topics:
            return 0.0
        
        # Calculate boost as percentage of max boost factor
        # Normalize by number of context topics to avoid over-boosting
        boost = (total_weight / len(context_topics)) * self.context_boost_factor
        
        # Cap boost at configured maximum
        boost = min(boost, self.context_boost_factor)
        
        logger.debug(
            f"Context boost: {boost:.4f} (matched topics: {matching_topics})"
        )
        
        return boost
    
    def _apply_mmr_reranking(
        self,
        query: str,
        documents: List[Document],
        relevance_scores: List[float]
    ) -> Tuple[List[Document], List[float]]:
        """
        Apply Maximal Marginal Relevance (MMR) algorithm for diversity re-ranking.
        
        MMR balances relevance and diversity by iteratively selecting documents that:
        1. Have high relevance to the query
        2. Are dissimilar to already selected documents
        
        This ensures results cover different aspects of the query and reduces redundancy.
        
        Algorithm:
        1. Start with empty selected set
        2. For each iteration:
           a. Calculate MMR score for each remaining document:
              MMR = λ * relevance - (1-λ) * max_similarity_to_selected
           b. Select document with highest MMR score
           c. Add to selected set
        3. Repeat until top_k documents selected
        
        Args:
            query: The search query
            documents: List of candidate documents
            relevance_scores: Relevance scores from cross-encoder
            
        Returns:
            Tuple of (selected_documents, selected_scores)
        """
        try:
            if len(documents) <= self.top_k:
                return documents, relevance_scores
            
            logger.info(
                f"Applying MMR with λ={self.relevance_weight} "
                f"(relevance: {self.relevance_weight*100:.0f}%, "
                f"diversity: {self.diversity_weight*100:.0f}%)"
            )
            
            # Normalize relevance scores to [0, 1]
            normalized_scores = self._normalize_scores(relevance_scores)
            
            # Calculate document embeddings for similarity computation
            doc_embeddings = self._get_document_embeddings(documents)
            
            # Track selected and remaining documents
            selected_indices = []
            remaining_indices = list(range(len(documents)))
            selected_docs = []
            selected_scores = []
            
            # Iteratively select documents using MMR
            for iteration in range(self.top_k):
                if not remaining_indices:
                    break
                
                mmr_scores = []
                
                for idx in remaining_indices:
                    # Relevance component
                    relevance = normalized_scores[idx]
                    
                    # Diversity component: max similarity to already selected documents
                    if selected_indices:
                        similarities = [
                            self._cosine_similarity(
                                doc_embeddings[idx],
                                doc_embeddings[selected_idx]
                            )
                            for selected_idx in selected_indices
                        ]
                        max_similarity = max(similarities)
                        
                        # Penalize documents from same source
                        source_penalty = self._calculate_source_penalty(
                            documents[idx],
                            [documents[i] for i in selected_indices]
                        )
                        max_similarity += source_penalty
                    else:
                        max_similarity = 0.0
                    
                    # MMR score: balance relevance and diversity
                    mmr_score = (
                        self.relevance_weight * relevance -
                        self.diversity_weight * max_similarity
                    )
                    
                    mmr_scores.append((idx, mmr_score))
                
                # Select document with highest MMR score
                best_idx, best_mmr = max(mmr_scores, key=lambda x: x[1])
                
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)
                selected_docs.append(documents[best_idx])
                selected_scores.append(relevance_scores[best_idx])
                
                logger.debug(
                    f"MMR iteration {iteration + 1}: selected doc {best_idx} "
                    f"(relevance: {normalized_scores[best_idx]:.4f}, "
                    f"MMR: {best_mmr:.4f})"
                )
            
            logger.info(
                f"MMR selection complete. Selected {len(selected_docs)} diverse documents"
            )
            
            return selected_docs, selected_scores
            
        except Exception as e:
            logger.error(f"MMR re-ranking failed: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            # Fallback: return top documents by relevance
            sorted_pairs = sorted(
                zip(documents, relevance_scores),
                key=lambda x: x[1],
                reverse=True
            )
            top_docs = [doc for doc, _ in sorted_pairs[:self.top_k]]
            top_scores = [score for _, score in sorted_pairs[:self.top_k]]
            return top_docs, top_scores
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to [0, 1] range using min-max normalization.
        
        Args:
            scores: List of scores to normalize
            
        Returns:
            Normalized scores in [0, 1] range
        """
        if not scores:
            return []
        
        scores_array = np.array(scores)
        min_score = float(np.min(scores_array))
        max_score = float(np.max(scores_array))
        
        if max_score == min_score:
            # All scores are the same
            return [1.0] * len(scores)
        
        normalized = [
            float((score - min_score) / (max_score - min_score))
            for score in scores
        ]
        
        return normalized
    
    def _get_document_embeddings(self, documents: List[Document]) -> List[np.ndarray]:
        """
        Get simple embeddings for documents for similarity computation.
        
        Uses a simple TF-IDF-like approach for efficiency.
        For production, consider using the same embedding model as the vector store.
        
        Args:
            documents: List of documents
            
        Returns:
            List of document embedding vectors
        """
        # Simple word-based embeddings for efficiency
        # In production, you might want to use the actual embedding model
        
        embeddings = []
        
        for doc in documents:
            # Tokenize and create simple word frequency vector
            words = doc.page_content.lower().split()
            word_freq = Counter(words)
            
            # Create a simple embedding (this is a simplified approach)
            # In production, use proper embeddings
            embedding = np.array([
                word_freq.get(word, 0)
                for word in sorted(set(sum([d.page_content.lower().split() for d in documents], [])))
            ], dtype=float)
            
            # Normalize
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            embeddings.append(embedding)
        
        return embeddings
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity in [0, 1] range
        """
        try:
            # Ensure vectors have same length
            if len(vec1) != len(vec2):
                # Pad shorter vector with zeros
                max_len = max(len(vec1), len(vec2))
                vec1 = np.pad(vec1, (0, max_len - len(vec1)))
                vec2 = np.pad(vec2, (0, max_len - len(vec2)))
            
            dot_product = float(np.dot(vec1, vec2))
            norm1 = float(np.linalg.norm(vec1))
            norm2 = float(np.linalg.norm(vec2))
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            
            # Ensure result is in [0, 1] range
            return float(max(0.0, min(1.0, similarity)))
        except Exception as e:
            logger.error(f"Error calculating cosine similarity: {str(e)}")
            return 0.0
    
    def _calculate_source_penalty(
        self,
        candidate_doc: Document,
        selected_docs: List[Document]
    ) -> float:
        """
        Calculate penalty for documents from the same source.
        
        This helps ensure diversity across different source documents,
        preventing all results from coming from the same page or document.
        
        Args:
            candidate_doc: Document being considered
            selected_docs: Already selected documents
            
        Returns:
            Penalty score (0.0 to 0.3)
        """
        if not selected_docs:
            return 0.0
        
        candidate_source = candidate_doc.metadata.get("source", "")
        candidate_page = candidate_doc.metadata.get("page", -1)
        
        # Check if any selected document is from same source
        same_source_count = 0
        same_page_count = 0
        
        for selected_doc in selected_docs:
            selected_source = selected_doc.metadata.get("source", "")
            selected_page = selected_doc.metadata.get("page", -1)
            
            if candidate_source == selected_source:
                same_source_count += 1
                
                if candidate_page == selected_page:
                    same_page_count += 1
        
        # Apply penalties
        penalty = 0.0
        
        # Penalty for same source (0.1 per document)
        if same_source_count > 0:
            penalty += min(0.2, same_source_count * 0.1)
        
        # Additional penalty for same page (0.2)
        if same_page_count > 0:
            penalty += 0.2
        
        return min(0.3, penalty)  # Cap at 0.3
    
    def rerank_with_threshold(
        self,
        query: str,
        documents: List[Document],
        score_threshold: float = 0.0
    ) -> List[Tuple[Document, float]]:
        """
        Re-rank documents and filter by score threshold.
        
        Args:
            query: The search query
            documents: List of candidate documents to re-rank
            score_threshold: Minimum score threshold (default: 0.0)
            
        Returns:
            List of (document, score) tuples above threshold, up to top_k
        """
        if not self.enabled:
            logger.info("Re-ranking disabled, returning original documents")
            limited_docs = documents[:self.top_k]
            return [(doc, 0.0) for doc in limited_docs]
        
        # Get re-ranked documents with scores
        reranked_docs = self.rerank(query, documents, return_scores=True)
        
        # Filter by threshold
        filtered_docs = [
            (doc, score) for doc, score in reranked_docs
            if score >= score_threshold
        ]
        
        if not filtered_docs:
            logger.warning(
                f"No documents above score threshold ({score_threshold}). "
                f"Returning top document anyway."
            )
            # Return at least one document if available
            if reranked_docs:
                return [reranked_docs[0]]
        
        logger.info(
            f"Filtered to {len(filtered_docs)} documents above threshold "
            f"({score_threshold})"
        )
        
        return filtered_docs
    
    def get_info(self) -> dict:
        """
        Get re-ranker configuration information.
        
        Returns:
            Dictionary with re-ranker settings
        """
        return {
            "enabled": self.enabled,
            "model_name": self.model_name,
            "top_k": self.top_k,
            "model_loaded": self.model is not None,
            "contextual_reranking_enabled": self.contextual_reranking_enabled,
            "context_boost_factor": self.context_boost_factor,
            "diversity_reranking_enabled": self.diversity_reranking_enabled,
            "relevance_weight": self.relevance_weight,
            "diversity_weight": self.diversity_weight
        }
