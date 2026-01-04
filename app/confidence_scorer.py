"""
Confidence Scoring for Retrieved Documents
Calculates confidence scores based on similarity, re-ranking, and source authority.
Enhancement: Transparency in answer quality
"""

import logging
from typing import List, Tuple, Dict, Any
from langchain_core.documents import Document
import numpy as np

logger = logging.getLogger(__name__)


class ConfidenceScorer:
    """
    Calculates confidence scores for retrieved documents and answers.
    
    Confidence is calculated based on multiple factors:
    1. Similarity scores from vector search
    2. Re-ranking scores from cross-encoder
    3. Source authority (official documents vs general sources)
    4. Number of supporting documents
    5. Consistency across sources
    
    Confidence thresholds:
    - High confidence (>= 0.7): Strong evidence from multiple authoritative sources
    - Medium confidence (0.5 - 0.7): Moderate evidence, may need verification
    - Low confidence (< 0.5): Weak evidence, add disclaimer
    """
    
    def __init__(
        self,
        low_confidence_threshold: float = 0.5,
        high_confidence_threshold: float = 0.7,
        out_of_scope_threshold: float = 0.3
    ):
        """
        Initialize confidence scorer.
        
        Args:
            low_confidence_threshold: Threshold below which to add disclaimer (default: 0.5)
            high_confidence_threshold: Threshold above which confidence is high (default: 0.7)
            out_of_scope_threshold: Threshold below which query is considered out-of-scope (default: 0.3)
        """
        self.low_confidence_threshold = low_confidence_threshold
        self.high_confidence_threshold = high_confidence_threshold
        self.out_of_scope_threshold = out_of_scope_threshold
        
        logger.info(
            f"ConfidenceScorer initialized (low: {low_confidence_threshold}, "
            f"high: {high_confidence_threshold}, out-of-scope: {out_of_scope_threshold})"
        )
    
    def calculate_confidence(
        self,
        documents: List[Document],
        scores: List[float],
        intent: str = "unknown"
    ) -> Tuple[float, List[Dict[str, Any]], bool, str]:
        """
        Calculate overall confidence score for retrieved documents.
        
        Args:
            documents: Retrieved documents
            scores: Relevance scores for documents (from re-ranking or similarity search)
            intent: Query intent (disease, scheme, hybrid)
            
        Returns:
            Tuple of (confidence_score, source_info, is_out_of_scope, out_of_scope_reason)
            - confidence_score: Overall confidence (0.0 to 1.0)
            - source_info: List of source dictionaries with document, page, and score
            - is_out_of_scope: Boolean indicating if query is out-of-scope
            - out_of_scope_reason: Explanation of why query is out-of-scope (empty if in-scope)
        """
        if not documents or not scores:
            logger.warning("No documents or scores provided for confidence calculation")
            return 0.0, [], True, "No relevant documents found in knowledge base"
        
        try:
            # Normalize scores to [0, 1] range
            normalized_scores = self._normalize_scores(scores)
            
            # Calculate component scores
            avg_relevance = self._calculate_average_relevance(normalized_scores)
            source_authority = self._calculate_source_authority(documents)
            document_count_factor = self._calculate_document_count_factor(len(documents))
            source_diversity = self._calculate_source_diversity(documents)
            
            # Weighted combination of factors
            confidence = (
                0.40 * avg_relevance +           # 40% weight on relevance
                0.25 * source_authority +        # 25% weight on source authority
                0.20 * document_count_factor +   # 20% weight on document count
                0.15 * source_diversity          # 15% weight on source diversity
            )
            
            # Ensure confidence is in [0, 1] range
            confidence = max(0.0, min(1.0, confidence))
            
            # Check if query is out-of-scope
            is_out_of_scope, out_of_scope_reason = self._check_out_of_scope(
                confidence, normalized_scores, documents
            )
            
            # Extract source information
            source_info = self._extract_source_info(documents, normalized_scores)
            
            logger.info(
                f"Confidence calculated: {confidence:.3f} "
                f"(relevance: {avg_relevance:.3f}, authority: {source_authority:.3f}, "
                f"count: {document_count_factor:.3f}, diversity: {source_diversity:.3f}, "
                f"out-of-scope: {is_out_of_scope})"
            )
            
            return confidence, source_info, is_out_of_scope, out_of_scope_reason
            
        except Exception as e:
            logger.error(f"Error calculating confidence: {str(e)}")
            return 0.5, [], False, ""  # Return medium confidence on error
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to [0, 1] range.
        
        Args:
            scores: Raw scores
            
        Returns:
            Normalized scores
        """
        if not scores:
            return []
        
        scores_array = np.array(scores)
        min_score = float(np.min(scores_array))
        max_score = float(np.max(scores_array))
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        normalized = [
            float((score - min_score) / (max_score - min_score))
            for score in scores
        ]
        
        return normalized
    
    def _calculate_average_relevance(self, normalized_scores: List[float]) -> float:
        """
        Calculate average relevance from normalized scores.
        
        Higher average indicates stronger relevance to query.
        
        Args:
            normalized_scores: Normalized relevance scores
            
        Returns:
            Average relevance score (0.0 to 1.0)
        """
        if not normalized_scores:
            return 0.0
        
        # Weight top documents more heavily
        weights = [1.0 / (i + 1) for i in range(len(normalized_scores))]
        total_weight = sum(weights)
        
        weighted_avg = sum(
            score * weight
            for score, weight in zip(normalized_scores, weights)
        ) / total_weight
        
        return weighted_avg
    
    def _calculate_source_authority(self, documents: List[Document]) -> float:
        """
        Calculate source authority score based on document sources.
        
        Official documents (PDFs from knowledge base) have higher authority
        than general web sources.
        
        Args:
            documents: Retrieved documents
            
        Returns:
            Source authority score (0.0 to 1.0)
        """
        if not documents:
            return 0.0
        
        authority_scores = []
        
        for doc in documents:
            source = doc.metadata.get("source", "").lower()
            
            # Assign authority based on source type
            if "citrusplantpestsanddiseases" in source or "disease" in source:
                # Official disease documentation
                authority = 1.0
            elif "governmentschemes" in source or "scheme" in source:
                # Official government schemes documentation
                authority = 1.0
            elif ".pdf" in source:
                # PDF documents (generally authoritative)
                authority = 0.9
            elif "official" in source or "gov" in source:
                # Government or official sources
                authority = 0.85
            else:
                # Other sources
                authority = 0.7
            
            authority_scores.append(authority)
        
        # Return average authority
        return sum(authority_scores) / len(authority_scores)
    
    def _calculate_document_count_factor(self, count: int) -> float:
        """
        Calculate confidence factor based on number of supporting documents.
        
        More documents generally indicate higher confidence, but with diminishing returns.
        
        Args:
            count: Number of documents
            
        Returns:
            Document count factor (0.0 to 1.0)
        """
        if count == 0:
            return 0.0
        elif count == 1:
            return 0.5  # Single document = medium confidence
        elif count == 2:
            return 0.7
        elif count == 3:
            return 0.85
        else:
            return 1.0  # 4+ documents = high confidence
    
    def _calculate_source_diversity(self, documents: List[Document]) -> float:
        """
        Calculate diversity of sources.
        
        Multiple different sources increase confidence that information is consistent.
        
        Args:
            documents: Retrieved documents
            
        Returns:
            Source diversity score (0.0 to 1.0)
        """
        if not documents:
            return 0.0
        
        # Count unique sources
        sources = set()
        pages = set()
        
        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", -1)
            sources.add(source)
            pages.add((source, page))
        
        # Calculate diversity
        unique_sources = len(sources)
        unique_pages = len(pages)
        total_docs = len(documents)
        
        # Diversity is higher when we have multiple sources and pages
        if total_docs == 1:
            return 0.5
        
        source_diversity = min(1.0, unique_sources / max(2, total_docs * 0.5))
        page_diversity = min(1.0, unique_pages / total_docs)
        
        # Combine source and page diversity
        diversity = (source_diversity + page_diversity) / 2
        
        return diversity
    
    def _extract_source_info(
        self,
        documents: List[Document],
        scores: List[float]
    ) -> List[Dict[str, Any]]:
        """
        Extract source information from documents.
        
        Args:
            documents: Retrieved documents
            scores: Normalized scores
            
        Returns:
            List of source dictionaries
        """
        source_info = []
        
        for doc, score in zip(documents, scores):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "N/A")
            
            source_info.append({
                "document": source,
                "page": page,
                "score": round(score, 3)
            })
        
        return source_info
    
    def _check_out_of_scope(
        self,
        confidence: float,
        normalized_scores: List[float],
        documents: List[Document]
    ) -> Tuple[bool, str]:
        """
        Check if query is out-of-scope based on confidence and document scores.
        
        A query is considered out-of-scope if:
        1. Overall confidence is below the out-of-scope threshold
        2. All retrieved documents have very low relevance scores
        3. No documents from authoritative sources were found
        
        Args:
            confidence: Overall confidence score
            normalized_scores: Normalized relevance scores
            documents: Retrieved documents
            
        Returns:
            Tuple of (is_out_of_scope, reason)
        """
        # Check if confidence is below out-of-scope threshold
        if confidence < self.out_of_scope_threshold:
            # Determine the specific reason
            if not documents:
                reason = "No relevant documents found in knowledge base"
            elif max(normalized_scores) < 0.3:
                reason = (
                    "All retrieved documents have very low relevance scores, "
                    "suggesting the query topic is outside the knowledge base scope"
                )
            else:
                reason = (
                    f"Low confidence score ({confidence:.2f}) indicates the query "
                    "may be outside the knowledge base scope or too vague"
                )
            
            logger.info(f"Query marked as out-of-scope: {reason}")
            return True, reason
        
        # Query is in-scope
        return False, ""
    
    def add_confidence_disclaimer(
        self,
        answer: str,
        confidence: float
    ) -> str:
        """
        Add disclaimer to answer if confidence is low.
        
        Args:
            answer: Original answer text
            confidence: Confidence score
            
        Returns:
            Answer with disclaimer if needed
        """
        if confidence < self.low_confidence_threshold:
            disclaimer = (
                "\n\n⚠️ Note: This answer has lower confidence. "
                "Please verify this information with local agricultural experts "
                "or extension services for your specific situation."
            )
            return answer + disclaimer
        
        return answer
    
    def get_confidence_level(self, confidence: float) -> str:
        """
        Get confidence level description.
        
        Args:
            confidence: Confidence score
            
        Returns:
            Confidence level string
        """
        if confidence >= self.high_confidence_threshold:
            return "high"
        elif confidence >= self.low_confidence_threshold:
            return "medium"
        else:
            return "low"
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get confidence scorer configuration.
        
        Returns:
            Configuration dictionary
        """
        return {
            "low_confidence_threshold": self.low_confidence_threshold,
            "high_confidence_threshold": self.high_confidence_threshold,
            "out_of_scope_threshold": self.out_of_scope_threshold
        }
