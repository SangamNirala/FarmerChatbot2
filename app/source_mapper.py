"""
Source Mapper
Maps which sources answered which parts of the query.
Task 33.6: Implement Source-to-Answer Mapping

Provides transparent source attribution per topic:
- For hybrid queries: identifies disease sources vs scheme sources
- For multi-part queries: maps sources to each sub-question
- Enables users to understand which sources contributed to which information
"""

import logging
from typing import List, Dict, Any, Optional
from app.api_models import SourceCitation

logger = logging.getLogger(__name__)


class SourceMapper:
    """
    Maps sources to specific parts of the query/answer.
    
    Enhancement: Transparent source attribution per topic
    Task 33.6: Source-to-Answer Mapping
    
    Provides:
    - Topic-based source grouping (disease vs scheme)
    - Multi-part query source mapping
    - Clear attribution showing which sources answered which questions
    """
    
    def __init__(self):
        """Initialize the source mapper."""
        logger.info("SourceMapper initialized")
    
    def map_sources_by_intent(
        self,
        intent: str,
        disease_sources: Optional[List[Dict[str, Any]]] = None,
        scheme_sources: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, List[SourceCitation]]:
        """
        Map sources by intent type (disease, scheme, or hybrid).
        
        For hybrid queries, this clearly separates which sources provided
        disease information vs scheme information.
        
        Args:
            intent: Query intent (disease, scheme, or hybrid)
            disease_sources: Sources from disease knowledge base
            scheme_sources: Sources from scheme knowledge base
            
        Returns:
            Dictionary mapping topic to list of SourceCitation objects
            Format: {"disease_info": [source1, source2], "scheme_info": [source3]}
        """
        source_mapping = {}
        
        try:
            # Convert disease sources to SourceCitation objects
            if disease_sources:
                disease_citations = self._convert_to_citations(disease_sources)
                if disease_citations:
                    source_mapping["disease_info"] = disease_citations
                    logger.info(f"Mapped {len(disease_citations)} disease sources")
            
            # Convert scheme sources to SourceCitation objects
            if scheme_sources:
                scheme_citations = self._convert_to_citations(scheme_sources)
                if scheme_citations:
                    source_mapping["scheme_info"] = scheme_citations
                    logger.info(f"Mapped {len(scheme_citations)} scheme sources")
            
            # For single-intent queries, use a generic key if preferred
            if intent == "disease" and "disease_info" in source_mapping:
                # Keep disease_info key for consistency
                pass
            elif intent == "scheme" and "scheme_info" in source_mapping:
                # Keep scheme_info key for consistency
                pass
            
            logger.info(
                f"Source mapping created for intent '{intent}': "
                f"{list(source_mapping.keys())}"
            )
            
        except Exception as e:
            logger.error(f"Failed to map sources by intent: {e}")
            # Return empty mapping on error
            source_mapping = {}
        
        return source_mapping
    
    def map_sources_by_topics(
        self,
        topics: List[str],
        all_sources: List[Dict[str, Any]]
    ) -> Dict[str, List[SourceCitation]]:
        """
        Map sources to specific topics in multi-part queries.
        
        For queries with multiple topics (e.g., "Tell me about canker and greening"),
        this attempts to identify which sources are most relevant to each topic.
        
        Args:
            topics: List of identified topics in the query
            all_sources: All retrieved sources with metadata
            
        Returns:
            Dictionary mapping each topic to its relevant sources
            Format: {"canker": [source1, source2], "greening": [source3]}
        """
        source_mapping = {}
        
        try:
            # Convert all sources to citations first
            all_citations = self._convert_to_citations(all_sources)
            
            if not all_citations:
                logger.warning("No citations to map to topics")
                return source_mapping
            
            # For each topic, find relevant sources
            for topic in topics:
                topic_key = topic.lower().replace(" ", "_")
                relevant_citations = []
                
                # Check each source for relevance to this topic
                for citation in all_citations:
                    # Check if topic appears in the excerpt
                    if citation.excerpt and topic.lower() in citation.excerpt.lower():
                        relevant_citations.append(citation)
                    # If no excerpt, include all sources (can't determine relevance)
                    elif not citation.excerpt:
                        relevant_citations.append(citation)
                
                if relevant_citations:
                    source_mapping[topic_key] = relevant_citations
                    logger.info(
                        f"Mapped {len(relevant_citations)} sources to topic '{topic}'"
                    )
            
            # If no topic-specific mapping was possible, create a general mapping
            if not source_mapping and all_citations:
                source_mapping["general"] = all_citations
                logger.info(
                    f"Created general mapping with {len(all_citations)} sources"
                )
            
        except Exception as e:
            logger.error(f"Failed to map sources by topics: {e}")
            # Return empty mapping on error
            source_mapping = {}
        
        return source_mapping
    
    def map_sources_for_hybrid_query(
        self,
        disease_sources: Optional[List[Dict[str, Any]]] = None,
        scheme_sources: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, List[SourceCitation]]:
        """
        Map sources for hybrid queries (disease + scheme).
        
        This is a convenience method that clearly separates disease and scheme
        sources for hybrid queries.
        
        Args:
            disease_sources: Sources from disease knowledge base
            scheme_sources: Sources from scheme knowledge base
            
        Returns:
            Dictionary with disease_info and scheme_info keys
        """
        return self.map_sources_by_intent(
            intent="hybrid",
            disease_sources=disease_sources,
            scheme_sources=scheme_sources
        )
    
    def _convert_to_citations(
        self,
        sources: List[Dict[str, Any]]
    ) -> List[SourceCitation]:
        """
        Convert source dictionaries to SourceCitation objects.
        
        Args:
            sources: List of source dictionaries from retriever
            
        Returns:
            List of SourceCitation objects
        """
        citations = []
        
        for source in sources:
            try:
                # Extract required fields with defaults
                document = source.get("document", "Unknown")
                page = source.get("page", 1)
                confidence = source.get("confidence", 0.5)
                relevance_score = source.get("relevance_score", confidence)
                excerpt = source.get("excerpt")
                
                # Create SourceCitation object
                citation = SourceCitation(
                    document=document,
                    page=page,
                    confidence=confidence,
                    relevance_score=relevance_score,
                    excerpt=excerpt
                )
                
                citations.append(citation)
                
            except Exception as e:
                logger.warning(f"Failed to convert source to SourceCitation: {e}")
                continue
        
        return citations
    
    def format_source_mapping_summary(
        self,
        source_mapping: Dict[str, List[SourceCitation]]
    ) -> str:
        """
        Format source mapping as a human-readable summary.
        
        Useful for logging or displaying source attribution to users.
        
        Args:
            source_mapping: Dictionary mapping topics to sources
            
        Returns:
            Formatted string summarizing the source mapping
        """
        if not source_mapping:
            return "No source mapping available."
        
        summary_lines = ["Source Attribution:"]
        
        for topic, citations in source_mapping.items():
            # Format topic name nicely
            topic_display = topic.replace("_", " ").title()
            summary_lines.append(f"\n{topic_display}:")
            
            for idx, citation in enumerate(citations, 1):
                summary_lines.append(
                    f"  {idx}. {citation.document}, Page {citation.page} "
                    f"(Confidence: {citation.confidence:.2f})"
                )
        
        return "\n".join(summary_lines)
    
    @staticmethod
    def create_source_mapping_dict(
        source_mapping: Dict[str, List[SourceCitation]]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Convert SourceCitation objects to dictionaries for JSON serialization.
        
        This is useful when returning source_mapping in API responses.
        
        Args:
            source_mapping: Dictionary mapping topics to SourceCitation objects
            
        Returns:
            Dictionary mapping topics to source dictionaries
        """
        result = {}
        
        for topic, citations in source_mapping.items():
            result[topic] = [citation.model_dump() for citation in citations]
        
        return result
