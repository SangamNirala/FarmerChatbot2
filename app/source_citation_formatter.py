"""
Source Citation Formatter
Formats source citations professionally with multiple format options.
"""

import os
import logging
from typing import List, Dict, Optional, Literal
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SourceInfo:
    """
    Information about a source document.
    
    Attributes:
        document: Document filename (e.g., "CitrusPlantPestsAndDiseases.pdf")
        page: Page number (human-readable, 1-indexed)
        confidence: Confidence score (0.0-1.0)
        relevance_score: Similarity/relevance score (0.0-1.0)
        excerpt: Optional brief excerpt from the source
    """
    document: str
    page: int
    confidence: float
    relevance_score: Optional[float] = None
    excerpt: Optional[str] = None
    
    def __post_init__(self):
        """Validate source info after initialization."""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")
        if self.relevance_score is not None and not 0.0 <= self.relevance_score <= 1.0:
            raise ValueError(f"Relevance score must be between 0.0 and 1.0, got {self.relevance_score}")


class SourceCitationFormatter:
    """
    Formats source citations in multiple professional formats.
    
    Supports:
    - Inline citations: [Source: Document.pdf, Page 23, Confidence: 0.89]
    - Footnote citations: [1] Document.pdf, p. 23 (confidence: 0.89)
    - Bibliography citations: Document.pdf, Page 23, Confidence: 89%
    """
    
    def __init__(
        self,
        citation_format: Literal["inline", "footnote", "bibliography"] = "inline",
        include_confidence: bool = True,
        include_relevance: bool = False,
        include_excerpt: bool = False,
        sort_by_confidence: bool = True
    ):
        """
        Initialize the citation formatter.
        
        Args:
            citation_format: Format style ("inline", "footnote", "bibliography")
            include_confidence: Whether to include confidence scores
            include_relevance: Whether to include relevance scores
            include_excerpt: Whether to include text excerpts
            sort_by_confidence: Whether to sort sources by confidence (highest first)
        """
        self.citation_format = citation_format
        self.include_confidence = include_confidence
        self.include_relevance = include_relevance
        self.include_excerpt = include_excerpt
        self.sort_by_confidence = sort_by_confidence
        
        logger.info(
            f"SourceCitationFormatter initialized with format='{citation_format}', "
            f"include_confidence={include_confidence}, sort_by_confidence={sort_by_confidence}"
        )
    
    def format_single_citation(
        self,
        source: SourceInfo,
        index: Optional[int] = None
    ) -> str:
        """
        Format a single source citation.
        
        Args:
            source: Source information to format
            index: Optional index for footnote format (1-based)
            
        Returns:
            Formatted citation string
        """
        # Clean document name (remove .pdf extension for cleaner display)
        doc_name = source.document
        if doc_name.endswith('.pdf'):
            doc_name = doc_name[:-4]
        
        if self.citation_format == "inline":
            return self._format_inline(source, doc_name)
        elif self.citation_format == "footnote":
            return self._format_footnote(source, doc_name, index)
        elif self.citation_format == "bibliography":
            return self._format_bibliography(source, doc_name)
        else:
            raise ValueError(f"Unknown citation format: {self.citation_format}")
    
    def _format_inline(self, source: SourceInfo, doc_name: str) -> str:
        """Format citation in inline style."""
        parts = [f"Source: {doc_name}", f"Page {source.page}"]
        
        if self.include_confidence:
            confidence_pct = int(source.confidence * 100)
            parts.append(f"Confidence: {confidence_pct}%")
        
        if self.include_relevance and source.relevance_score is not None:
            relevance_pct = int(source.relevance_score * 100)
            parts.append(f"Relevance: {relevance_pct}%")
        
        citation = f"[{', '.join(parts)}]"
        
        if self.include_excerpt and source.excerpt:
            excerpt = source.excerpt[:100] + "..." if len(source.excerpt) > 100 else source.excerpt
            citation += f"\n  Excerpt: \"{excerpt}\""
        
        return citation
    
    def _format_footnote(self, source: SourceInfo, doc_name: str, index: Optional[int]) -> str:
        """Format citation in footnote style."""
        if index is None:
            index = 1
        
        parts = [f"[{index}]", f"{doc_name}", f"p. {source.page}"]
        
        if self.include_confidence:
            confidence_pct = int(source.confidence * 100)
            parts.append(f"(confidence: {confidence_pct}%)")
        
        if self.include_relevance and source.relevance_score is not None:
            relevance_pct = int(source.relevance_score * 100)
            parts.append(f"(relevance: {relevance_pct}%)")
        
        citation = " ".join(parts)
        
        if self.include_excerpt and source.excerpt:
            excerpt = source.excerpt[:100] + "..." if len(source.excerpt) > 100 else source.excerpt
            citation += f"\n  \"{excerpt}\""
        
        return citation
    
    def _format_bibliography(self, source: SourceInfo, doc_name: str) -> str:
        """Format citation in bibliography style."""
        parts = [f"{doc_name}", f"Page {source.page}"]
        
        if self.include_confidence:
            confidence_pct = int(source.confidence * 100)
            parts.append(f"Confidence: {confidence_pct}%")
        
        if self.include_relevance and source.relevance_score is not None:
            relevance_pct = int(source.relevance_score * 100)
            parts.append(f"Relevance: {relevance_pct}%")
        
        citation = ", ".join(parts)
        
        if self.include_excerpt and source.excerpt:
            excerpt = source.excerpt[:150] + "..." if len(source.excerpt) > 150 else source.excerpt
            citation += f"\n  {excerpt}"
        
        return citation
    
    def format_multiple_citations(
        self,
        sources: List[SourceInfo],
        header: str = "Sources:"
    ) -> str:
        """
        Format multiple source citations.
        
        Args:
            sources: List of source information to format
            header: Header text for the citations section
            
        Returns:
            Formatted citations string with header
        """
        if not sources:
            return ""
        
        # Sort sources by confidence if requested
        sorted_sources = sources
        if self.sort_by_confidence:
            sorted_sources = sorted(sources, key=lambda s: s.confidence, reverse=True)
            logger.debug(f"Sorted {len(sources)} sources by confidence (highest first)")
        
        # Format each citation
        citations = []
        for idx, source in enumerate(sorted_sources, start=1):
            citation = self.format_single_citation(source, index=idx)
            citations.append(citation)
        
        # Combine with header
        if self.citation_format == "inline":
            # Inline: each citation on its own line
            result = f"\n\n{header}\n" + "\n".join(citations)
        elif self.citation_format == "footnote":
            # Footnote: numbered list
            result = f"\n\n{header}\n" + "\n".join(citations)
        elif self.citation_format == "bibliography":
            # Bibliography: formatted list
            result = f"\n\n{header}\n" + "\n\n".join(citations)
        else:
            result = f"\n\n{header}\n" + "\n".join(citations)
        
        return result
    
    def format_citations_by_topic(
        self,
        sources_by_topic: Dict[str, List[SourceInfo]],
        header: str = "Sources by Topic:"
    ) -> str:
        """
        Format citations grouped by topic.
        
        Useful for hybrid queries that cover multiple topics
        (e.g., disease management + government schemes).
        
        Args:
            sources_by_topic: Dictionary mapping topic names to source lists
            header: Header text for the citations section
            
        Returns:
            Formatted citations string grouped by topic
        """
        if not sources_by_topic:
            return ""
        
        result = f"\n\n{header}\n"
        
        for topic, sources in sources_by_topic.items():
            if not sources:
                continue
            
            result += f"\n{topic}:\n"
            
            # Sort sources by confidence if requested
            sorted_sources = sources
            if self.sort_by_confidence:
                sorted_sources = sorted(sources, key=lambda s: s.confidence, reverse=True)
            
            # Format each citation
            for idx, source in enumerate(sorted_sources, start=1):
                citation = self.format_single_citation(source, index=idx)
                # Indent citations under topic
                indented_citation = "  " + citation.replace("\n", "\n  ")
                result += indented_citation + "\n"
        
        return result
    
    @staticmethod
    def from_env() -> "SourceCitationFormatter":
        """
        Create a SourceCitationFormatter from environment variables.
        
        Environment variables:
        - CITATION_FORMAT: "inline", "footnote", or "bibliography" (default: "inline")
        - INCLUDE_CONFIDENCE: "true" or "false" (default: "true")
        - INCLUDE_RELEVANCE: "true" or "false" (default: "false")
        - INCLUDE_EXCERPT: "true" or "false" (default: "false")
        - SORT_BY_CONFIDENCE: "true" or "false" (default: "true")
        
        Returns:
            Configured SourceCitationFormatter instance
        """
        citation_format = os.getenv("CITATION_FORMAT", "inline").lower()
        if citation_format not in ["inline", "footnote", "bibliography"]:
            logger.warning(
                f"Invalid CITATION_FORMAT '{citation_format}', defaulting to 'inline'"
            )
            citation_format = "inline"
        
        include_confidence = os.getenv("INCLUDE_CONFIDENCE", "true").lower() == "true"
        include_relevance = os.getenv("INCLUDE_RELEVANCE", "false").lower() == "true"
        include_excerpt = os.getenv("INCLUDE_EXCERPT", "false").lower() == "true"
        sort_by_confidence = os.getenv("SORT_BY_CONFIDENCE", "true").lower() == "true"
        
        return SourceCitationFormatter(
            citation_format=citation_format,
            include_confidence=include_confidence,
            include_relevance=include_relevance,
            include_excerpt=include_excerpt,
            sort_by_confidence=sort_by_confidence
        )
