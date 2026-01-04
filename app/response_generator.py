"""
Response Generator
Synthesizes retrieved context into farmer-friendly answers using Gemini.
Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6
Enhancement: Rich source attribution with page numbers and confidence scores
"""

import logging
import re
import os
from typing import List, Optional, Dict, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from app.source_citation_formatter import SourceCitationFormatter, SourceInfo

logger = logging.getLogger(__name__)


class ResponseGenerator:
    """
    Generates farmer-friendly responses from retrieved context using Gemini LLM.
    
    Implements response generation with:
    - Gemini 1.5 Pro for complex reasoning and synthesis (Requirement 5.1)
    - Farmer-friendly language avoiding jargon (Requirement 5.2)
    - Specific, actionable recommendations (Requirement 5.3)
    - Source citations with document names (Requirement 5.4)
    - Structured formatting with numbered steps/bullets (Requirement 5.5)
    - Multi-source information synthesis (Requirement 5.6)
    
    Requirements:
    - 5.1: Generate response using LLM with retrieved context
    - 5.2: Format in farmer-friendly language
    - 5.3: Include specific, actionable recommendations
    - 5.4: Cite sources with document names
    - 5.5: Structure with numbered steps or bullet points
    - 5.6: Synthesize information from multiple sources
    """
    
    def __init__(
        self,
        llm: ChatGoogleGenerativeAI,
        citation_formatter: Optional[SourceCitationFormatter] = None,
        include_citations: Optional[bool] = None
    ):
        """
        Initialize the response generator.
        
        Args:
            llm: Google Gemini LLM instance (should be Gemini 1.5 Pro or 2.5 Pro)
            citation_formatter: Optional SourceCitationFormatter for formatting citations
            include_citations: Whether to include citations (overrides env var if provided)
        """
        self.llm = llm
        self.prompt = self._create_prompt()
        
        # Initialize citation formatter
        if citation_formatter is None:
            self.citation_formatter = SourceCitationFormatter.from_env()
        else:
            self.citation_formatter = citation_formatter
        
        # Check if citations should be included
        if include_citations is not None:
            self.include_citations = include_citations
        else:
            self.include_citations = os.getenv("INCLUDE_CITATIONS", "true").lower() == "true"
        
        logger.info(
            f"ResponseGenerator initialized with Gemini LLM, "
            f"citations={'enabled' if self.include_citations else 'disabled'}"
        )
    
    def generate(
        self,
        query: str,
        intent: str,
        disease_context: Optional[List[str]] = None,
        scheme_context: Optional[List[str]] = None,
        conversation_context: str = "",
        disease_sources: Optional[List[Dict[str, Any]]] = None,
        scheme_sources: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        Generate farmer-friendly response from retrieved context with conversation history.
        
        Implements Requirements 5.1-5.6:
        - Uses LLM with retrieved context (5.1)
        - Formats in farmer-friendly language (5.2)
        - Includes actionable recommendations (5.3)
        - Cites sources (5.4)
        - Structures with numbered steps/bullets (5.5)
        - Synthesizes multi-source information (5.6)
        - Supports multi-turn conversations with context
        
        Enhancement: Rich source attribution with page numbers and confidence scores
        
        Args:
            query: The farmer's original question
            intent: Classified intent (disease, scheme, or hybrid)
            disease_context: Retrieved chunks from disease knowledge base
            scheme_context: Retrieved chunks from scheme knowledge base
            conversation_context: Previous conversation history (formatted string)
            disease_sources: Source information for disease context (with confidence scores)
            scheme_sources: Source information for scheme context (with confidence scores)
            
        Returns:
            Generated response string with recommendations and enhanced citations
            
        Raises:
            Exception: If response generation fails
        """
        try:
            logger.info(f"Generating response for query: '{query[:100]}...'")
            logger.info(f"Intent: {intent}")
            logger.info(
                f"Context: {len(disease_context or [])} disease chunks, "
                f"{len(scheme_context or [])} scheme chunks"
            )
            
            if conversation_context:
                logger.info(f"Using conversation context ({len(conversation_context)} chars)")
            
            # Prepare context strings
            disease_context_str = self._format_context(
                disease_context or [],
                "Disease"
            )
            scheme_context_str = self._format_context(
                scheme_context or [],
                "Scheme"
            )
            
            # Check if we have any context
            if not disease_context_str and not scheme_context_str:
                return self._generate_no_context_response(query)
            
            # Create the chain and invoke
            chain = self.prompt | self.llm
            
            response = chain.invoke({
                "query": query,
                "intent": intent,
                "disease_context": disease_context_str,
                "scheme_context": scheme_context_str,
                "conversation_context": conversation_context
            })
            
            # Extract content from response
            answer = response.content if hasattr(response, 'content') else str(response)
            
            # Add enhanced source citations if enabled
            if self.include_citations:
                answer_with_citations = self._add_enhanced_citations(
                    answer=answer,
                    intent=intent,
                    disease_sources=disease_sources or [],
                    scheme_sources=scheme_sources or []
                )
            else:
                answer_with_citations = answer
            
            logger.info(
                f"Response generated successfully ({len(answer_with_citations)} characters)"
            )
            
            return answer_with_citations
            
        except Exception as e:
            logger.error(f"Response generation failed: {str(e)}")
            raise Exception(f"Failed to generate response: {str(e)}")
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Create response generation prompt template.
        
        Implements Requirements 5.2-5.6 through prompt engineering:
        - Instructs for farmer-friendly language (5.2)
        - Requests actionable recommendations (5.3)
        - Requests source citations (5.4)
        - Requests structured formatting (5.5)
        - Requests multi-source synthesis (5.6)
        
        Returns:
            ChatPromptTemplate configured for farmer-friendly responses
        """
        template = """You are an expert agricultural advisor helping farmers with citrus cultivation. Your goal is to provide clear, practical advice that farmers can immediately understand and apply.

CONVERSATION HISTORY:
{conversation_context}

FARMER'S CURRENT QUESTION:
{query}

QUERY TYPE: {intent}

INFORMATION FROM CITRUS DISEASE KNOWLEDGE BASE:
{disease_context}

INFORMATION FROM GOVERNMENT SCHEMES KNOWLEDGE BASE:
{scheme_context}

INSTRUCTIONS FOR YOUR RESPONSE:

1. CONVERSATION AWARENESS:
   - If there is conversation history above, use it to understand context and provide relevant follow-up answers
   - Reference previous topics when appropriate (e.g., "As we discussed earlier...")
   - If the farmer asks a follow-up question, connect it to the previous conversation
   - Maintain continuity in your advice across multiple turns

2. LANGUAGE & TONE:
   - Use simple, clear language that any farmer can understand
   - Avoid technical jargon unless absolutely necessary (if you must use technical terms, explain them)
   - Be direct and practical
   - Show empathy and understanding of farmer challenges

3. STRUCTURE YOUR ANSWER:
   - Start with a direct answer to the question
   - Use numbered steps (1, 2, 3...) for sequential actions
   - Use bullet points (•) for lists of options or considerations
   - Keep paragraphs short and focused

4. CONTENT REQUIREMENTS:
   - Provide SPECIFIC, ACTIONABLE recommendations (not vague advice)
   - Include practical steps the farmer can take immediately
   - Mention any important warnings or precautions
   - If discussing costs, be specific about amounts when available

5. FOR DISEASE QUERIES:
   - Explain symptoms clearly
   - Provide step-by-step treatment or prevention methods
   - Mention timing (when to apply treatments)
   - Include any safety precautions

6. FOR SCHEME QUERIES:
   - Explain eligibility criteria clearly
   - List required documents or steps to apply
   - Mention subsidy amounts or benefits
   - Provide contact information if available

7. FOR HYBRID QUERIES (disease + scheme):
   - First address the disease management aspect
   - Then explain relevant financial support available
   - Show how schemes can help with disease management costs

8. SOURCE CITATIONS:
   - The information comes from official documents
   - You don't need to cite sources in every sentence
   - The system will add source references at the end

9. IF INFORMATION IS INCOMPLETE:
   - Provide what information is available
   - Suggest the farmer contact local agricultural extension officers for additional details
   - Don't make up information not in the provided context

Remember: Farmers need practical, actionable advice they can implement immediately. Be their trusted advisor and maintain conversation continuity.

YOUR RESPONSE:"""

        return ChatPromptTemplate.from_template(template)
    
    def _format_context(self, context_chunks: List[str], context_type: str) -> str:
        """
        Format context chunks for inclusion in prompt.
        
        Args:
            context_chunks: List of retrieved text chunks
            context_type: Type of context ("Disease" or "Scheme")
            
        Returns:
            Formatted context string
        """
        if not context_chunks:
            return f"No {context_type.lower()} information available."
        
        formatted_chunks = []
        for idx, chunk in enumerate(context_chunks, 1):
            formatted_chunks.append(f"[{context_type} Source {idx}]\n{chunk}")
        
        return "\n\n".join(formatted_chunks)
    
    def _generate_no_context_response(self, query: str) -> str:
        """
        Generate response when no context is available.
        
        Implements Requirement 4.5: Indicate when query is outside knowledge base scope.
        
        Args:
            query: The farmer's question
            
        Returns:
            Helpful message indicating information is not available
        """
        return (
            f"I apologize, but I don't have specific information about '{query}' "
            f"in my current knowledge base.\n\n"
            f"I recommend:\n"
            f"1. Contact your local agricultural extension office for expert guidance\n"
            f"2. Consult with nearby experienced citrus farmers\n"
            f"3. Visit your state's agriculture department website for resources\n\n"
            f"If you have questions about common citrus diseases (like canker, greening, "
            f"or pest management) or government agricultural schemes, I'd be happy to help "
            f"with those topics."
        )
    
    def _add_enhanced_citations(
        self,
        answer: str,
        intent: str,
        disease_sources: List[Dict[str, Any]],
        scheme_sources: List[Dict[str, Any]]
    ) -> str:
        """
        Add enhanced source citations with page numbers and confidence scores.
        
        Enhancement: Rich source attribution with:
        - Page numbers from PDF metadata
        - Confidence scores (0.0-1.0)
        - Professional formatting
        - Topic-based grouping for hybrid queries
        
        Args:
            answer: Generated response text
            intent: Query intent (disease, scheme, or hybrid)
            disease_sources: Disease source information with confidence scores
            scheme_sources: Scheme source information with confidence scores
            
        Returns:
            Answer with enhanced source citations appended
        """
        # Convert source dictionaries to SourceInfo objects
        disease_source_infos = self._convert_to_source_infos(disease_sources)
        scheme_source_infos = self._convert_to_source_infos(scheme_sources)
        
        # For hybrid queries, group sources by topic
        if intent == "hybrid" and disease_source_infos and scheme_source_infos:
            logger.info("Formatting citations by topic for hybrid query")
            sources_by_topic = {
                "Disease Management Information": disease_source_infos,
                "Government Schemes Information": scheme_source_infos
            }
            citations = self.citation_formatter.format_citations_by_topic(
                sources_by_topic=sources_by_topic,
                header="Sources:"
            )
        else:
            # For single-topic queries, combine all sources
            all_sources = disease_source_infos + scheme_source_infos
            if all_sources:
                logger.info(f"Formatting {len(all_sources)} citations")
                citations = self.citation_formatter.format_multiple_citations(
                    sources=all_sources,
                    header="Sources:"
                )
            else:
                citations = ""
        
        if citations:
            return answer + citations
        else:
            return answer
    
    def _convert_to_source_infos(
        self,
        sources: List[Dict[str, Any]]
    ) -> List[SourceInfo]:
        """
        Convert source dictionaries to SourceInfo objects.
        
        Args:
            sources: List of source dictionaries from retriever
            
        Returns:
            List of SourceInfo objects
        """
        source_infos = []
        
        for source in sources:
            try:
                # Extract required fields
                document = source.get("document", "Unknown")
                page = source.get("page", 1)
                confidence = source.get("confidence", 0.5)
                
                # Extract optional fields
                relevance_score = source.get("relevance_score")
                excerpt = source.get("excerpt")
                
                # Create SourceInfo object
                source_info = SourceInfo(
                    document=document,
                    page=page,
                    confidence=confidence,
                    relevance_score=relevance_score,
                    excerpt=excerpt
                )
                
                source_infos.append(source_info)
                
            except Exception as e:
                logger.warning(f"Failed to convert source to SourceInfo: {e}")
                continue
        
        return source_infos
    
    def _add_source_citations(
        self,
        answer: str,
        disease_context: List[str],
        scheme_context: List[str]
    ) -> str:
        """
        Add source citations to the response (legacy method for backward compatibility).
        
        Implements Requirement 5.4: Cite sources with document names.
        
        Note: This is the old citation method. Use _add_enhanced_citations for
        rich citations with page numbers and confidence scores.
        
        Args:
            answer: Generated response text
            disease_context: Disease context chunks (may contain metadata)
            scheme_context: Scheme context chunks (may contain metadata)
            
        Returns:
            Answer with source citations appended
        """
        sources = []
        
        # Extract source information from context
        # Context chunks may include metadata like [Source: filename, Page: X]
        for context in disease_context:
            source_match = re.search(r'\[Source.*?:\s*([^,\]]+)', context)
            if source_match:
                source_name = source_match.group(1).strip()
                if source_name not in sources:
                    sources.append(source_name)
        
        for context in scheme_context:
            source_match = re.search(r'\[Source.*?:\s*([^,\]]+)', context)
            if source_match:
                source_name = source_match.group(1).strip()
                if source_name not in sources:
                    sources.append(source_name)
        
        # If no sources found in metadata, use default names
        if not sources:
            if disease_context:
                sources.append("Citrus Plant Pests and Diseases Guide")
            if scheme_context:
                sources.append("Government Agricultural Schemes Document")
        
        # Add source citations to answer
        if sources:
            citation_text = "\n\n---\n**Sources:**\n"
            for idx, source in enumerate(sources, 1):
                citation_text += f"{idx}. {source}\n"
            
            return answer + citation_text
        
        return answer
    
    def format_response_with_structure(self, text: str) -> str:
        """
        Ensure response has proper structure with numbered steps or bullet points.
        
        Implements Requirement 5.5: Structure responses with numbered steps or bullets.
        
        This is a helper method for post-processing if needed.
        
        Args:
            text: Response text to format
            
        Returns:
            Formatted text with proper structure
        """
        # Check if response already has numbered steps or bullets
        has_numbers = bool(re.search(r'^\d+\.', text, re.MULTILINE))
        has_bullets = bool(re.search(r'^[•\-\*]', text, re.MULTILINE))
        
        if has_numbers or has_bullets:
            # Response already has structure
            return text
        
        # If no structure, the LLM should have added it based on prompt
        # This is a fallback that shouldn't normally be needed
        logger.warning("Response lacks numbered steps or bullets - LLM may need adjustment")
        return text
