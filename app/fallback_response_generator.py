"""
Fallback Response Generator for Out-of-Scope Queries
Generates professional, helpful responses when queries are outside knowledge base scope.
Task 35.3: Professional handling of limitations
"""

import logging
from typing import List, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class FallbackResponse(BaseModel):
    """Result of fallback response generation."""
    response: str = Field(description="The fallback response message")
    suggested_topics: List[str] = Field(
        description="List of in-scope topics the user might be interested in"
    )
    tone: str = Field(
        description="Tone of the response (friendly, professional, helpful)"
    )


class FallbackResponseGenerator:
    """
    Generates professional fallback responses for out-of-scope queries.
    
    When a query is outside the knowledge base scope, this generator creates
    friendly, helpful responses that:
    1. Politely decline to answer the out-of-scope question
    2. Explain what topics are within scope
    3. Suggest related in-scope topics the user might find helpful
    4. Maintain a professional and supportive tone
    
    Examples:
    - "I don't have information about mango diseases, but I can help with 
       citrus diseases and government agricultural schemes."
    - "I specialize in citrus plant health and government schemes. I don't 
       have information about rice cultivation."
    """
    
    # Define in-scope topics for suggestions
    IN_SCOPE_TOPICS = [
        "citrus diseases and pests",
        "citrus plant health management",
        "government agricultural schemes",
        "agricultural subsidies for farmers",
        "citrus cultivation best practices",
        "pest control for citrus plants",
        "government support programs"
    ]
    
    def __init__(self, llm: Optional[ChatGoogleGenerativeAI] = None):
        """
        Initialize fallback response generator.
        
        Args:
            llm: Optional language model for generating contextual responses.
                 If None, uses template-based responses.
        """
        self.llm = llm
        if llm:
            self.prompt = self._create_prompt()
            logger.info("FallbackResponseGenerator initialized with LLM")
        else:
            logger.info("FallbackResponseGenerator initialized (template-based)")
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Create prompt template for LLM-based fallback generation.
        
        Returns:
            Prompt template for generating contextual fallback responses
        """
        template = """You are a helpful agricultural assistant that specializes in citrus plant health and government agricultural schemes.

A user has asked a question that is outside your knowledge base scope.

User Query: {query}
Out-of-Scope Topics: {out_of_scope_topics}

Your knowledge base covers:
1. Citrus plant diseases, pests, and health issues
2. Government agricultural schemes and subsidies for farmers in India

Generate a professional, friendly fallback response that:
1. Politely acknowledges you cannot help with the out-of-scope topic
2. Briefly explains what you CAN help with
3. Maintains a supportive and helpful tone
4. Is concise (2-3 sentences maximum)

Examples of good fallback responses:

Query: "How do I treat mango diseases?"
Response: "I don't have information about mango diseases, but I can help with citrus diseases and government agricultural schemes. If you have questions about citrus plant health or farmer assistance programs, I'd be happy to help!"

Query: "What are the best rice cultivation techniques?"
Response: "I specialize in citrus plant health and government schemes. I don't have information about rice cultivation, but I can assist with citrus disease management and agricultural subsidies."

Query: "Tell me about poultry farming"
Response: "I focus on citrus agriculture and government support programs. While I don't have information about poultry farming, I can help with citrus pest control, disease prevention, and available government schemes for farmers."

Generate a similar professional fallback response for the user's query.
"""
        
        return ChatPromptTemplate.from_template(template)
    
    def generate(
        self,
        query: str,
        out_of_scope_topics: Optional[List[str]] = None
    ) -> str:
        """
        Generate a fallback response for an out-of-scope query.
        
        Args:
            query: The original user query
            out_of_scope_topics: List of topics identified as out-of-scope
            
        Returns:
            Professional fallback response message
        """
        try:
            logger.info(f"Generating fallback response for query: {query[:100]}...")
            
            # If LLM is available, use it for contextual responses
            if self.llm:
                return self._generate_with_llm(query, out_of_scope_topics or [])
            
            # Otherwise, use template-based approach
            return self._generate_template_based(query, out_of_scope_topics or [])
            
        except Exception as e:
            logger.error(f"Error generating fallback response: {str(e)}")
            # Return a safe default fallback
            return self._get_default_fallback()
    
    def _generate_with_llm(
        self,
        query: str,
        out_of_scope_topics: List[str]
    ) -> str:
        """
        Generate fallback response using LLM for contextual adaptation.
        
        Args:
            query: User query
            out_of_scope_topics: Topics outside scope
            
        Returns:
            LLM-generated fallback response
        """
        try:
            # Format out-of-scope topics
            topics_str = ", ".join(out_of_scope_topics) if out_of_scope_topics else "unknown topics"
            
            # Invoke LLM
            chain = self.prompt | self.llm
            result = chain.invoke({
                "query": query,
                "out_of_scope_topics": topics_str
            })
            
            # Extract response text
            if hasattr(result, 'content'):
                response = result.content
            else:
                response = str(result)
            
            logger.info("Fallback response generated with LLM")
            return response.strip()
            
        except Exception as e:
            logger.error(f"Error in LLM-based generation: {str(e)}")
            return self._generate_template_based(query, out_of_scope_topics)
    
    def _generate_template_based(
        self,
        query: str,
        out_of_scope_topics: List[str]
    ) -> str:
        """
        Generate fallback response using templates.
        
        Args:
            query: User query
            out_of_scope_topics: Topics outside scope
            
        Returns:
            Template-based fallback response
        """
        # Identify the main out-of-scope topic if available
        main_topic = None
        if out_of_scope_topics:
            main_topic = out_of_scope_topics[0]
        
        # Generate response based on topic
        if main_topic:
            response = (
                f"I don't have information about {main_topic}, but I can help with "
                f"citrus diseases and government agricultural schemes. "
                f"If you have questions about citrus plant health or farmer assistance programs, "
                f"I'd be happy to help!"
            )
        else:
            response = (
                "I specialize in citrus plant health and government agricultural schemes. "
                "While I don't have information about that topic, I can assist with "
                "citrus disease management, pest control, and available government support programs."
            )
        
        logger.info("Fallback response generated with template")
        return response
    
    def _get_default_fallback(self) -> str:
        """
        Get a safe default fallback response.
        
        Returns:
            Default fallback message
        """
        return (
            "I specialize in citrus plant health and government agricultural schemes. "
            "I can help with citrus diseases, pest management, and information about "
            "government support programs for farmers. How can I assist you with these topics?"
        )
    
    def generate_with_suggestions(
        self,
        query: str,
        out_of_scope_topics: Optional[List[str]] = None,
        suggested_topics: Optional[List[str]] = None
    ) -> dict:
        """
        Generate fallback response with topic suggestions.
        
        Args:
            query: User query
            out_of_scope_topics: Topics outside scope
            suggested_topics: Specific in-scope topics to suggest
            
        Returns:
            Dictionary with response and suggestions
        """
        # Generate main fallback response
        response = self.generate(query, out_of_scope_topics)
        
        # Use provided suggestions or defaults
        suggestions = suggested_topics or self._get_default_suggestions()
        
        return {
            "response": response,
            "suggested_topics": suggestions[:3],  # Limit to top 3
            "tone": "friendly"
        }
    
    def _get_default_suggestions(self) -> List[str]:
        """
        Get default in-scope topic suggestions.
        
        Returns:
            List of suggested topics
        """
        return [
            "Citrus plant diseases and pests",
            "Government agricultural schemes",
            "Citrus disease prevention and treatment"
        ]
    
    def get_in_scope_topics(self) -> List[str]:
        """
        Get list of in-scope topics.
        
        Returns:
            List of topics covered by the knowledge base
        """
        return self.IN_SCOPE_TOPICS.copy()
    
    def format_response_with_suggestions(
        self,
        response: str,
        suggestions: List[str]
    ) -> str:
        """
        Format response with topic suggestions appended.
        
        Args:
            response: Main fallback response
            suggestions: List of suggested topics
            
        Returns:
            Formatted response with suggestions
        """
        if not suggestions:
            return response
        
        formatted = response + "\n\nYou might want to ask about:\n"
        for i, topic in enumerate(suggestions[:3], 1):
            formatted += f"{i}. {topic}\n"
        
        return formatted.strip()
