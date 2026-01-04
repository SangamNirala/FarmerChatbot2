"""
Query Decomposition Module
Detects multi-part questions using LLM and breaks them into sub-queries.
Task 18.7: Implement Query Decomposition
"""

import logging
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

logger = logging.getLogger(__name__)


class SubQuery(BaseModel):
    """Model for a sub-query."""
    query: str = Field(description="The sub-query text")
    intent: str = Field(description="The intent of the sub-query (disease, scheme, or hybrid)")


class QueryDecomposition(BaseModel):
    """Model for query decomposition result."""
    is_complex: bool = Field(description="Whether the query is complex and needs decomposition")
    reasoning: str = Field(description="Explanation of why the query is or isn't complex")
    sub_queries: List[SubQuery] = Field(
        default_factory=list,
        description="List of sub-queries if the query is complex"
    )


class QueryDecomposer:
    """
    Query decomposer that detects multi-part questions and breaks them into sub-queries.
    
    This class provides:
    - Detection of complex multi-part questions using LLM
    - Decomposition of complex queries into independent sub-queries
    - Intent classification for each sub-query
    - Configurable decomposition via environment variables
    
    Task 18.7: Implement Query Decomposition
    - Better handling of complex questions
    - Improved response quality for multi-topic queries
    
    Example:
        Input: "What causes citrus canker and what schemes help?"
        Output:
            - Sub-query 1: "What causes citrus canker?" (intent: disease)
            - Sub-query 2: "What government schemes help with citrus canker?" (intent: scheme)
    """
    
    def __init__(
        self,
        api_key: str,
        enabled: bool = True,
        model_name: str = "gemini-2.0-flash-exp",
        temperature: float = 0.0
    ):
        """
        Initialize the query decomposer.
        
        Args:
            api_key: Google Gemini API key
            enabled: Whether query decomposition is enabled (default: True)
            model_name: LLM model to use (default: gemini-2.0-flash-exp)
            temperature: Temperature for LLM (default: 0.0 for deterministic output)
        """
        self.enabled = enabled
        self.model_name = model_name
        self.temperature = temperature
        
        if not enabled:
            logger.info("QueryDecomposer initialized but disabled")
            return
        
        # Initialize LLM
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature
        )
        
        # Create prompt template
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", self._get_system_prompt()),
            ("human", "{query}")
        ])
        
        # Create output parser
        self.parser = JsonOutputParser(pydantic_object=QueryDecomposition)
        
        # Create chain
        self.chain = self.prompt | self.llm | self.parser
        
        logger.info(
            f"QueryDecomposer initialized with model={model_name}, "
            f"enabled={enabled}, temperature={temperature}"
        )
    
    def _get_system_prompt(self) -> str:
        """
        Get system prompt for query decomposition.
        
        Returns:
            System prompt string
        """
        return """You are an expert at analyzing agricultural queries and determining if they contain multiple questions.

Your task is to:
1. Analyze the query to determine if it's a complex multi-part question
2. If complex, break it down into independent sub-queries
3. Classify the intent of each sub-query as: "disease", "scheme", or "hybrid"

A query is COMPLEX if it:
- Asks multiple distinct questions (e.g., "What causes X and what schemes help?")
- Combines different topics (e.g., disease + government scheme)
- Uses conjunctions like "and", "also", "plus" to connect separate questions

A query is SIMPLE if it:
- Asks a single question (even if detailed)
- Focuses on one topic (disease OR scheme, not both)
- Uses "and" to add details to the same question (e.g., "symptoms and treatment")

Intent classification:
- "disease": Questions about citrus diseases, pests, symptoms, causes, treatment, prevention
- "scheme": Questions about government schemes, subsidies, benefits, eligibility, application
- "hybrid": Questions that combine both disease and scheme aspects

When decomposing:
- Create independent sub-queries that can be answered separately
- Preserve context from the original query in each sub-query
- Ensure each sub-query is complete and understandable on its own
- Maintain the original question's intent and specificity

Examples:

Query: "What causes citrus canker and what schemes help?"
Response: {{
  "is_complex": true,
  "reasoning": "This query asks two distinct questions: one about disease causes and one about government schemes.",
  "sub_queries": [
    {{"query": "What causes citrus canker?", "intent": "disease"}},
    {{"query": "What government schemes help with citrus canker?", "intent": "scheme"}}
  ]
}}

Query: "What are the symptoms and treatment for HLB?"
Response: {{
  "is_complex": false,
  "reasoning": "This is a single question about HLB disease. 'Symptoms and treatment' are related aspects of the same disease question.",
  "sub_queries": []
}}

Query: "How to control psyllid and what is PM KISAN?"
Response: {{
  "is_complex": true,
  "reasoning": "This query asks two unrelated questions: one about pest control and one about a government scheme.",
  "sub_queries": [
    {{"query": "How to control psyllid?", "intent": "disease"}},
    {{"query": "What is PM KISAN scheme?", "intent": "scheme"}}
  ]
}}

Query: "Tell me about citrus diseases and available subsidies"
Response: {{
  "is_complex": true,
  "reasoning": "This query asks about two different topics: diseases and subsidies, which require separate information retrieval.",
  "sub_queries": [
    {{"query": "What are common citrus diseases?", "intent": "disease"}},
    {{"query": "What subsidies are available for citrus farmers?", "intent": "scheme"}}
  ]
}}

Query: "What is the eligibility for PMFBY and how to apply?"
Response: {{
  "is_complex": false,
  "reasoning": "This is a single question about PMFBY scheme. 'Eligibility and application' are related aspects of the same scheme question.",
  "sub_queries": []
}}

Now analyze the following query and respond with JSON only:"""
    
    def decompose(self, query: str) -> QueryDecomposition:
        """
        Decompose a query into sub-queries if it's complex.
        
        This method:
        1. Analyzes the query using LLM to detect complexity
        2. If complex, breaks it down into independent sub-queries
        3. Classifies the intent of each sub-query
        4. Returns decomposition result
        
        Args:
            query: Original query string
            
        Returns:
            QueryDecomposition object with is_complex flag and sub_queries list
        """
        if not self.enabled:
            logger.debug("Query decomposition disabled, returning simple decomposition")
            return QueryDecomposition(
                is_complex=False,
                reasoning="Query decomposition is disabled",
                sub_queries=[]
            )
        
        logger.info(f"Analyzing query for decomposition: '{query[:100]}...'")
        
        try:
            # Invoke LLM chain
            result = self.chain.invoke({"query": query})
            
            # Parse result into QueryDecomposition
            decomposition = QueryDecomposition(**result)
            
            if decomposition.is_complex:
                logger.info(
                    f"Query is complex. Decomposed into {len(decomposition.sub_queries)} sub-queries: "
                    f"{[sq.query for sq in decomposition.sub_queries]}"
                )
            else:
                logger.info(f"Query is simple. No decomposition needed. Reasoning: {decomposition.reasoning}")
            
            return decomposition
            
        except Exception as e:
            logger.error(f"Error during query decomposition: {str(e)}", exc_info=True)
            # Return simple decomposition on error
            return QueryDecomposition(
                is_complex=False,
                reasoning=f"Error during decomposition: {str(e)}",
                sub_queries=[]
            )
    
    def should_decompose(self, query: str) -> bool:
        """
        Check if a query should be decomposed.
        
        Args:
            query: Query string
            
        Returns:
            True if query is complex and should be decomposed
        """
        if not self.enabled:
            return False
        
        decomposition = self.decompose(query)
        return decomposition.is_complex
    
    def get_sub_queries(self, query: str) -> List[str]:
        """
        Get list of sub-queries for a complex query.
        
        Args:
            query: Original query string
            
        Returns:
            List of sub-query strings (empty if query is simple)
        """
        decomposition = self.decompose(query)
        
        if decomposition.is_complex:
            return [sq.query for sq in decomposition.sub_queries]
        
        return []
    
    def get_statistics(self) -> dict:
        """
        Get statistics about the query decomposer.
        
        Returns:
            Dictionary with statistics
        """
        return {
            "enabled": self.enabled,
            "model_name": self.model_name,
            "temperature": self.temperature
        }
