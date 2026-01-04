"""
Scope Analyzer for Out-of-Scope Query Detection
Uses LLM to analyze if queries are within the knowledge base scope.
Task 35.2: Intelligent scope boundary detection
"""

import logging
from typing import Dict, List, Any
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ScopeAnalysis(BaseModel):
    """Result of scope analysis."""
    is_in_scope: bool = Field(description="Whether the query is within scope")
    mentioned_topics: List[str] = Field(
        description="List of all topics mentioned in the query"
    )
    out_of_scope_topics: List[str] = Field(
        description="List of topics that are outside the knowledge base scope"
    )
    reasoning: str = Field(
        description="Explanation of the scope analysis decision"
    )


class ScopeAnalyzer:
    """
    Analyzes queries to determine if they are within the knowledge base scope.
    
    The knowledge base covers:
    - Citrus plant diseases, pests, and health issues
    - Government agricultural schemes and subsidies for farmers
    
    Out-of-scope topics include:
    - Non-citrus crops (mango, rice, wheat, etc.)
    - Non-agricultural topics
    - Topics outside India's agricultural context
    """
    
    # Define in-scope topics
    IN_SCOPE_TOPICS = [
        "citrus diseases",
        "citrus pests",
        "citrus plant health",
        "citrus cultivation",
        "citrus canker",
        "citrus greening",
        "huanglongbing",
        "asian citrus psyllid",
        "government agricultural schemes",
        "agricultural subsidies",
        "farmer assistance programs",
        "crop insurance",
        "agricultural loans",
        "government support for farmers"
    ]
    
    # Define common out-of-scope topics
    OUT_OF_SCOPE_EXAMPLES = [
        "mango diseases",
        "rice cultivation",
        "wheat farming",
        "vegetable gardening",
        "livestock management",
        "poultry farming",
        "non-agricultural topics",
        "weather forecasting",
        "market prices",
        "general farming equipment"
    ]
    
    def __init__(self, llm: ChatGoogleGenerativeAI):
        """
        Initialize scope analyzer.
        
        Args:
            llm: Language model for scope analysis
        """
        self.llm = llm
        self.prompt = self._create_prompt()
        
        logger.info("ScopeAnalyzer initialized")
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Create prompt template for scope analysis.
        
        Returns:
            Prompt template for LLM
        """
        template = """You are an expert at analyzing agricultural queries to determine if they are within a specific knowledge base scope.

The knowledge base covers ONLY these topics:
1. Citrus plant diseases, pests, and health issues (citrus canker, citrus greening/HLB, Asian citrus psyllid, etc.)
2. Government agricultural schemes and subsidies for farmers in India

IMPORTANT: The knowledge base is SPECIFICALLY about citrus plants, not other crops.

Your task is to analyze the following query and determine:
1. Is the query within scope (about citrus diseases/pests OR government agricultural schemes)?
2. What topics are mentioned in the query?
3. Which topics (if any) are outside the knowledge base scope?

Query: {query}

Guidelines:
- If the query asks about citrus diseases, pests, or plant health → IN SCOPE
- If the query asks about government schemes, subsidies, or farmer assistance → IN SCOPE
- If the query asks about BOTH citrus issues AND schemes → IN SCOPE
- If the query asks about OTHER crops (mango, rice, wheat, vegetables, etc.) → OUT OF SCOPE
- If the query asks about non-agricultural topics → OUT OF SCOPE
- If the query is too vague to determine → Consider OUT OF SCOPE
- If the query mentions citrus along with other crops → PARTIALLY IN SCOPE (note the out-of-scope parts)

Examples:

Query: "What causes citrus canker?"
Analysis: IN SCOPE - asking about citrus disease

Query: "How do I treat mango diseases?"
Analysis: OUT OF SCOPE - asking about mango, not citrus

Query: "What government schemes help with citrus farming?"
Analysis: IN SCOPE - asking about both citrus and government schemes

Query: "Tell me about rice cultivation techniques"
Analysis: OUT OF SCOPE - asking about rice, not citrus

Query: "What are the symptoms of leaf curl in tomatoes?"
Analysis: OUT OF SCOPE - asking about tomatoes, not citrus

Query: "I need help with my farm"
Analysis: OUT OF SCOPE - too vague, doesn't specify citrus or schemes

Provide your analysis in the following format:
- is_in_scope: true/false
- mentioned_topics: [list of topics mentioned]
- out_of_scope_topics: [list of topics that are outside scope]
- reasoning: Brief explanation of your decision
"""
        
        return ChatPromptTemplate.from_template(template)
    
    def analyze(self, query: str) -> ScopeAnalysis:
        """
        Analyze if a query is within the knowledge base scope.
        
        Args:
            query: User query to analyze
            
        Returns:
            ScopeAnalysis with scope determination and topic analysis
        """
        try:
            logger.info(f"Analyzing scope for query: {query[:100]}...")
            
            # Create structured output chain
            structured_llm = self.llm.with_structured_output(ScopeAnalysis)
            chain = self.prompt | structured_llm
            
            # Get analysis from LLM
            result = chain.invoke({"query": query})
            
            logger.info(
                f"Scope analysis complete: in_scope={result.is_in_scope}, "
                f"topics={len(result.mentioned_topics)}, "
                f"out_of_scope={len(result.out_of_scope_topics)}"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error during scope analysis: {str(e)}")
            # Return conservative default (out of scope) on error
            return ScopeAnalysis(
                is_in_scope=False,
                mentioned_topics=[],
                out_of_scope_topics=["unknown"],
                reasoning=f"Error during analysis: {str(e)}"
            )
    
    def get_in_scope_topics(self) -> List[str]:
        """
        Get list of in-scope topics.
        
        Returns:
            List of topics covered by the knowledge base
        """
        return self.IN_SCOPE_TOPICS.copy()
    
    def get_out_of_scope_examples(self) -> List[str]:
        """
        Get examples of out-of-scope topics.
        
        Returns:
            List of example topics outside the knowledge base
        """
        return self.OUT_OF_SCOPE_EXAMPLES.copy()
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get scope analyzer configuration.
        
        Returns:
            Configuration dictionary
        """
        return {
            "in_scope_topics": len(self.IN_SCOPE_TOPICS),
            "out_of_scope_examples": len(self.OUT_OF_SCOPE_EXAMPLES),
            "llm_model": self.llm.model_name if hasattr(self.llm, 'model_name') else "unknown"
        }
