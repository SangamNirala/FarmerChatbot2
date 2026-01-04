"""
Clarification Generator
Generates specific clarifying questions for ambiguous queries using LLM.
"""

import logging
from typing import List
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from app.intent_classifier import IntentClassification

logger = logging.getLogger(__name__)


class ClarificationQuestions(BaseModel):
    """
    Structured output model for clarification questions.
    
    Attributes:
        questions: List of 2-3 clarifying questions to ask the user
        reasoning: Explanation of why these questions were generated
    """
    questions: List[str] = Field(
        description="List of 2-3 specific clarifying questions",
        min_length=2,
        max_length=3
    )
    reasoning: str = Field(description="Explanation for why these questions help clarify the query")


class ClarificationGenerator:
    """
    Generates contextual clarifying questions for ambiguous queries.
    
    Uses Gemini LLM to create specific, helpful questions that guide users
    to provide more information about their intent.
    """
    
    def __init__(self, llm: ChatGoogleGenerativeAI):
        """
        Initialize the clarification generator.
        
        Args:
            llm: Google Gemini LLM instance (should be Gemini 1.5 Flash)
        """
        self.llm = llm
        self.output_parser = PydanticOutputParser(pydantic_object=ClarificationQuestions)
        self.prompt = self._create_prompt()
        
        logger.info("ClarificationGenerator initialized with Gemini 1.5 Flash")
    
    def generate_clarification_questions(
        self,
        query: str,
        intent_classification: IntentClassification
    ) -> ClarificationQuestions:
        """
        Generate clarifying questions for an ambiguous query.
        
        Args:
            query: The original ambiguous query from the user
            intent_classification: The IntentClassification result with ambiguity info
            
        Returns:
            ClarificationQuestions object with 2-3 specific questions
            
        Raises:
            Exception: If question generation fails
        """
        try:
            logger.info(f"Generating clarification questions for query: '{query[:100]}...'")
            
            # Prepare context for the LLM
            context = {
                "query": query,
                "primary_intent": intent_classification.intent,
                "confidence": intent_classification.confidence,
                "ambiguity_reason": intent_classification.ambiguity_reason or "Query is unclear",
                "alternative_intents": self._format_alternative_intents(
                    intent_classification.alternative_intents
                )
            }
            
            # Create the chain
            chain = self.prompt | self.llm | self.output_parser
            
            # Invoke the chain
            result = chain.invoke(context)
            
            logger.info(
                f"Generated {len(result.questions)} clarification questions"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Clarification question generation failed: {str(e)}")
            raise Exception(f"Failed to generate clarification questions: {str(e)}")
    
    def _format_alternative_intents(self, alternative_intents: List[dict]) -> str:
        """
        Format alternative intents for the prompt.
        
        Args:
            alternative_intents: List of alternative intent dictionaries
            
        Returns:
            Formatted string describing alternative intents
        """
        if not alternative_intents:
            return "No clear alternatives identified"
        
        formatted = []
        for alt in alternative_intents:
            for intent, confidence in alt.items():
                formatted.append(f"{intent} ({confidence:.2f})")
        
        return ", ".join(formatted)
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Create prompt template for generating clarification questions.
        
        Returns:
            ChatPromptTemplate configured for clarification generation
        """
        template = """You are an expert agricultural assistant helping farmers clarify their questions.

A farmer has asked a question, but it's ambiguous and could have multiple interpretations. Your task is to generate 2-3 specific, helpful clarifying questions that will help the farmer provide more information.

ORIGINAL QUERY: {query}

CLASSIFICATION ANALYSIS:
- Primary Intent: {primary_intent}
- Confidence: {confidence}
- Ambiguity Reason: {ambiguity_reason}
- Alternative Intents: {alternative_intents}

GUIDELINES FOR CLARIFICATION QUESTIONS:
1. Generate exactly 2-3 questions (no more, no less)
2. Make questions specific and contextual to the query
3. Questions should help distinguish between possible intents
4. Use simple, farmer-friendly language
5. Offer clear choices when possible
6. Be respectful and helpful in tone

QUESTION TEMPLATES TO USE:
- "Are you asking about [disease name] symptoms or government schemes for [disease name]?"
- "Do you want to know about [topic A] or [topic B]?"
- "I can help with both disease information and government schemes. Which would you like to know about?"
- "Are you looking for information about treating [disease] or financial support for managing it?"
- "Would you like to know about [specific aspect 1] or [specific aspect 2]?"

EXAMPLES:

EXAMPLE 1:
Query: "Tell me about canker"
Primary Intent: disease (0.55)
Alternative Intents: scheme (0.35)
Clarification Questions:
1. "Are you asking about citrus canker disease symptoms and treatment?"
2. "Or would you like to know about government schemes that help with canker management?"
3. "I can provide information on both - which would be most helpful for you?"

EXAMPLE 2:
Query: "I need help with my citrus farm"
Primary Intent: disease (0.40)
Alternative Intents: scheme (0.35), hybrid (0.25)
Clarification Questions:
1. "Are you facing issues with diseases or pests affecting your citrus trees?"
2. "Or are you looking for information about government schemes and financial assistance for citrus farming?"
3. "Please let me know what specific type of help you need so I can assist you better."

EXAMPLE 3:
Query: "What support is available?"
Primary Intent: scheme (0.50)
Alternative Intents: disease (0.30)
Clarification Questions:
1. "Are you asking about financial support and government schemes for farmers?"
2. "Or do you need technical support for managing diseases and pests on your farm?"

EXAMPLE 4:
Query: "How to deal with greening?"
Primary Intent: disease (0.58)
Alternative Intents: scheme (0.30)
Clarification Questions:
1. "Would you like to know about treating citrus greening disease (HLB) on your trees?"
2. "Or are you interested in government schemes that provide financial assistance for managing greening?"

Now generate clarification questions for the farmer's query:

{format_instructions}

Generate helpful, specific clarification questions that will guide the farmer to provide more information."""

        return ChatPromptTemplate.from_template(
            template=template,
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            }
        )
