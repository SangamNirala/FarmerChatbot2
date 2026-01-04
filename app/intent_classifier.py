"""
Intent Classification Agent
Analyzes farmer queries to determine intent category using LLM reasoning.
"""

import logging
from typing import Literal, Optional, List, Dict
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

logger = logging.getLogger(__name__)


class IntentClassification(BaseModel):
    """
    Structured output model for intent classification.
    
    Attributes:
        intent: The classified intent category (disease, scheme, or hybrid)
        confidence: Confidence score between 0.0 and 1.0
        reasoning: Explanation of why this intent was chosen
        is_ambiguous: Flag indicating if the query is ambiguous (confidence < threshold)
        ambiguity_reason: Explanation of why the query is ambiguous (if applicable)
        alternative_intents: List of other possible intents with their confidence scores
    """
    intent: Literal["disease", "scheme", "hybrid"]
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    reasoning: str = Field(description="Explanation for the classification decision")
    is_ambiguous: bool = Field(default=False, description="Whether the query is ambiguous")
    ambiguity_reason: Optional[str] = Field(default=None, description="Explanation of ambiguity")
    alternative_intents: List[Dict[str, float]] = Field(
        default_factory=list,
        description="Alternative intents with confidence scores"
    )


class IntentClassifier:
    """
    Classifies farmer queries into intent categories using Gemini 1.5 Flash.
    
    Uses few-shot learning to guide the LLM in categorizing queries as:
    - Disease Intent: Queries about symptoms, pests, diseases, treatments
    - Scheme Intent: Queries about subsidies, schemes, financial assistance
    - Hybrid Intent: Queries combining both disease and scheme topics
    
    Also detects ambiguous queries where confidence is below threshold.
    """
    
    def __init__(self, llm: ChatGoogleGenerativeAI, ambiguity_threshold: float = 0.6):
        """
        Initialize the intent classifier.
        
        Args:
            llm: Google Gemini LLM instance (should be Gemini 1.5 Flash)
            ambiguity_threshold: Confidence threshold below which queries are considered ambiguous
        """
        self.llm = llm
        self.ambiguity_threshold = ambiguity_threshold
        self.output_parser = PydanticOutputParser(pydantic_object=IntentClassification)
        self.prompt = self._create_prompt()
        
        logger.info(
            f"IntentClassifier initialized with Gemini 1.5 Flash "
            f"(ambiguity_threshold={ambiguity_threshold})"
        )
    
    def classify(self, query: str) -> IntentClassification:
        """
        Classify query intent using LLM reasoning.
        
        Args:
            query: The farmer's natural language query
            
        Returns:
            IntentClassification object with intent, confidence, reasoning,
            and ambiguity detection fields
            
        Raises:
            Exception: If classification fails
        """
        try:
            logger.info(f"Classifying query: '{query[:100]}...'")
            
            # Create the chain
            chain = self.prompt | self.llm | self.output_parser
            
            # Invoke the chain
            result = chain.invoke({"query": query})
            
            # Check for ambiguity based on confidence threshold
            if result.confidence < self.ambiguity_threshold:
                result.is_ambiguous = True
                if not result.ambiguity_reason:
                    result.ambiguity_reason = (
                        f"Low confidence score ({result.confidence:.2f}) indicates "
                        f"the query could have multiple interpretations. "
                        f"Clarification may be needed."
                    )
                logger.warning(
                    f"Ambiguous query detected: confidence={result.confidence:.2f}, "
                    f"threshold={self.ambiguity_threshold}"
                )
            
            logger.info(
                f"Classification result: intent={result.intent}, "
                f"confidence={result.confidence:.2f}, "
                f"is_ambiguous={result.is_ambiguous}"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Intent classification failed: {str(e)}")
            raise Exception(f"Failed to classify query intent: {str(e)}")
    
    def _create_prompt(self) -> ChatPromptTemplate:
        """
        Create few-shot prompt template with examples for intent classification.
        
        Returns:
            ChatPromptTemplate configured with few-shot examples
        """
        template = """You are an expert agricultural assistant that helps classify farmer queries.

Your task is to analyze a farmer's question and determine their intent. There are three possible intents:

1. **disease**: The query is about plant diseases, pests, symptoms, treatments, or plant health issues
   - Keywords: disease, pest, symptoms, treatment, infection, fungus, bacteria, virus, insect, damage, leaves, spots, wilting, etc.

2. **scheme**: The query is about government schemes, subsidies, financial assistance, eligibility, or agricultural programs
   - Keywords: scheme, subsidy, government, financial, assistance, eligibility, loan, insurance, benefit, program, support, etc.

3. **hybrid**: The query combines BOTH disease/pest topics AND scheme/financial topics
   - The query asks about both plant health issues AND financial support/schemes in the same question

IMPORTANT: You must also assess the confidence of your classification and detect ambiguity:
- If the query is unclear, too broad, or could reasonably fit multiple intents, assign a lower confidence score (< 0.6)
- If ambiguous, provide an ambiguity_reason explaining why the query is unclear
- If there are alternative possible intents, list them in alternative_intents with their confidence scores
- The sum of all confidence scores (primary + alternatives) should not exceed 1.0

Here are some examples to guide you:

EXAMPLE 1:
Query: "What are the symptoms of citrus canker and how do I treat it?"
Intent: disease
Confidence: 0.95
Reasoning: The query asks about disease symptoms and treatment, which are clearly disease-related topics.
Is_ambiguous: false
Ambiguity_reason: null
Alternative_intents: []

EXAMPLE 2:
Query: "Are there any government subsidies available for citrus farmers?"
Intent: scheme
Confidence: 0.90
Reasoning: The query asks about government subsidies, which is a financial assistance topic.
Is_ambiguous: false
Ambiguity_reason: null
Alternative_intents: []

EXAMPLE 3:
Query: "What government schemes can help me manage Citrus Greening disease?"
Intent: hybrid
Confidence: 0.92
Reasoning: The query combines both a disease topic (Citrus Greening) and a scheme topic (government schemes for management).
Is_ambiguous: false
Ambiguity_reason: null
Alternative_intents: []

EXAMPLE 4:
Query: "My citrus trees have yellow leaves and spots. What's wrong?"
Intent: disease
Confidence: 0.88
Reasoning: The query describes disease symptoms (yellow leaves, spots) and asks for diagnosis.
Is_ambiguous: false
Ambiguity_reason: null
Alternative_intents: []

EXAMPLE 5:
Query: "How can I get financial help for replanting after disease outbreak?"
Intent: hybrid
Confidence: 0.85
Reasoning: The query mentions both disease (disease outbreak) and financial assistance (financial help for replanting).
Is_ambiguous: false
Ambiguity_reason: null
Alternative_intents: []

EXAMPLE 6:
Query: "What is the eligibility criteria for PM-KISAN scheme?"
Intent: scheme
Confidence: 0.93
Reasoning: The query asks about eligibility for a government scheme, which is purely scheme-related.
Is_ambiguous: false
Ambiguity_reason: null
Alternative_intents: []

EXAMPLE 7:
Query: "How to control aphids on citrus plants?"
Intent: disease
Confidence: 0.90
Reasoning: The query asks about pest control (aphids), which is a plant health issue.
Is_ambiguous: false
Ambiguity_reason: null
Alternative_intents: []

EXAMPLE 8 (AMBIGUOUS):
Query: "Tell me about canker"
Intent: disease
Confidence: 0.55
Reasoning: The query mentions "canker" which is likely a disease, but it's very brief and could be asking about disease information or schemes related to canker management.
Is_ambiguous: true
Ambiguity_reason: "The query is too brief and doesn't specify whether the user wants disease information, treatment details, or government schemes for canker management."
Alternative_intents: [{{"scheme": 0.35}}, {{"hybrid": 0.10}}]

EXAMPLE 9 (AMBIGUOUS):
Query: "I need help with my citrus farm"
Intent: disease
Confidence: 0.40
Reasoning: The query is very broad and could relate to disease management, scheme information, or both.
Is_ambiguous: true
Ambiguity_reason: "The query is too broad and doesn't specify what type of help is needed - could be disease management, financial assistance, or general farming advice."
Alternative_intents: [{{"scheme": 0.35}}, {{"hybrid": 0.25}}]

EXAMPLE 10 (AMBIGUOUS):
Query: "What support is available?"
Intent: scheme
Confidence: 0.50
Reasoning: "Support" could mean financial support (schemes) or technical support (disease management), making this ambiguous.
Is_ambiguous: true
Ambiguity_reason: "The term 'support' is ambiguous - could refer to financial support (government schemes) or technical support (disease management advice)."
Alternative_intents: [{{"disease": 0.30}}, {{"hybrid": 0.20}}]

Now classify the following query:

Query: {query}

{format_instructions}

Provide your classification with confidence score, reasoning, ambiguity detection, and alternative intents if applicable."""

        return ChatPromptTemplate.from_template(
            template=template,
            partial_variables={
                "format_instructions": self.output_parser.get_format_instructions()
            }
        )
