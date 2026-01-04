"""
API Request and Response Models
Pydantic models for FastAPI endpoints
Enhancement: Detailed source citations with page numbers and confidence scores (Task 33.5)
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator


class SourceCitation(BaseModel):
    """
    Detailed source citation information.
    
    Enhancement: Structured source data with page numbers and confidence scores.
    Task 33.5: Update QueryResponse Model with Detailed Sources
    
    Provides transparent attribution for information sources with:
    - Exact document name and page number
    - Confidence score indicating reliability
    - Relevance score from similarity search
    - Optional excerpt for context
    """
    document: str = Field(
        ...,
        description="Source document filename (e.g., 'CitrusPlantPestsAndDiseases.pdf')",
        example="CitrusPlantPestsAndDiseases.pdf"
    )
    page: int = Field(
        ...,
        description="Exact page number in the source document (1-indexed)",
        ge=1,
        example=23
    )
    confidence: float = Field(
        ...,
        description="Confidence score for this source (0.0-1.0, higher is better)",
        ge=0.0,
        le=1.0,
        example=0.89
    )
    relevance_score: float = Field(
        ...,
        description="Similarity/relevance score from retrieval (0.0-1.0)",
        ge=0.0,
        le=1.0,
        example=0.92
    )
    excerpt: Optional[str] = Field(
        None,
        description="Brief excerpt from the source document (first 200 characters)",
        max_length=500,
        example="Citrus canker is a bacterial disease caused by Xanthomonas bacteria..."
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "document": "CitrusPlantPestsAndDiseases.pdf",
                "page": 23,
                "confidence": 0.89,
                "relevance_score": 0.92,
                "excerpt": "Citrus canker is a bacterial disease caused by Xanthomonas bacteria that affects citrus plants..."
            }
        }


class QueryRequest(BaseModel):
    """
    Request model for /query endpoint.
    
    Implements Requirement 6.2: Accept JSON body with "question" field.
    Supports multi-turn conversations with optional session_id.
    """
    question: str = Field(
        ...,
        description="The farmer's natural language query",
        min_length=1,
        max_length=10000,
        example="What are the symptoms of citrus canker and how do I treat it?"
    )
    session_id: Optional[str] = Field(
        None,
        description="Optional session ID for multi-turn conversations",
        example="550e8400-e29b-41d4-a716-446655440000"
    )
    
    @validator('question')
    def validate_question(cls, v):
        """Validate that question is not empty or just whitespace."""
        if not v or not v.strip():
            raise ValueError("Question cannot be empty or whitespace")
        return v.strip()
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What government subsidies are available for citrus farmers?",
                "session_id": "550e8400-e29b-41d4-a716-446655440000"
            }
        }


class QueryResponse(BaseModel):
    """
    Response model for /query endpoint.
    
    Implements Requirement 6.3: Return JSON with "success", "intent", and "answer" fields.
    Includes session_id for multi-turn conversations.
    Includes confidence score and sources for transparency (Advanced Feature).
    Includes language information for multilingual support (Advanced Feature).
    Includes related_questions for proactive information discovery (Task 27.2).
    Includes query_id for feedback linking (Task 29.4).
    Includes clarification fields for ambiguous queries (Task 31.3).
    """
    success: bool = Field(
        ...,
        description="Indicates whether the query was processed successfully"
    )
    intent: str = Field(
        ...,
        description="Classified intent: 'disease', 'scheme', or 'hybrid'"
    )
    answer: str = Field(
        ...,
        description="Generated farmer-friendly response"
    )
    query_id: Optional[str] = Field(
        None,
        description="Unique identifier for this query (for feedback linking)",
        example="query-123e4567-e89b-12d3-a456-426614174000"
    )
    session_id: Optional[str] = Field(
        None,
        description="Session ID for continuing the conversation"
    )
    confidence: Optional[float] = Field(
        None,
        description="Confidence score for the answer (0.0 to 1.0)",
        ge=0.0,
        le=1.0
    )
    sources: Optional[List[SourceCitation]] = Field(
        None,
        description="Detailed source citations with page numbers and confidence scores"
    )
    source_mapping: Optional[Dict[str, List[SourceCitation]]] = Field(
        None,
        description="Maps which sources answered which parts of the query. "
                    "For hybrid queries: {'disease_info': [sources], 'scheme_info': [sources]}. "
                    "For multi-part queries: maps sources to each sub-question."
    )
    # Clarification fields (Task 31.3)
    needs_clarification: Optional[bool] = Field(
        None,
        description="Whether the query is ambiguous and needs clarification"
    )
    clarification_questions: Optional[List[str]] = Field(
        None,
        description="List of 2-3 clarifying questions to help user specify their intent"
    )
    suggested_intents: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="List of possible intents with their confidence scores (e.g., [{'intent': 'disease', 'confidence': 0.55}])"
    )
    # Language fields
    language: Optional[str] = Field(
        None,
        description="Language code of the response (e.g., 'en', 'hi', 'ta')"
    )
    original_language: Optional[str] = Field(
        None,
        description="Language code of the original query"
    )
    translation_performed: Optional[bool] = Field(
        None,
        description="Whether translation was performed"
    )
    translation_confidence: Optional[float] = Field(
        None,
        description="Confidence score for translation quality (0.0 to 1.0)",
        ge=0.0,
        le=1.0
    )
    # Voice fields
    audio_transcription: Optional[str] = Field(
        None,
        description="Transcribed text from voice query (if applicable)"
    )
    transcription_confidence: Optional[float] = Field(
        None,
        description="Confidence score for audio transcription (0.0 to 1.0)",
        ge=0.0,
        le=1.0
    )
    # Recommendation fields
    related_questions: Optional[List[str]] = Field(
        None,
        description="Related questions farmers also asked (3-5 suggestions)"
    )
    seasonal_alerts: Optional[List[Dict[str, Any]]] = Field(
        None,
        description="Seasonal alerts and preventive recommendations (up to 3 alerts)"
    )
    personalized_tips: Optional[List[str]] = Field(
        None,
        description="Personalized recommendations based on user's query history (3-5 tips)"
    )
    # Out-of-scope detection fields (Task 35.5)
    is_out_of_scope: Optional[bool] = Field(
        None,
        description="Whether the query is outside the knowledge base scope"
    )
    out_of_scope_reason: Optional[str] = Field(
        None,
        description="Explanation of why the query is out-of-scope",
        max_length=500,
        example="Query is about mango diseases, which is outside my knowledge base."
    )
    suggested_topics: Optional[List[str]] = Field(
        None,
        description="List of in-scope topics the user might be interested in (up to 3 suggestions)",
        max_items=3
    )
    scope_confidence: Optional[float] = Field(
        None,
        description="Confidence score indicating how likely the query is in-scope (0.0-1.0, higher means more likely in-scope)",
        ge=0.0,
        le=1.0
    )
    
    class Config:
        json_schema_extra = {
            "examples": [
                {
                    "title": "Normal Response",
                    "value": {
                        "success": True,
                        "intent": "disease",
                        "answer": "Citrus canker is a bacterial disease that affects citrus plants...",
                        "query_id": "query-123e4567-e89b-12d3-a456-426614174000",
                        "session_id": "550e8400-e29b-41d4-a716-446655440000",
                        "confidence": 0.87,
                        "sources": [
                            {
                                "document": "CitrusPlantPestsAndDiseases.pdf",
                                "page": 15,
                                "confidence": 0.92,
                                "relevance_score": 0.95,
                                "excerpt": "Citrus canker is a bacterial disease that causes lesions on leaves..."
                            },
                            {
                                "document": "CitrusPlantPestsAndDiseases.pdf",
                                "page": 23,
                                "confidence": 0.85,
                                "relevance_score": 0.88,
                                "excerpt": "Treatment involves copper-based fungicides applied during new growth..."
                            }
                        ],
                        "source_mapping": {
                            "disease_info": [
                                {
                                    "document": "CitrusPlantPestsAndDiseases.pdf",
                                    "page": 15,
                                    "confidence": 0.92,
                                    "relevance_score": 0.95,
                                    "excerpt": "Citrus canker is a bacterial disease that causes lesions on leaves..."
                                },
                                {
                                    "document": "CitrusPlantPestsAndDiseases.pdf",
                                    "page": 23,
                                    "confidence": 0.85,
                                    "relevance_score": 0.88,
                                    "excerpt": "Treatment involves copper-based fungicides applied during new growth..."
                                }
                            ]
                        },
                        "language": "en",
                        "original_language": "en",
                        "translation_performed": False,
                        "related_questions": [
                            "What are the symptoms of citrus canker?",
                            "How do I prevent citrus canker in my orchard?",
                            "What government schemes help with citrus canker management?",
                            "Is citrus canker contagious to other plants?"
                        ],
                        "personalized_tips": [
                            "💡 Regular monitoring: Check your citrus trees weekly for early signs of disease",
                            "💡 Sanitation is key: Remove and destroy infected plant material immediately",
                            "💡 Government support: Explore schemes like PMFBY for financial assistance"
                        ]
                    }
                },
                {
                    "title": "Clarification Needed Response",
                    "value": {
                        "success": True,
                        "needs_clarification": True,
                        "intent": "disease",
                        "answer": "Your query could be about multiple topics. Please clarify what you're looking for.",
                        "clarification_questions": [
                            "Are you asking about citrus canker disease symptoms?",
                            "Are you asking about government schemes for citrus disease management?"
                        ],
                        "suggested_intents": [
                            {"intent": "disease", "confidence": 0.55},
                            {"intent": "scheme", "confidence": 0.45}
                        ],
                        "query_id": "query-123e4567-e89b-12d3-a456-426614174000",
                        "session_id": "550e8400-e29b-41d4-a716-446655440000"
                    }
                },
                {
                    "title": "Out-of-Scope Response",
                    "value": {
                        "success": True,
                        "is_out_of_scope": True,
                        "out_of_scope_reason": "Query is about mango diseases, which is outside my knowledge base.",
                        "intent": "disease",
                        "answer": "I don't have information about mango diseases, but I can help with citrus diseases and government agricultural schemes. If you have questions about citrus plant health or farmer assistance programs, I'd be happy to help!",
                        "suggested_topics": [
                            "Citrus plant pests and diseases",
                            "Government schemes for fruit cultivation",
                            "Citrus disease prevention and treatment"
                        ],
                        "scope_confidence": 0.15,
                        "confidence": 0.15,
                        "query_id": "query-123e4567-e89b-12d3-a456-426614174000",
                        "session_id": "550e8400-e29b-41d4-a716-446655440000"
                    }
                }
            ]
        }


class ErrorResponse(BaseModel):
    """
    Error response model.
    
    Implements Requirement 6.5: Return appropriate error information.
    """
    success: bool = Field(
        default=False,
        description="Always false for error responses"
    )
    error: str = Field(
        ...,
        description="Error message describing what went wrong"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": False,
                "error": "Invalid request: question field is required"
            }
        }


class ClarificationRequest(BaseModel):
    """
    Request model for /query/clarify endpoint.
    
    Handles user's response to clarification questions.
    Task 31.5: Clarification Response Handling
    """
    session_id: str = Field(
        ...,
        description="Session ID containing the clarification context",
        min_length=1,
        example="550e8400-e29b-41d4-a716-446655440000"
    )
    clarification_id: str = Field(
        ...,
        description="Unique identifier for the clarification context",
        min_length=1,
        example="clarif-123e4567-e89b-12d3-a456-426614174000"
    )
    selected_intent: Optional[str] = Field(
        None,
        description="User's selected intent (disease, scheme, or hybrid)",
        example="disease"
    )
    refined_query: Optional[str] = Field(
        None,
        description="User's refined/clarified query text",
        max_length=10000,
        example="I want to know about citrus canker disease symptoms and treatment"
    )
    
    @validator('session_id', 'clarification_id')
    def validate_ids(cls, v):
        """Validate that IDs are not empty or just whitespace."""
        if not v or not v.strip():
            raise ValueError("ID cannot be empty or whitespace")
        return v.strip()
    
    @validator('selected_intent')
    def validate_intent(cls, v):
        """Validate selected intent if provided."""
        if v is not None:
            v = v.strip().lower()
            if v and v not in ['disease', 'scheme', 'hybrid']:
                raise ValueError("Intent must be one of: disease, scheme, hybrid")
        return v
    
    @validator('refined_query')
    def validate_refined_query(cls, v):
        """Validate and clean refined query if provided."""
        if v is not None:
            v = v.strip()
            if len(v) == 0:
                return None  # Treat empty string as None
        return v
    
    @validator('refined_query', always=True)
    def validate_at_least_one_choice(cls, v, values):
        """Ensure at least one of selected_intent or refined_query is provided."""
        selected_intent = values.get('selected_intent')
        if not selected_intent and not v:
            raise ValueError("Either selected_intent or refined_query must be provided")
        return v
    
    class Config:
        json_schema_extra = {
            "examples": [
                {
                    "title": "Intent Selection",
                    "value": {
                        "session_id": "550e8400-e29b-41d4-a716-446655440000",
                        "clarification_id": "clarif-123e4567-e89b-12d3-a456-426614174000",
                        "selected_intent": "disease"
                    }
                },
                {
                    "title": "Refined Query",
                    "value": {
                        "session_id": "550e8400-e29b-41d4-a716-446655440000",
                        "clarification_id": "clarif-123e4567-e89b-12d3-a456-426614174000",
                        "refined_query": "I want to know about citrus canker disease symptoms"
                    }
                },
                {
                    "title": "Both Intent and Refined Query",
                    "value": {
                        "session_id": "550e8400-e29b-41d4-a716-446655440000",
                        "clarification_id": "clarif-123e4567-e89b-12d3-a456-426614174000",
                        "selected_intent": "disease",
                        "refined_query": "Tell me about citrus canker symptoms and treatment"
                    }
                }
            ]
        }


class FeedbackRequest(BaseModel):
    """
    Request model for /feedback endpoint.
    
    Allows users to submit feedback on query responses for continuous improvement.
    Task 29.2: Feedback API Models
    """
    session_id: str = Field(
        ...,
        description="Session ID associated with the query",
        min_length=1,
        example="550e8400-e29b-41d4-a716-446655440000"
    )
    query_id: str = Field(
        ...,
        description="Unique identifier for the query being rated",
        min_length=1,
        example="query-123e4567-e89b-12d3-a456-426614174000"
    )
    rating: int = Field(
        ...,
        description="User rating from 1 (poor) to 5 (excellent)",
        ge=1,
        le=5,
        example=5
    )
    feedback_text: Optional[str] = Field(
        None,
        description="Optional detailed feedback from the user",
        max_length=5000,
        example="Very helpful answer! Exactly what I needed to know about citrus canker treatment."
    )
    helpful: bool = Field(
        ...,
        description="Whether the response was helpful to the user",
        example=True
    )
    intent: Optional[str] = Field(
        None,
        description="Optional intent type for analytics (disease, scheme, hybrid)",
        example="disease"
    )
    
    @validator('session_id', 'query_id')
    def validate_ids(cls, v):
        """Validate that IDs are not empty or just whitespace."""
        if not v or not v.strip():
            raise ValueError("ID cannot be empty or whitespace")
        return v.strip()
    
    @validator('feedback_text')
    def validate_feedback_text(cls, v):
        """Validate and clean feedback text if provided."""
        if v is not None:
            v = v.strip()
            if len(v) == 0:
                return None  # Treat empty string as None
        return v
    
    @validator('intent')
    def validate_intent(cls, v):
        """Validate intent if provided."""
        if v is not None:
            v = v.strip().lower()
            if v and v not in ['disease', 'scheme', 'hybrid']:
                raise ValueError("Intent must be one of: disease, scheme, hybrid")
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "query_id": "query-123e4567-e89b-12d3-a456-426614174000",
                "rating": 5,
                "feedback_text": "Excellent information about citrus diseases!",
                "helpful": True,
                "intent": "disease"
            }
        }


class FeedbackResponse(BaseModel):
    """
    Response model for /feedback endpoint.
    
    Returns confirmation of feedback submission.
    Task 29.2: Feedback API Models
    """
    success: bool = Field(
        ...,
        description="Indicates whether feedback was stored successfully"
    )
    message: str = Field(
        ...,
        description="Human-readable message about the operation result"
    )
    feedback_id: str = Field(
        ...,
        description="Unique identifier for the stored feedback entry"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Thank you for your feedback! Your input helps us improve.",
                "feedback_id": "fb-123e4567-e89b-12d3-a456-426614174000"
            }
        }
