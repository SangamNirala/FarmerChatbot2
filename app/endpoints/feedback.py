"""
Feedback Endpoints
"""

import logging
from fastapi import APIRouter, HTTPException, status

from app.startup import ApplicationState
from app.api_models import FeedbackRequest, FeedbackResponse

logger = logging.getLogger(__name__)

router = APIRouter()


def create_feedback_router(app_state: ApplicationState) -> APIRouter:
    """Create feedback router with application state"""
    
    @router.post(
        "/feedback",
        response_model=FeedbackResponse,
        summary="Submit feedback on query response",
        description="Submit user feedback to help improve the system's responses"
    )
    async def submit_feedback(feedback: FeedbackRequest):
        """
        Submit user feedback on a query response.
        
        Args:
            feedback: FeedbackRequest containing session_id, query_id, rating, 
                     optional feedback_text, and helpful boolean
                     
        Returns:
            FeedbackResponse with success status, message, and feedback_id
            
        Raises:
            HTTPException: 400 for invalid requests, 503 if service unavailable
        """
        if app_state.feedback_manager is None or not app_state.feedback_manager.enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Feedback service is not available"
            )
        
        try:
            feedback_id = app_state.feedback_manager.store_feedback(
                session_id=feedback.session_id,
                query_id=feedback.query_id,
                rating=feedback.rating,
                helpful=feedback.helpful,
                feedback_text=feedback.feedback_text,
                intent=feedback.intent
            )
            
            logger.info(
                f"Feedback submitted: feedback_id={feedback_id}, "
                f"session={feedback.session_id}, query={feedback.query_id}, "
                f"rating={feedback.rating}, helpful={feedback.helpful}, intent={feedback.intent}"
            )
            
            return FeedbackResponse(
                success=True,
                message="Thank you for your feedback! Your input helps us improve.",
                feedback_id=feedback_id
            )
            
        except ValueError as e:
            logger.warning(f"Invalid feedback submission: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(e)
            )
        except RuntimeError as e:
            logger.error(f"Failed to store feedback: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to store feedback. Please try again later."
            )
        except Exception as e:
            logger.error(f"Unexpected error submitting feedback: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="An unexpected error occurred while processing your feedback"
            )

    @router.get(
        "/feedback/analytics",
        summary="Get feedback analytics",
        description="Get comprehensive feedback analytics including ratings by intent, common issues, and insights"
    )
    async def get_feedback_analytics():
        """
        Get comprehensive feedback analytics.
        
        Returns:
            Dictionary with comprehensive analytics data
        """
        if app_state.feedback_manager is None or not app_state.feedback_manager.enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Feedback analytics service is not available"
            )
        
        try:
            analytics = app_state.feedback_manager.get_comprehensive_analytics()
            logger.info("Feedback analytics retrieved successfully")
            return analytics
            
        except Exception as e:
            logger.error(f"Failed to retrieve feedback analytics: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to retrieve feedback analytics. Please try again later."
            )

    @router.get(
        "/feedback/low-rated",
        summary="Get low-rated queries needing improvement",
        description="Get low-rated queries with pattern analysis to identify areas for improvement"
    )
    async def get_low_rated_queries(
        max_rating: int = 2,
        limit: int = 50
    ):
        """
        Get low-rated queries with pattern analysis for improvement.
        
        Args:
            max_rating: Maximum rating to consider as low-rated (default: 2)
            limit: Maximum number of queries to return (default: 50)
            
        Returns:
            Dictionary with low-rated queries, patterns, and recommendations
        """
        if app_state.feedback_manager is None or not app_state.feedback_manager.enabled:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Feedback service is not available"
            )
        
        try:
            result = app_state.feedback_manager.get_low_rated_queries_with_patterns(
                max_rating=max_rating,
                limit=limit
            )
            
            logger.info(
                f"Low-rated queries retrieved: {result.get('total_low_rated', 0)} queries "
                f"with {len(result.get('recommendations', []))} recommendations"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to retrieve low-rated queries: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to retrieve low-rated queries. Please try again later."
            )
    
    return router
