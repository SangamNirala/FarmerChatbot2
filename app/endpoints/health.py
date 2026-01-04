"""
Health Check Endpoints
"""

import logging
from fastapi import APIRouter, HTTPException, status

from app.startup import ApplicationState

logger = logging.getLogger(__name__)

router = APIRouter()


def create_health_router(app_state: ApplicationState) -> APIRouter:
    """Create health check router with application state"""
    
    @router.get(
        "/",
        summary="Root endpoint",
        description="Returns basic API information"
    )
    async def root():
        """Root endpoint with API information."""
        return {
            "name": "Agriculture Chatbot RAG API",
            "version": "1.0.0",
            "status": "running",
            "endpoints": {
                "query": "/query (POST)",
                "health": "/health (GET)",
                "docs": "/docs (GET)"
            }
        }

    @router.get(
        "/health",
        summary="Health check endpoint",
        description="Check if the system is healthy and ready to serve requests"
    )
    async def health_check():
        """
        Comprehensive health check endpoint.
        
        Implements Requirement 6.1: Health check endpoint
        
        Checks:
        - Query router initialization
        - Vector store availability (disease and scheme)
        - LLM API connectivity
        
        Returns:
            JSON with health status and component details
            
        Raises:
            HTTPException: 503 if system is unhealthy
        """
        health_status = {
            "status": "healthy",
            "components": {},
            "details": {}
        }
        
        is_healthy = True
        
        # Check query router
        if app_state.query_router is None:
            health_status["components"]["query_router"] = "not_initialized"
            is_healthy = False
        else:
            health_status["components"]["query_router"] = "healthy"
        
        # Check disease vector store
        if app_state.disease_retriever is None:
            health_status["components"]["disease_vector_store"] = "not_initialized"
            is_healthy = False
        else:
            health_status["components"]["disease_vector_store"] = "healthy"
            try:
                if hasattr(app_state.disease_retriever.vector_store, 'index'):
                    doc_count = app_state.disease_retriever.vector_store.index.ntotal
                    health_status["details"]["disease_documents"] = doc_count
            except Exception as e:
                logger.debug(f"Could not get disease vector store count: {str(e)}")
        
        # Check scheme vector store
        if app_state.scheme_retriever is None:
            health_status["components"]["scheme_vector_store"] = "not_initialized"
            is_healthy = False
        else:
            health_status["components"]["scheme_vector_store"] = "healthy"
            try:
                if hasattr(app_state.scheme_retriever.vector_store, 'index'):
                    doc_count = app_state.scheme_retriever.vector_store.index.ntotal
                    health_status["details"]["scheme_documents"] = doc_count
            except Exception as e:
                logger.debug(f"Could not get scheme vector store count: {str(e)}")
        
        # Check LLM API connectivity
        if app_state.classifier_llm is None or app_state.generator_llm is None:
            health_status["components"]["llm_api"] = "not_initialized"
            is_healthy = False
        else:
            health_status["components"]["llm_api"] = "initialized"
            health_status["details"]["llm_model"] = "gemini-2.5-flash"
        
        # Add feedback metrics
        if app_state.feedback_manager is not None and app_state.feedback_manager.enabled:
            try:
                feedback_metrics = app_state.feedback_manager.get_feedback_metrics_summary()
                health_status["components"]["feedback_system"] = "healthy"
                health_status["details"]["feedback_metrics"] = feedback_metrics
            except Exception as e:
                logger.warning(f"Failed to get feedback metrics: {str(e)}")
                health_status["components"]["feedback_system"] = "error"
                health_status["details"]["feedback_error"] = str(e)
        else:
            health_status["components"]["feedback_system"] = "disabled"
        
        # Set overall status
        if not is_healthy:
            health_status["status"] = "unhealthy"
            health_status["error"] = "One or more components are not available"
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=health_status
            )
        
        return health_status
    
    return router
