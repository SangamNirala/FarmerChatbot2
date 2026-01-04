"""
FastAPI Backend for Agriculture Chatbot RAG System
Provides REST API endpoints for farmer queries with intelligent routing.
Requirements: 6.1, 6.2, 6.3, 6.4, 6.5, 6.6, 6.7
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.startup import ApplicationState, initialize_application
from app.endpoints.health import create_health_router
from app.endpoints.query import create_query_router
from app.endpoints.sessions import create_sessions_router
from app.endpoints.analytics import create_analytics_router
from app.endpoints.recommendations import create_recommendations_router
from app.endpoints.feedback import create_feedback_router
from app.endpoints.voice import create_voice_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global application state
app_state: ApplicationState = None


# Lifespan context manager for startup/shutdown events

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for FastAPI application.
    
    Handles startup and shutdown events:
    - Startup: Load vector stores and initialize components
    - Shutdown: Cleanup resources
    
    Implements Requirement 6.1: Startup event handler to load vector stores.
    Implements Requirements 9.1, 9.2, 9.3, 9.5, 9.6: Configuration validation.
    """
    global app_state
    
    # Startup: Initialize components
    try:
        app_state = initialize_application()
        
        # Register routers after app_state is initialized
        health_router = create_health_router(app_state)
        app.include_router(health_router, tags=["Health"])
        
        query_router = create_query_router(app_state)
        app.include_router(query_router, tags=["Query"])
        
        sessions_router = create_sessions_router(app_state)
        app.include_router(sessions_router, tags=["Sessions"])
        
        analytics_router = create_analytics_router(app_state)
        app.include_router(analytics_router, prefix="/analytics", tags=["Analytics"])
        
        recommendations_router = create_recommendations_router(app_state)
        app.include_router(recommendations_router, prefix="/recommendations", tags=["Recommendations"])
        
        feedback_router = create_feedback_router(app_state)
        app.include_router(feedback_router, tags=["Feedback"])
        
        voice_router = create_voice_router(app_state)
        app.include_router(voice_router, tags=["Voice"])
        
        logger.info("✓ All routers registered successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize application: {str(e)}")
        raise
    
    # Yield control to the application
    yield
    
    # Shutdown: Cleanup
    logger.info("Shutting down Agriculture Chatbot RAG System...")
    logger.info("✓ Shutdown complete")


# Create FastAPI application

app = FastAPI(
    title="Agriculture Chatbot RAG API",
    description=(
        "Intelligent chatbot backend for citrus farmers. "
        "Provides information about citrus diseases and government agricultural schemes "
        "using Retrieval Augmented Generation (RAG) with LangChain/LangGraph."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# CORS Middleware Configuration

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Routers will be registered in the lifespan startup event
# This ensures app_state is initialized before routers are created


# Custom exception handlers

@app.exception_handler(ValueError)
async def value_error_handler(request, exc):
    """Handle validation errors (HTTP 400)."""
    logger.warning(f"Validation error: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "success": False,
            "error": f"Invalid request: {str(exc)}"
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle unexpected errors (HTTP 500)."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "error": "An internal server error occurred. Please try again later."
        }
    )


# Run the application (for development)
if __name__ == "__main__":
    import uvicorn
    from app.config import get_config
    
    # Load configuration for host and port
    config = get_config()
    host = config.get("HOST", "0.0.0.0")
    port = config.get_int("PORT", 8002)
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=False,
        log_level="info"
    )
