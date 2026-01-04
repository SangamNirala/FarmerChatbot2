"""
Session Management Endpoints
"""

import logging
from datetime import datetime
from fastapi import APIRouter, HTTPException, status

from app.startup import ApplicationState

logger = logging.getLogger(__name__)

router = APIRouter()


def create_sessions_router(app_state: ApplicationState) -> APIRouter:
    """Create session management router with application state"""
    
    @router.post(
        "/sessions",
        summary="Create new conversation session",
        description="Create a new session for multi-turn conversations"
    )
    async def create_session():
        """
        Create a new conversation session.
        
        Returns:
            JSON with new session_id
        """
        if app_state.session_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session manager not initialized"
            )
        
        session_id = app_state.session_manager.create_session()
        
        return {
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "message": "New conversation session created"
        }

    @router.get(
        "/sessions",
        summary="List all active sessions",
        description="Get list of all active conversation sessions"
    )
    async def list_sessions():
        """
        List all active conversation sessions.
        
        Returns:
            JSON with list of sessions
        """
        if app_state.session_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session manager not initialized"
            )
        
        sessions = app_state.session_manager.list_sessions()
        
        return {
            "sessions": sessions,
            "total": len(sessions)
        }

    @router.get(
        "/sessions/{session_id}",
        summary="Get session details",
        description="Get details and conversation history for a specific session"
    )
    async def get_session(session_id: str):
        """
        Get details for a specific session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            JSON with session details and history
            
        Raises:
            HTTPException: 404 if session not found
        """
        if app_state.session_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session manager not initialized"
            )
        
        session = app_state.session_manager.get_session(session_id)
        
        if session is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found or expired"
            )
        
        return session.to_dict()

    @router.delete(
        "/sessions/{session_id}",
        summary="Delete session",
        description="Delete a conversation session and its history"
    )
    async def delete_session(session_id: str):
        """
        Delete a conversation session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            JSON confirmation message
            
        Raises:
            HTTPException: 404 if session not found
        """
        if app_state.session_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session manager not initialized"
            )
        
        success = app_state.session_manager.delete_session(session_id)
        
        if not success:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Session {session_id} not found"
            )
        
        return {
            "message": "Session deleted successfully",
            "session_id": session_id
        }

    @router.get(
        "/sessions/stats",
        summary="Get session statistics",
        description="Get statistics about active sessions"
    )
    async def get_session_stats():
        """
        Get session manager statistics.
        
        Returns:
            JSON with statistics
        """
        if app_state.session_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session manager not initialized"
            )
        
        return app_state.session_manager.get_stats()
    
    return router
