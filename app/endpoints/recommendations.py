"""
Recommendations Endpoints
"""

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, status

from app.startup import ApplicationState

logger = logging.getLogger(__name__)

router = APIRouter()


def create_recommendations_router(app_state: ApplicationState) -> APIRouter:
    """Create recommendations router with application state"""
    
    @router.get(
        "/recommendations/popular",
        summary="Get popular recommendations",
        description="Get popular queries and topics that other farmers are asking about"
    )
    async def get_popular_recommendations(
        limit: int = 10,
        days: int = 30
    ):
        """
        Get popular recommendations based on what other farmers are asking.
        
        Args:
            limit: Maximum number of items to return per category (default: 10)
            days: Number of days to look back (default: 30)
            
        Returns:
            JSON with popular queries and trending topics
        """
        if app_state.query_analytics is None or not app_state.query_analytics.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Recommendation service is not available (analytics disabled)"
            )
        
        try:
            popular_queries = app_state.query_analytics.get_popular_queries(
                limit=limit,
                days=days
            )
            
            trending_topics = app_state.query_analytics.get_trending_topics(
                limit=limit,
                days=min(days, 14)
            )
            
            return {
                "popular_queries": popular_queries,
                "trending_topics": trending_topics,
                "period_days": days,
                "message": "Popular recommendations based on community queries"
            }
            
        except Exception as e:
            logger.error(f"Failed to get popular recommendations: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to retrieve popular recommendations: {str(e)}"
            )

    @router.get(
        "/recommendations/seasonal",
        summary="Get seasonal recommendations",
        description="Get seasonal alerts and preventive recommendations based on current season"
    )
    async def get_seasonal_recommendations(
        intent: Optional[str] = None
    ):
        """
        Get seasonal recommendations and alerts.
        
        Args:
            intent: Optional intent filter (disease, scheme, hybrid) for targeted recommendations
            
        Returns:
            JSON with seasonal recommendations
        """
        if app_state.seasonal_alerts is None or not app_state.seasonal_alerts.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Seasonal recommendations service is not available"
            )
        
        try:
            stats = app_state.seasonal_alerts.get_statistics()
            current_season = stats['current_season']
            
            query = ""
            if intent == "disease":
                query = "disease prevention"
            elif intent == "scheme":
                query = "government schemes"
            else:
                query = "farming advice"
            
            alerts = app_state.seasonal_alerts.get_seasonal_alerts(
                query=query,
                intent=intent if intent else "disease"
            )
            
            preventive_measures = []
            relevant_schemes = []
            
            for alert in alerts:
                if 'recommendations' in alert:
                    preventive_measures.extend(alert['recommendations'])
                if 'schemes' in alert:
                    relevant_schemes.extend(alert['schemes'])
            
            preventive_measures = list(dict.fromkeys(preventive_measures))
            relevant_schemes = list(dict.fromkeys(relevant_schemes))
            
            return {
                "current_season": current_season,
                "seasonal_alerts": alerts,
                "preventive_measures": preventive_measures[:5] if preventive_measures else [],
                "relevant_schemes": relevant_schemes[:3] if relevant_schemes else [],
                "message": f"Seasonal recommendations for {current_season} season"
            }
            
        except Exception as e:
            logger.error(f"Failed to get seasonal recommendations: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to retrieve seasonal recommendations: {str(e)}"
            )

    @router.get(
        "/recommendations/personalized/{session_id}",
        summary="Get personalized recommendations",
        description="Get personalized recommendations based on user's query history and patterns"
    )
    async def get_personalized_recommendations_endpoint(
        session_id: str,
        include_related_questions: bool = True
    ):
        """
        Get personalized recommendations for a specific session.
        
        Args:
            session_id: Session identifier
            include_related_questions: Whether to include related questions (default: True)
            
        Returns:
            JSON with personalized recommendations
        """
        if app_state.personalized_recommendations is None or not app_state.personalized_recommendations.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Personalized recommendations service is not available"
            )
        
        if app_state.session_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session manager not initialized"
            )
        
        try:
            session = app_state.session_manager.get_session(session_id)
            
            if session is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Session {session_id} not found or expired"
                )
            
            if not session.history:
                return {
                    "session_id": session_id,
                    "personalized_tips": [],
                    "user_profile": {
                        "crop_focus": "unknown",
                        "common_issues": [],
                        "primary_intent": "unknown",
                        "total_queries": 0
                    },
                    "related_questions": [],
                    "message": "No query history available for personalization"
                }
            
            session_history = [
                {
                    'query': turn.query,
                    'response': turn.response,
                    'intent': turn.intent
                }
                for turn in session.history
            ]
            
            last_turn = session.history[-1]
            last_query = last_turn.query
            last_intent = last_turn.intent
            
            personalized_tips = app_state.personalized_recommendations.generate_recommendations(
                session_history=session_history,
                current_query=last_query,
                current_intent=last_intent
            )
            
            crop_focus = app_state.personalized_recommendations._identify_crop_focus(
                session_history,
                last_query
            )
            
            common_issues = app_state.personalized_recommendations._identify_common_issues(
                session_history,
                last_query
            )
            
            query_patterns = app_state.personalized_recommendations._analyze_query_patterns(
                session_history,
                last_intent
            )
            
            user_profile = {
                "crop_focus": crop_focus,
                "common_issues": common_issues,
                "primary_intent": query_patterns['primary_intent'],
                "total_queries": query_patterns['total_queries'],
                "intent_distribution": query_patterns['intent_distribution']
            }
            
            related_questions_list = []
            if include_related_questions and app_state.related_questions_generator:
                try:
                    topics = None
                    if app_state.query_analytics and app_state.query_analytics.is_enabled():
                        topics_tuples = app_state.query_analytics._extract_topics(last_query, last_intent)
                        topics = [topic for topic, _ in topics_tuples]
                    
                    related_questions_list = app_state.related_questions_generator.generate_related_questions(
                        query=last_query,
                        intent=last_intent,
                        topics=topics
                    )
                except Exception as rq_error:
                    logger.warning(f"Failed to generate related questions: {str(rq_error)}")
            
            return {
                "session_id": session_id,
                "personalized_tips": personalized_tips,
                "user_profile": user_profile,
                "related_questions": related_questions_list if related_questions_list else [],
                "message": f"Personalized recommendations based on {len(session_history)} queries"
            }
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to get personalized recommendations: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to retrieve personalized recommendations: {str(e)}"
            )
    
    return router
