"""
Analytics Endpoints
"""

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, status

from app.startup import ApplicationState

logger = logging.getLogger(__name__)

router = APIRouter()


def create_analytics_router(app_state: ApplicationState) -> APIRouter:
    """Create analytics router with application state"""
    
    @router.get(
        "/analytics/popular",
        summary="Get popular queries",
        description="Get most popular queries in the specified time period"
    )
    async def get_popular_queries(
        limit: int = 10,
        days: int = 30
    ):
        """
        Get popular queries.
        
        Args:
            limit: Maximum number of queries to return (default: 10)
            days: Number of days to look back (default: 30)
            
        Returns:
            JSON with popular queries
        """
        if app_state.query_analytics is None or not app_state.query_analytics.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Analytics service is not available"
            )
        
        popular_queries = app_state.query_analytics.get_popular_queries(
            limit=limit,
            days=days
        )
        
        return {
            "popular_queries": popular_queries,
            "period_days": days,
            "total_queries": len(popular_queries)
        }

    @router.get(
        "/analytics/trending",
        summary="Get trending topics",
        description="Get trending topics based on recent query patterns"
    )
    async def get_trending_topics(
        limit: int = 10,
        days: int = 7
    ):
        """
        Get trending topics.
        
        Args:
            limit: Maximum number of topics to return (default: 10)
            days: Number of days to look back (default: 7)
            
        Returns:
            JSON with trending topics
        """
        if app_state.query_analytics is None or not app_state.query_analytics.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Analytics service is not available"
            )
        
        trending_topics = app_state.query_analytics.get_trending_topics(
            limit=limit,
            days=days
        )
        
        return {
            "trending_topics": trending_topics,
            "period_days": days,
            "total_topics": len(trending_topics)
        }

    @router.get(
        "/analytics/stats",
        summary="Get analytics statistics",
        description="Get overall analytics statistics"
    )
    async def get_analytics_stats():
        """
        Get analytics statistics.
        
        Returns:
            JSON with statistics
        """
        if app_state.query_analytics is None or not app_state.query_analytics.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Analytics service is not available"
            )
        
        stats = app_state.query_analytics.get_statistics()
        
        return stats

    @router.delete(
        "/analytics/cleanup",
        summary="Clean up old analytics data",
        description="Remove analytics data older than specified days"
    )
    async def cleanup_analytics(days: int = 90):
        """
        Clean up old analytics data.
        
        Args:
            days: Keep data from last N days (default: 90)
            
        Returns:
            JSON with cleanup results
        """
        if app_state.query_analytics is None or not app_state.query_analytics.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Analytics service is not available"
            )
        
        deleted_count = app_state.query_analytics.clear_old_data(days=days)
        
        return {
            "deleted_queries": deleted_count,
            "days": days,
            "message": f"Cleaned up analytics data older than {days} days"
        }
    
    return router
