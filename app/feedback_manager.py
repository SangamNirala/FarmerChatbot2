"""
Feedback Manager for Agriculture Chatbot RAG System
Stores and retrieves user feedback for continuous improvement.
"""

import sqlite3
import logging
import os
from datetime import datetime
from typing import Optional, List, Dict, Any
from pathlib import Path
import uuid

logger = logging.getLogger(__name__)


class FeedbackManager:
    """
    Manages user feedback storage and retrieval.
    
    Stores feedback in SQLite database with schema:
    - feedback_id: Unique identifier for feedback entry
    - session_id: Session identifier linking to conversation
    - query_id: Query identifier linking to specific response
    - rating: User rating (1-5 stars)
    - feedback_text: Optional detailed feedback from user
    - helpful: Boolean indicating if response was helpful
    - timestamp: When feedback was submitted
    """
    
    def __init__(self, db_path: str = "./data/feedback.db", enabled: bool = True):
        """
        Initialize FeedbackManager.
        
        Args:
            db_path: Path to SQLite database file
            enabled: Whether feedback collection is enabled
        """
        self.db_path = db_path
        self.enabled = enabled
        
        if not self.enabled:
            logger.info("Feedback collection is disabled")
            return
        
        # Create data directory if it doesn't exist
        db_dir = os.path.dirname(db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir)
            logger.info(f"Created directory for feedback database: {db_dir}")
        
        # Initialize database
        self._init_database()
        logger.info(f"FeedbackManager initialized with database: {db_path}")
    
    def _init_database(self):
        """Initialize SQLite database with feedback schema."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create feedback table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    query_id TEXT NOT NULL,
                    rating INTEGER NOT NULL CHECK(rating >= 1 AND rating <= 5),
                    feedback_text TEXT,
                    helpful BOOLEAN NOT NULL,
                    intent TEXT,
                    timestamp TEXT NOT NULL,
                    UNIQUE(session_id, query_id)
                )
            """)
            
            # Create indexes for common queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_session_id 
                ON feedback(session_id)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_query_id 
                ON feedback(query_id)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_rating 
                ON feedback(rating)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_helpful 
                ON feedback(helpful)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_timestamp 
                ON feedback(timestamp)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_intent 
                ON feedback(intent)
            """)
            
            conn.commit()
            conn.close()
            
            logger.info("Feedback database initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize feedback database: {str(e)}")
            raise
    
    def store_feedback(
        self,
        session_id: str,
        query_id: str,
        rating: int,
        helpful: bool,
        feedback_text: Optional[str] = None,
        intent: Optional[str] = None
    ) -> str:
        """
        Store user feedback in database.
        
        Args:
            session_id: Session identifier
            query_id: Query identifier
            rating: User rating (1-5)
            helpful: Whether response was helpful
            feedback_text: Optional detailed feedback
            intent: Optional intent type (disease, scheme, hybrid)
            
        Returns:
            feedback_id: Unique identifier for stored feedback
            
        Raises:
            ValueError: If rating is not between 1-5
            RuntimeError: If feedback storage fails
        """
        if not self.enabled:
            logger.warning("Feedback collection is disabled, skipping storage")
            return ""
        
        # Validate rating
        if not 1 <= rating <= 5:
            raise ValueError(f"Rating must be between 1 and 5, got {rating}")
        
        # Generate unique feedback ID
        feedback_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Insert feedback (will fail if duplicate session_id + query_id)
            cursor.execute("""
                INSERT INTO feedback 
                (feedback_id, session_id, query_id, rating, feedback_text, helpful, intent, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (feedback_id, session_id, query_id, rating, feedback_text, helpful, intent, timestamp))
            
            conn.commit()
            conn.close()
            
            logger.info(
                f"Stored feedback: feedback_id={feedback_id}, "
                f"session_id={session_id}, query_id={query_id}, "
                f"rating={rating}, helpful={helpful}, intent={intent}"
            )
            
            return feedback_id
            
        except sqlite3.IntegrityError as e:
            logger.warning(
                f"Duplicate feedback for session_id={session_id}, "
                f"query_id={query_id}: {str(e)}"
            )
            raise ValueError(
                f"Feedback already exists for session {session_id} and query {query_id}"
            )
        except Exception as e:
            logger.error(f"Failed to store feedback: {str(e)}")
            raise RuntimeError(f"Failed to store feedback: {str(e)}")
    
    def get_feedback_by_id(self, feedback_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve feedback by feedback ID.
        
        Args:
            feedback_id: Unique feedback identifier
            
        Returns:
            Dictionary with feedback data or None if not found
        """
        if not self.enabled:
            return None
        
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM feedback WHERE feedback_id = ?
            """, (feedback_id,))
            
            row = cursor.fetchone()
            conn.close()
            
            if row:
                return dict(row)
            return None
            
        except Exception as e:
            logger.error(f"Failed to retrieve feedback: {str(e)}")
            return None
    
    def get_feedback_by_session(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Retrieve all feedback for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            List of feedback dictionaries
        """
        if not self.enabled:
            return []
        
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM feedback 
                WHERE session_id = ?
                ORDER BY timestamp DESC
            """, (session_id,))
            
            rows = cursor.fetchall()
            conn.close()
            
            return [dict(row) for row in rows]
            
        except Exception as e:
            logger.error(f"Failed to retrieve session feedback: {str(e)}")
            return []
    
    def get_feedback_by_query(self, query_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve feedback for a specific query.
        
        Args:
            query_id: Query identifier
            
        Returns:
            Dictionary with feedback data or None if not found
        """
        if not self.enabled:
            return None
        
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM feedback WHERE query_id = ?
            """, (query_id,))
            
            row = cursor.fetchone()
            conn.close()
            
            if row:
                return dict(row)
            return None
            
        except Exception as e:
            logger.error(f"Failed to retrieve query feedback: {str(e)}")
            return None
    
    def get_all_feedback(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Retrieve all feedback entries.
        
        Args:
            limit: Maximum number of entries to return
            
        Returns:
            List of feedback dictionaries
        """
        if not self.enabled:
            return []
        
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM feedback 
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))
            
            rows = cursor.fetchall()
            conn.close()
            
            return [dict(row) for row in rows]
            
        except Exception as e:
            logger.error(f"Failed to retrieve all feedback: {str(e)}")
            return []
    
    def get_low_rated_feedback(
        self, 
        max_rating: int = 2, 
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Retrieve low-rated feedback for improvement analysis.
        
        Args:
            max_rating: Maximum rating to consider (inclusive)
            limit: Maximum number of entries to return
            
        Returns:
            List of low-rated feedback dictionaries
        """
        if not self.enabled:
            return []
        
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT * FROM feedback 
                WHERE rating <= ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (max_rating, limit))
            
            rows = cursor.fetchall()
            conn.close()
            
            return [dict(row) for row in rows]
            
        except Exception as e:
            logger.error(f"Failed to retrieve low-rated feedback: {str(e)}")
            return []
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get feedback statistics.
        
        Returns:
            Dictionary with statistics:
            - total_feedback: Total number of feedback entries
            - average_rating: Average rating across all feedback
            - helpful_count: Number of helpful responses
            - unhelpful_count: Number of unhelpful responses
            - rating_distribution: Count of each rating (1-5)
        """
        if not self.enabled:
            return {
                "enabled": False,
                "total_feedback": 0,
                "average_rating": 0.0,
                "helpful_count": 0,
                "unhelpful_count": 0,
                "rating_distribution": {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
            }
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Total feedback count
            cursor.execute("SELECT COUNT(*) FROM feedback")
            total_feedback = cursor.fetchone()[0]
            
            # Average rating
            cursor.execute("SELECT AVG(rating) FROM feedback")
            avg_rating = cursor.fetchone()[0] or 0.0
            
            # Helpful counts
            cursor.execute("SELECT COUNT(*) FROM feedback WHERE helpful = 1")
            helpful_count = cursor.fetchone()[0]
            
            cursor.execute("SELECT COUNT(*) FROM feedback WHERE helpful = 0")
            unhelpful_count = cursor.fetchone()[0]
            
            # Rating distribution
            rating_distribution = {}
            for rating in range(1, 6):
                cursor.execute("SELECT COUNT(*) FROM feedback WHERE rating = ?", (rating,))
                rating_distribution[rating] = cursor.fetchone()[0]
            
            conn.close()
            
            return {
                "enabled": True,
                "total_feedback": total_feedback,
                "average_rating": round(avg_rating, 2),
                "helpful_count": helpful_count,
                "unhelpful_count": unhelpful_count,
                "rating_distribution": rating_distribution
            }
            
        except Exception as e:
            logger.error(f"Failed to get feedback statistics: {str(e)}")
            return {
                "enabled": True,
                "error": str(e),
                "total_feedback": 0,
                "average_rating": 0.0,
                "helpful_count": 0,
                "unhelpful_count": 0,
                "rating_distribution": {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
            }
    
    def get_average_rating_by_intent(
        self,
        analytics_db_path: str = "./data/analytics.db"
    ) -> Dict[str, Any]:
        """
        Calculate average rating per intent type.
        
        This method calculates average ratings for each intent type (disease, scheme, hybrid)
        using the intent field stored in the feedback table.
        
        Args:
            analytics_db_path: Path to query analytics database (kept for compatibility)
            
        Returns:
            Dictionary mapping intent type to average rating and feedback count
            Example: {"disease": {"average_rating": 4.2, "feedback_count": 50}, ...}
        """
        if not self.enabled:
            return {}
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Calculate average rating by intent from feedback table
            cursor.execute("""
                SELECT 
                    intent,
                    AVG(rating) as avg_rating,
                    COUNT(*) as feedback_count
                FROM feedback
                WHERE intent IS NOT NULL
                GROUP BY intent
            """)
            
            results = cursor.fetchall()
            conn.close()
            
            # Build result dictionary
            ratings_by_intent = {}
            for row in results:
                intent = row[0]
                avg_rating = row[1]
                count = row[2]
                ratings_by_intent[intent] = {
                    "average_rating": round(avg_rating, 2),
                    "feedback_count": count
                }
            
            logger.debug(f"Calculated ratings by intent: {ratings_by_intent}")
            return ratings_by_intent
            
        except Exception as e:
            logger.error(f"Failed to calculate ratings by intent: {str(e)}")
            return {}
    
    def get_most_helpful_responses(
        self,
        limit: int = 10,
        min_rating: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Identify most helpful responses based on ratings and helpful flag.
        
        Returns responses that have:
        - High ratings (>= min_rating)
        - Marked as helpful
        - Sorted by rating (descending) and timestamp (recent first)
        
        Args:
            limit: Maximum number of responses to return
            min_rating: Minimum rating to consider (default: 4)
            
        Returns:
            List of dictionaries with feedback data for most helpful responses
        """
        if not self.enabled:
            return []
        
        try:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            
            cursor.execute("""
                SELECT 
                    feedback_id,
                    session_id,
                    query_id,
                    rating,
                    feedback_text,
                    helpful,
                    timestamp
                FROM feedback
                WHERE rating >= ? AND helpful = 1
                ORDER BY rating DESC, timestamp DESC
                LIMIT ?
            """, (min_rating, limit))
            
            rows = cursor.fetchall()
            conn.close()
            
            helpful_responses = [dict(row) for row in rows]
            
            logger.debug(f"Found {len(helpful_responses)} most helpful responses")
            return helpful_responses
            
        except Exception as e:
            logger.error(f"Failed to get most helpful responses: {str(e)}")
            return []
    
    def get_common_issues(
        self,
        limit: int = 10,
        min_occurrences: int = 2
    ) -> List[Dict[str, Any]]:
        """
        Track common issues from feedback_text.
        
        Analyzes feedback text to identify recurring themes, problems, or keywords
        mentioned by users. This helps identify areas for improvement.
        
        Args:
            limit: Maximum number of common issues to return
            min_occurrences: Minimum number of times a keyword must appear
            
        Returns:
            List of dictionaries with common keywords/phrases and their frequencies
        """
        if not self.enabled:
            return []
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get all feedback text entries (non-null)
            cursor.execute("""
                SELECT feedback_text, rating, helpful
                FROM feedback
                WHERE feedback_text IS NOT NULL AND feedback_text != ''
            """)
            
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return []
            
            # Extract keywords from feedback text
            # Focus on negative feedback (rating <= 3 or not helpful)
            negative_keywords = []
            positive_keywords = []
            
            # Common issue keywords to look for
            issue_patterns = [
                'wrong', 'incorrect', 'not helpful', 'unclear', 'confusing',
                'missing', 'incomplete', 'error', 'problem', 'issue',
                'doesn\'t work', 'not working', 'failed', 'slow', 'timeout',
                'irrelevant', 'not relevant', 'off topic', 'not accurate',
                'outdated', 'old information', 'need more', 'too short',
                'too long', 'complicated', 'difficult', 'hard to understand'
            ]
            
            positive_patterns = [
                'helpful', 'good', 'great', 'excellent', 'perfect',
                'clear', 'accurate', 'detailed', 'comprehensive', 'useful',
                'thank', 'thanks', 'appreciate', 'exactly', 'what i needed'
            ]
            
            for row in rows:
                feedback_text = row[0].lower()
                rating = row[1]
                helpful = row[2]
                
                # Categorize as negative or positive feedback
                is_negative = rating <= 3 or not helpful
                
                if is_negative:
                    # Look for issue patterns in negative feedback
                    for pattern in issue_patterns:
                        if pattern in feedback_text:
                            negative_keywords.append(pattern)
                else:
                    # Look for positive patterns
                    for pattern in positive_patterns:
                        if pattern in feedback_text:
                            positive_keywords.append(pattern)
            
            # Count keyword frequencies
            from collections import Counter
            negative_counter = Counter(negative_keywords)
            positive_counter = Counter(positive_keywords)
            
            # Build common issues list (focus on negative feedback)
            common_issues = []
            
            for keyword, count in negative_counter.most_common(limit):
                if count >= min_occurrences:
                    common_issues.append({
                        'keyword': keyword,
                        'frequency': count,
                        'sentiment': 'negative',
                        'category': 'issue'
                    })
            
            # Add top positive feedback themes for context
            for keyword, count in positive_counter.most_common(5):
                if count >= min_occurrences:
                    common_issues.append({
                        'keyword': keyword,
                        'frequency': count,
                        'sentiment': 'positive',
                        'category': 'strength'
                    })
            
            logger.debug(f"Identified {len(common_issues)} common themes in feedback")
            return common_issues
            
        except Exception as e:
            logger.error(f"Failed to get common issues: {str(e)}")
            return []
    
    def get_comprehensive_analytics(
        self,
        analytics_db_path: str = "./data/analytics.db"
    ) -> Dict[str, Any]:
        """
        Get comprehensive feedback analytics combining all metrics.
        
        This method provides a complete analytics dashboard including:
        - Overall statistics
        - Ratings by intent type
        - Most helpful responses
        - Common issues from feedback
        - Low-rated feedback summary
        
        Args:
            analytics_db_path: Path to query analytics database
            
        Returns:
            Dictionary with comprehensive analytics data
        """
        if not self.enabled:
            return {
                "enabled": False,
                "message": "Feedback analytics is disabled"
            }
        
        try:
            # Get overall statistics
            overall_stats = self.get_statistics()
            
            # Get ratings by intent
            ratings_by_intent = self.get_average_rating_by_intent(analytics_db_path)
            
            # Get most helpful responses
            most_helpful = self.get_most_helpful_responses(limit=5)
            
            # Get common issues
            common_issues = self.get_common_issues(limit=10)
            
            # Get low-rated feedback summary
            low_rated = self.get_low_rated_feedback(max_rating=2, limit=10)
            low_rated_summary = {
                "count": len(low_rated),
                "recent_examples": [
                    {
                        "query_id": item["query_id"],
                        "rating": item["rating"],
                        "feedback_text": item["feedback_text"][:100] if item["feedback_text"] else None,
                        "timestamp": item["timestamp"]
                    }
                    for item in low_rated[:5]
                ]
            }
            
            # Compile comprehensive analytics
            analytics = {
                "enabled": True,
                "overall_statistics": overall_stats,
                "ratings_by_intent": ratings_by_intent,
                "most_helpful_responses": {
                    "count": len(most_helpful),
                    "examples": [
                        {
                            "query_id": item["query_id"],
                            "rating": item["rating"],
                            "feedback_text": item["feedback_text"][:100] if item["feedback_text"] else None,
                            "timestamp": item["timestamp"]
                        }
                        for item in most_helpful[:5]
                    ]
                },
                "common_issues": common_issues,
                "low_rated_summary": low_rated_summary,
                "insights": self._generate_insights(
                    overall_stats,
                    ratings_by_intent,
                    common_issues,
                    low_rated_summary
                )
            }
            
            logger.info("Generated comprehensive feedback analytics")
            return analytics
            
        except Exception as e:
            logger.error(f"Failed to get comprehensive analytics: {str(e)}")
            return {
                "enabled": True,
                "error": str(e),
                "message": "Failed to generate analytics"
            }
    
    def _generate_insights(
        self,
        overall_stats: Dict[str, Any],
        ratings_by_intent: Dict[str, Any],
        common_issues: List[Dict[str, Any]],
        low_rated_summary: Dict[str, Any]
    ) -> List[str]:
        """
        Generate actionable insights from analytics data.
        
        Args:
            overall_stats: Overall feedback statistics
            ratings_by_intent: Ratings broken down by intent
            common_issues: Common themes in feedback
            low_rated_summary: Summary of low-rated feedback
            
        Returns:
            List of insight strings
        """
        insights = []
        
        # Overall rating insight
        avg_rating = overall_stats.get("average_rating", 0)
        if avg_rating >= 4.0:
            insights.append(f"✓ Strong overall satisfaction with average rating of {avg_rating}/5.0")
        elif avg_rating >= 3.0:
            insights.append(f"⚠ Moderate satisfaction with average rating of {avg_rating}/5.0 - room for improvement")
        else:
            insights.append(f"⚠ Low satisfaction with average rating of {avg_rating}/5.0 - immediate attention needed")
        
        # Intent-specific insights
        if ratings_by_intent:
            best_intent = max(ratings_by_intent.items(), key=lambda x: x[1].get("average_rating", 0))
            worst_intent = min(ratings_by_intent.items(), key=lambda x: x[1].get("average_rating", 0))
            
            insights.append(
                f"✓ Best performing intent: {best_intent[0]} "
                f"({best_intent[1].get('average_rating', 0)}/5.0)"
            )
            
            if worst_intent[1].get("average_rating", 0) < 3.5:
                insights.append(
                    f"⚠ {worst_intent[0]} intent needs improvement "
                    f"({worst_intent[1].get('average_rating', 0)}/5.0)"
                )
        
        # Common issues insight
        negative_issues = [issue for issue in common_issues if issue.get("sentiment") == "negative"]
        if negative_issues:
            top_issue = negative_issues[0]
            insights.append(
                f"⚠ Most common issue: '{top_issue['keyword']}' "
                f"(mentioned {top_issue['frequency']} times)"
            )
        
        # Low-rated feedback insight
        low_rated_count = low_rated_summary.get("count", 0)
        total_feedback = overall_stats.get("total_feedback", 1)
        if low_rated_count > 0:
            low_rated_percentage = (low_rated_count / total_feedback) * 100
            if low_rated_percentage > 20:
                insights.append(
                    f"⚠ {low_rated_percentage:.1f}% of feedback is low-rated (≤2 stars) - "
                    f"review these responses for improvement opportunities"
                )
        
        # Helpful ratio insight
        helpful_count = overall_stats.get("helpful_count", 0)
        unhelpful_count = overall_stats.get("unhelpful_count", 0)
        if helpful_count + unhelpful_count > 0:
            helpful_ratio = helpful_count / (helpful_count + unhelpful_count)
            if helpful_ratio >= 0.8:
                insights.append(f"✓ High helpfulness ratio: {helpful_ratio*100:.1f}% of responses marked helpful")
            elif helpful_ratio < 0.6:
                insights.append(f"⚠ Low helpfulness ratio: {helpful_ratio*100:.1f}% - responses may not be meeting user needs")
        
        return insights


    def get_low_rated_queries_with_patterns(
        self,
        max_rating: int = 2,
        limit: int = 50,
        analytics_db_path: str = "./data/analytics.db"
    ) -> Dict[str, Any]:
        """
        Get low-rated queries with pattern analysis for improvement.
        
        This method identifies queries that received low ratings and analyzes
        patterns to help identify areas for improvement.
        
        Args:
            max_rating: Maximum rating to consider (inclusive)
            limit: Maximum number of entries to return
            analytics_db_path: Path to query analytics database
            
        Returns:
            Dictionary with low-rated queries and pattern analysis
        """
        if not self.enabled:
            return {
                "enabled": False,
                "low_rated_queries": [],
                "patterns": {},
                "recommendations": []
            }
        
        try:
            # Get low-rated feedback
            low_rated = self.get_low_rated_feedback(max_rating=max_rating, limit=limit)
            
            if not low_rated:
                return {
                    "enabled": True,
                    "low_rated_queries": [],
                    "patterns": {
                        "by_intent": {},
                        "by_rating": {},
                        "common_issues": []
                    },
                    "recommendations": ["No low-rated queries found - system is performing well!"]
                }
            
            # Analyze patterns
            patterns = {
                "by_intent": {},
                "by_rating": {},
                "common_issues": []
            }
            
            # Group by intent
            for item in low_rated:
                intent = item.get("intent", "unknown")
                if intent not in patterns["by_intent"]:
                    patterns["by_intent"][intent] = 0
                patterns["by_intent"][intent] += 1
            
            # Group by rating
            for item in low_rated:
                rating = item.get("rating", 0)
                if rating not in patterns["by_rating"]:
                    patterns["by_rating"][rating] = 0
                patterns["by_rating"][rating] += 1
            
            # Extract common issues from feedback text
            issue_keywords = []
            for item in low_rated:
                feedback_text = item.get("feedback_text", "")
                if feedback_text:
                    text_lower = feedback_text.lower()
                    # Check for common issue indicators
                    if "wrong" in text_lower or "incorrect" in text_lower:
                        issue_keywords.append("incorrect_information")
                    if "unclear" in text_lower or "confusing" in text_lower:
                        issue_keywords.append("unclear_response")
                    if "incomplete" in text_lower or "missing" in text_lower:
                        issue_keywords.append("incomplete_information")
                    if "irrelevant" in text_lower or "not relevant" in text_lower:
                        issue_keywords.append("irrelevant_response")
                    if "slow" in text_lower or "timeout" in text_lower:
                        issue_keywords.append("performance_issue")
            
            # Count issue frequencies
            from collections import Counter
            issue_counter = Counter(issue_keywords)
            patterns["common_issues"] = [
                {"issue": issue, "count": count}
                for issue, count in issue_counter.most_common(10)
            ]
            
            # Generate recommendations
            recommendations = self._generate_improvement_recommendations(
                low_rated,
                patterns
            )
            
            # Format low-rated queries for response
            formatted_queries = []
            for item in low_rated[:20]:  # Limit to top 20 for response
                formatted_queries.append({
                    "query_id": item["query_id"],
                    "session_id": item["session_id"],
                    "rating": item["rating"],
                    "helpful": item["helpful"],
                    "feedback_text": item["feedback_text"][:200] if item["feedback_text"] else None,
                    "intent": item.get("intent"),
                    "timestamp": item["timestamp"]
                })
            
            return {
                "enabled": True,
                "total_low_rated": len(low_rated),
                "low_rated_queries": formatted_queries,
                "patterns": patterns,
                "recommendations": recommendations
            }
            
        except Exception as e:
            logger.error(f"Failed to get low-rated queries with patterns: {str(e)}")
            return {
                "enabled": True,
                "error": str(e),
                "low_rated_queries": [],
                "patterns": {},
                "recommendations": []
            }
    
    def _generate_improvement_recommendations(
        self,
        low_rated: List[Dict[str, Any]],
        patterns: Dict[str, Any]
    ) -> List[str]:
        """
        Generate actionable recommendations based on low-rated feedback.
        
        Args:
            low_rated: List of low-rated feedback entries
            patterns: Analyzed patterns from low-rated feedback
            
        Returns:
            List of recommendation strings
        """
        recommendations = []
        
        # Intent-based recommendations
        by_intent = patterns.get("by_intent", {})
        if by_intent:
            worst_intent = max(by_intent.items(), key=lambda x: x[1])
            if worst_intent[1] >= 3:
                recommendations.append(
                    f"⚠ Focus on improving {worst_intent[0]} intent responses "
                    f"({worst_intent[1]} low-rated queries)"
                )
        
        # Issue-based recommendations
        common_issues = patterns.get("common_issues", [])
        if common_issues:
            top_issue = common_issues[0]
            issue_name = top_issue["issue"].replace("_", " ").title()
            recommendations.append(
                f"⚠ Address {issue_name} - mentioned in {top_issue['count']} low-rated responses"
            )
        
        # Rating distribution recommendations
        by_rating = patterns.get("by_rating", {})
        if 1 in by_rating and by_rating[1] >= 5:
            recommendations.append(
                f"⚠ Critical: {by_rating[1]} responses rated 1-star - immediate review needed"
            )
        
        # Unhelpful responses
        unhelpful_count = sum(1 for item in low_rated if not item.get("helpful", True))
        if unhelpful_count > len(low_rated) * 0.7:
            recommendations.append(
                f"⚠ {unhelpful_count}/{len(low_rated)} low-rated responses marked unhelpful - "
                "review response generation quality"
            )
        
        # General recommendations
        if len(low_rated) > 20:
            recommendations.append(
                "⚠ High volume of low-rated queries - consider reviewing retrieval and "
                "response generation pipelines"
            )
        
        if not recommendations:
            recommendations.append(
                "✓ Low-rated query volume is manageable - continue monitoring"
            )
        
        return recommendations
    
    def get_feedback_metrics_summary(self) -> Dict[str, Any]:
        """
        Get summary of feedback metrics for health check endpoint.
        
        Returns:
            Dictionary with key feedback metrics
        """
        if not self.enabled:
            return {
                "enabled": False,
                "status": "disabled"
            }
        
        try:
            stats = self.get_statistics()
            
            # Calculate health indicators
            total_feedback = stats.get("total_feedback", 0)
            avg_rating = stats.get("average_rating", 0)
            helpful_count = stats.get("helpful_count", 0)
            unhelpful_count = stats.get("unhelpful_count", 0)
            
            # Determine health status
            if total_feedback == 0:
                status = "no_data"
                health_score = 0
            else:
                # Calculate health score (0-100)
                rating_score = (avg_rating / 5.0) * 50  # 50% weight on rating
                helpful_ratio = helpful_count / (helpful_count + unhelpful_count) if (helpful_count + unhelpful_count) > 0 else 0
                helpful_score = helpful_ratio * 50  # 50% weight on helpful ratio
                health_score = rating_score + helpful_score
                
                # Determine status
                if health_score >= 80:
                    status = "excellent"
                elif health_score >= 60:
                    status = "good"
                elif health_score >= 40:
                    status = "fair"
                else:
                    status = "needs_improvement"
            
            # Get low-rated count
            low_rated = self.get_low_rated_feedback(max_rating=2, limit=1000)
            low_rated_count = len(low_rated)
            low_rated_percentage = (low_rated_count / total_feedback * 100) if total_feedback > 0 else 0
            
            return {
                "enabled": True,
                "status": status,
                "health_score": round(health_score, 1),
                "total_feedback": total_feedback,
                "average_rating": avg_rating,
                "helpful_ratio": round(helpful_ratio * 100, 1) if total_feedback > 0 else 0,
                "low_rated_count": low_rated_count,
                "low_rated_percentage": round(low_rated_percentage, 1),
                "needs_attention": status in ["fair", "needs_improvement"] or low_rated_percentage > 20
            }
            
        except Exception as e:
            logger.error(f"Failed to get feedback metrics summary: {str(e)}")
            return {
                "enabled": True,
                "status": "error",
                "error": str(e)
            }


def create_feedback_manager(
    db_path: str = "./data/feedback.db",
    enabled: bool = True
) -> FeedbackManager:
    """
    Factory function to create FeedbackManager instance.
    
    Args:
        db_path: Path to SQLite database file
        enabled: Whether feedback collection is enabled
        
    Returns:
        FeedbackManager instance
    """
    return FeedbackManager(db_path=db_path, enabled=enabled)
