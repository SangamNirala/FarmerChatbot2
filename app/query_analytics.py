"""
Query Analytics Module for Agriculture Chatbot RAG System

This module tracks query patterns, popular topics, and trending agricultural issues
to help understand user needs and improve the system.

Task: 27.1 - Implement Query Analytics
Enhancement: Understand user needs
"""

import sqlite3
import logging
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter
import json
import re
from threading import Lock

logger = logging.getLogger(__name__)


class QueryAnalytics:
    """
    Query Analytics system for tracking and analyzing farmer queries.
    
    Features:
    - Track all queries with metadata (intent, confidence, timestamp)
    - Identify popular queries and topics
    - Detect trending agricultural issues
    - Store query frequency and patterns
    - Thread-safe database operations
    
    Storage: SQLite database for persistence
    """
    
    def __init__(self, db_path: str = "./data/analytics.db", enabled: bool = True):
        """
        Initialize Query Analytics system.
        
        Args:
            db_path: Path to SQLite database file
            enabled: Whether analytics tracking is enabled
        """
        self.db_path = db_path
        self.enabled = enabled
        self._lock = Lock()
        
        if not self.enabled:
            logger.info("Query analytics disabled")
            return
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        # Initialize database
        self._init_database()
        
        logger.info(f"Query analytics initialized (database: {db_path})")
    
    def _init_database(self):
        """Initialize SQLite database with required tables."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create queries table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS queries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_text TEXT NOT NULL,
                    normalized_query TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    confidence REAL,
                    session_id TEXT,
                    language TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    response_length INTEGER,
                    processing_time_ms INTEGER
                )
            """)
            
            # Create topics table for extracted topics/keywords
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS topics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query_id INTEGER NOT NULL,
                    topic TEXT NOT NULL,
                    topic_type TEXT,
                    FOREIGN KEY (query_id) REFERENCES queries(id)
                )
            """)
            
            # Create indexes for faster queries
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_queries_timestamp 
                ON queries(timestamp)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_queries_intent 
                ON queries(intent)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_queries_normalized 
                ON queries(normalized_query)
            """)
            
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_topics_topic 
                ON topics(topic)
            """)
            
            conn.commit()
            conn.close()
            
            logger.info("Analytics database initialized")
    
    def track_query(
        self,
        query_text: str,
        intent: str,
        confidence: float,
        session_id: Optional[str] = None,
        language: str = "en",
        response_length: Optional[int] = None,
        processing_time_ms: Optional[int] = None
    ) -> int:
        """
        Track a query with its metadata.
        
        Args:
            query_text: Original query text
            intent: Classified intent (disease, scheme, hybrid)
            confidence: Confidence score (0.0 to 1.0)
            session_id: Optional session identifier
            language: Query language code
            response_length: Length of generated response
            processing_time_ms: Processing time in milliseconds
            
        Returns:
            Query ID in database
        """
        if not self.enabled:
            return -1
        
        try:
            # Normalize query for pattern matching
            normalized_query = self._normalize_query(query_text)
            
            # Extract topics from query
            topics = self._extract_topics(query_text, intent)
            
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Insert query
                cursor.execute("""
                    INSERT INTO queries (
                        query_text, normalized_query, intent, confidence,
                        session_id, language, response_length, processing_time_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    query_text, normalized_query, intent, confidence,
                    session_id, language, response_length, processing_time_ms
                ))
                
                query_id = cursor.lastrowid
                
                # Insert topics
                for topic, topic_type in topics:
                    cursor.execute("""
                        INSERT INTO topics (query_id, topic, topic_type)
                        VALUES (?, ?, ?)
                    """, (query_id, topic, topic_type))
                
                conn.commit()
                conn.close()
                
                logger.debug(
                    f"Tracked query {query_id}: intent={intent}, "
                    f"topics={len(topics)}, confidence={confidence:.3f}"
                )
                
                return query_id
                
        except Exception as e:
            logger.error(f"Failed to track query: {str(e)}")
            return -1
    
    def _normalize_query(self, query: str) -> str:
        """
        Normalize query text for pattern matching.
        
        Normalization:
        - Convert to lowercase
        - Remove extra whitespace
        - Remove punctuation
        - Stem common words
        
        Args:
            query: Original query text
            
        Returns:
            Normalized query text
        """
        # Convert to lowercase
        normalized = query.lower()
        
        # Remove punctuation
        normalized = re.sub(r'[^\w\s]', ' ', normalized)
        
        # Remove extra whitespace
        normalized = ' '.join(normalized.split())
        
        return normalized
    
    def _extract_topics(self, query: str, intent: str) -> List[Tuple[str, str]]:
        """
        Extract topics and keywords from query.
        
        Topics include:
        - Disease names
        - Pest names
        - Scheme names
        - Agricultural terms
        - Symptoms
        - Treatments
        
        Args:
            query: Query text
            intent: Query intent
            
        Returns:
            List of (topic, topic_type) tuples
        """
        topics = []
        query_lower = query.lower()
        
        # Disease keywords
        disease_keywords = [
            'canker', 'greening', 'hlb', 'huanglongbing', 'citrus greening',
            'melanose', 'scab', 'anthracnose', 'black spot', 'brown rot',
            'gummosis', 'tristeza', 'citrus tristeza virus', 'ctv',
            'citrus variegated chlorosis', 'cvc', 'citrus black spot',
            'alternaria', 'phytophthora', 'dieback', 'root rot',
            'powdery mildew', 'sooty mold', 'citrus leafminer'
        ]
        
        # Pest keywords
        pest_keywords = [
            'psyllid', 'asian citrus psyllid', 'aphid', 'mite',
            'citrus rust mite', 'spider mite', 'scale', 'whitefly',
            'thrips', 'leafminer', 'fruit fly', 'citrus fruit fly',
            'mealybug', 'citrus mealybug', 'caterpillar', 'borer'
        ]
        
        # Scheme keywords
        scheme_keywords = [
            'subsidy', 'scheme', 'yojana', 'pradhan mantri',
            'pmksy', 'pmfby', 'fasal bima', 'crop insurance',
            'kisan credit card', 'kcc', 'national horticulture mission',
            'nhm', 'rkvy', 'rashtriya krishi vikas yojana',
            'paramparagat krishi vikas yojana', 'pkvy',
            'soil health card', 'drip irrigation', 'micro irrigation',
            'financial assistance', 'government support', 'loan'
        ]
        
        # Symptom keywords
        symptom_keywords = [
            'yellow', 'yellowing', 'leaf curl', 'wilting', 'spots',
            'lesions', 'discoloration', 'defoliation', 'stunted growth',
            'fruit drop', 'premature drop', 'gum', 'oozing', 'decay',
            'rot', 'mold', 'fungus', 'bacterial', 'viral'
        ]
        
        # Treatment keywords
        treatment_keywords = [
            'spray', 'pesticide', 'insecticide', 'fungicide',
            'bactericide', 'treatment', 'control', 'management',
            'prevention', 'copper', 'bordeaux mixture', 'neem',
            'organic', 'chemical', 'biological control'
        ]
        
        # Extract topics based on intent
        if intent in ['disease', 'hybrid']:
            for keyword in disease_keywords:
                if keyword in query_lower:
                    topics.append((keyword, 'disease'))
            
            for keyword in pest_keywords:
                if keyword in query_lower:
                    topics.append((keyword, 'pest'))
            
            for keyword in symptom_keywords:
                if keyword in query_lower:
                    topics.append((keyword, 'symptom'))
            
            for keyword in treatment_keywords:
                if keyword in query_lower:
                    topics.append((keyword, 'treatment'))
        
        if intent in ['scheme', 'hybrid']:
            for keyword in scheme_keywords:
                if keyword in query_lower:
                    topics.append((keyword, 'scheme'))
        
        # Remove duplicates while preserving order
        seen = set()
        unique_topics = []
        for topic, topic_type in topics:
            if topic not in seen:
                seen.add(topic)
                unique_topics.append((topic, topic_type))
        
        return unique_topics
    
    def get_popular_queries(
        self,
        limit: int = 10,
        days: int = 30,
        intent: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get most popular queries in the specified time period.
        
        Args:
            limit: Maximum number of queries to return
            days: Number of days to look back
            intent: Optional intent filter (disease, scheme, hybrid)
            
        Returns:
            List of popular queries with frequency counts
        """
        if not self.enabled:
            return []
        
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Build query
                query = """
                    SELECT 
                        normalized_query,
                        COUNT(*) as frequency,
                        intent,
                        AVG(confidence) as avg_confidence,
                        MAX(timestamp) as last_seen
                    FROM queries
                    WHERE timestamp >= datetime('now', '-{} days')
                """.format(days)
                
                params = []
                if intent:
                    query += " AND intent = ?"
                    params.append(intent)
                
                query += """
                    GROUP BY normalized_query
                    ORDER BY frequency DESC
                    LIMIT ?
                """
                params.append(limit)
                
                cursor.execute(query, params)
                results = cursor.fetchall()
                conn.close()
                
                popular_queries = []
                for row in results:
                    popular_queries.append({
                        'query': row[0],
                        'frequency': row[1],
                        'intent': row[2],
                        'avg_confidence': round(row[3], 3),
                        'last_seen': row[4]
                    })
                
                return popular_queries
                
        except Exception as e:
            logger.error(f"Failed to get popular queries: {str(e)}")
            return []
    
    def get_trending_topics(
        self,
        limit: int = 10,
        days: int = 7,
        topic_type: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get trending agricultural topics/issues.
        
        Trending is determined by comparing recent frequency to historical frequency.
        
        Args:
            limit: Maximum number of topics to return
            days: Number of days for recent period
            topic_type: Optional topic type filter (disease, pest, scheme, etc.)
            
        Returns:
            List of trending topics with trend scores
        """
        if not self.enabled:
            return []
        
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Get recent topic frequencies
                query_recent = """
                    SELECT 
                        t.topic,
                        t.topic_type,
                        COUNT(*) as recent_count
                    FROM topics t
                    JOIN queries q ON t.query_id = q.id
                    WHERE q.timestamp >= datetime('now', '-{} days')
                """.format(days)
                
                params_recent = []
                if topic_type:
                    query_recent += " AND t.topic_type = ?"
                    params_recent.append(topic_type)
                
                query_recent += """
                    GROUP BY t.topic, t.topic_type
                """
                
                cursor.execute(query_recent, params_recent)
                recent_results = cursor.fetchall()
                
                # Get historical topic frequencies (previous period)
                query_historical = """
                    SELECT 
                        t.topic,
                        t.topic_type,
                        COUNT(*) as historical_count
                    FROM topics t
                    JOIN queries q ON t.query_id = q.id
                    WHERE q.timestamp >= datetime('now', '-{} days')
                    AND q.timestamp < datetime('now', '-{} days')
                """.format(days * 2, days)
                
                params_historical = []
                if topic_type:
                    query_historical += " AND t.topic_type = ?"
                    params_historical.append(topic_type)
                
                query_historical += """
                    GROUP BY t.topic, t.topic_type
                """
                
                cursor.execute(query_historical, params_historical)
                historical_results = cursor.fetchall()
                
                conn.close()
                
                # Build historical frequency map
                historical_freq = {}
                for row in historical_results:
                    topic = row[0]
                    count = row[2]
                    historical_freq[topic] = count
                
                # Calculate trend scores
                trending_topics = []
                for row in recent_results:
                    topic = row[0]
                    topic_type = row[1]
                    recent_count = row[2]
                    historical_count = historical_freq.get(topic, 0)
                    
                    # Calculate trend score
                    # If no historical data, use recent count as trend score
                    if historical_count == 0:
                        trend_score = recent_count
                    else:
                        # Percentage increase
                        trend_score = ((recent_count - historical_count) / historical_count) * 100
                    
                    trending_topics.append({
                        'topic': topic,
                        'topic_type': topic_type,
                        'recent_count': recent_count,
                        'historical_count': historical_count,
                        'trend_score': round(trend_score, 2)
                    })
                
                # Sort by trend score (descending)
                trending_topics.sort(key=lambda x: x['trend_score'], reverse=True)
                
                return trending_topics[:limit]
                
        except Exception as e:
            logger.error(f"Failed to get trending topics: {str(e)}")
            return []
    
    def get_query_patterns(
        self,
        days: int = 30
    ) -> Dict[str, Any]:
        """
        Get query patterns and statistics.
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Dictionary with pattern statistics
        """
        if not self.enabled:
            return {}
        
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Total queries
                cursor.execute("""
                    SELECT COUNT(*) FROM queries
                    WHERE timestamp >= datetime('now', '-{} days')
                """.format(days))
                total_queries = cursor.fetchone()[0]
                
                # Queries by intent
                cursor.execute("""
                    SELECT intent, COUNT(*) as count
                    FROM queries
                    WHERE timestamp >= datetime('now', '-{} days')
                    GROUP BY intent
                """.format(days))
                intent_distribution = {row[0]: row[1] for row in cursor.fetchall()}
                
                # Queries by language
                cursor.execute("""
                    SELECT language, COUNT(*) as count
                    FROM queries
                    WHERE timestamp >= datetime('now', '-{} days')
                    GROUP BY language
                """.format(days))
                language_distribution = {row[0]: row[1] for row in cursor.fetchall()}
                
                # Average confidence by intent
                cursor.execute("""
                    SELECT intent, AVG(confidence) as avg_conf
                    FROM queries
                    WHERE timestamp >= datetime('now', '-{} days')
                    GROUP BY intent
                """.format(days))
                avg_confidence = {row[0]: round(row[1], 3) for row in cursor.fetchall()}
                
                # Queries per day (last 7 days)
                cursor.execute("""
                    SELECT 
                        DATE(timestamp) as date,
                        COUNT(*) as count
                    FROM queries
                    WHERE timestamp >= datetime('now', '-7 days')
                    GROUP BY DATE(timestamp)
                    ORDER BY date DESC
                """)
                daily_queries = [
                    {'date': row[0], 'count': row[1]}
                    for row in cursor.fetchall()
                ]
                
                # Average processing time
                cursor.execute("""
                    SELECT AVG(processing_time_ms) as avg_time
                    FROM queries
                    WHERE timestamp >= datetime('now', '-{} days')
                    AND processing_time_ms IS NOT NULL
                """.format(days))
                result = cursor.fetchone()
                avg_processing_time = round(result[0], 2) if result[0] else None
                
                conn.close()
                
                return {
                    'total_queries': total_queries,
                    'intent_distribution': intent_distribution,
                    'language_distribution': language_distribution,
                    'avg_confidence_by_intent': avg_confidence,
                    'daily_queries': daily_queries,
                    'avg_processing_time_ms': avg_processing_time,
                    'period_days': days
                }
                
        except Exception as e:
            logger.error(f"Failed to get query patterns: {str(e)}")
            return {}
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get overall analytics statistics.
        
        Returns:
            Dictionary with overall statistics
        """
        if not self.enabled:
            return {'enabled': False}
        
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Total queries
                cursor.execute("SELECT COUNT(*) FROM queries")
                total_queries = cursor.fetchone()[0]
                
                # Total unique topics
                cursor.execute("SELECT COUNT(DISTINCT topic) FROM topics")
                unique_topics = cursor.fetchone()[0]
                
                # First and last query timestamps
                cursor.execute("""
                    SELECT MIN(timestamp), MAX(timestamp) FROM queries
                """)
                first_query, last_query = cursor.fetchone()
                
                # Database size
                cursor.execute("SELECT page_count * page_size as size FROM pragma_page_count(), pragma_page_size()")
                db_size_bytes = cursor.fetchone()[0]
                
                conn.close()
                
                return {
                    'enabled': True,
                    'database_path': self.db_path,
                    'total_queries': total_queries,
                    'unique_topics': unique_topics,
                    'first_query': first_query,
                    'last_query': last_query,
                    'database_size_bytes': db_size_bytes,
                    'database_size_mb': round(db_size_bytes / (1024 * 1024), 2)
                }
                
        except Exception as e:
            logger.error(f"Failed to get statistics: {str(e)}")
            return {'enabled': True, 'error': str(e)}
    
    def is_enabled(self) -> bool:
        """Check if analytics is enabled."""
        return self.enabled
    
    def clear_old_data(self, days: int = 90) -> int:
        """
        Clear analytics data older than specified days.
        
        Args:
            days: Keep data from last N days
            
        Returns:
            Number of queries deleted
        """
        if not self.enabled:
            return 0
        
        try:
            with self._lock:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Delete old topics first (foreign key constraint)
                cursor.execute("""
                    DELETE FROM topics
                    WHERE query_id IN (
                        SELECT id FROM queries
                        WHERE timestamp < datetime('now', '-{} days')
                    )
                """.format(days))
                
                # Delete old queries
                cursor.execute("""
                    DELETE FROM queries
                    WHERE timestamp < datetime('now', '-{} days')
                """.format(days))
                
                deleted_count = cursor.rowcount
                
                conn.commit()
                conn.close()
                
                # Vacuum database in a separate connection to reclaim space
                try:
                    conn = sqlite3.connect(self.db_path)
                    conn.execute("VACUUM")
                    conn.close()
                except Exception as vacuum_error:
                    logger.debug(f"VACUUM failed (non-critical): {str(vacuum_error)}")
                
                logger.info(f"Cleared {deleted_count} old queries (older than {days} days)")
                
                return deleted_count
                
        except Exception as e:
            logger.error(f"Failed to clear old data: {str(e)}")
            return 0


def create_query_analytics(
    db_path: str = "./data/analytics.db",
    enabled: bool = True
) -> QueryAnalytics:
    """
    Factory function to create QueryAnalytics instance.
    
    Args:
        db_path: Path to SQLite database file
        enabled: Whether analytics tracking is enabled
        
    Returns:
        QueryAnalytics instance
    """
    return QueryAnalytics(db_path=db_path, enabled=enabled)
