"""
Related Questions Generator for Agriculture Chatbot RAG System

This module generates "Farmers Also Asked" recommendations based on query patterns
and analytics to help farmers discover related information proactively.

Task: 27.2 - Implement "Farmers Also Asked" Feature
Enhancement: Proactive information discovery
"""

import logging
from typing import List, Dict, Any, Optional
from collections import Counter
import re

logger = logging.getLogger(__name__)


class RelatedQuestionsGenerator:
    """
    Generate related questions based on current query and historical patterns.
    
    Features:
    - Analyze query patterns to find related questions
    - Generate recommendations based on current query intent and topics
    - Limit to top 3-5 most relevant related questions
    - Use query analytics data when available
    - Provide fallback recommendations when analytics unavailable
    
    Strategies:
    1. Pattern-based: Find similar queries from analytics
    2. Topic-based: Find queries with related topics
    3. Intent-based: Find complementary queries (e.g., disease → scheme)
    4. Predefined: Use curated related questions for common topics
    """
    
    def __init__(self, query_analytics=None, max_questions: int = 5):
        """
        Initialize Related Questions Generator.
        
        Args:
            query_analytics: Optional QueryAnalytics instance for pattern analysis
            max_questions: Maximum number of related questions to return (default: 5)
        """
        self.query_analytics = query_analytics
        self.max_questions = max_questions
        
        # Predefined related questions for common topics
        self._predefined_questions = self._build_predefined_questions()
        
        logger.info(
            f"Related questions generator initialized "
            f"(max_questions={max_questions}, "
            f"analytics={'enabled' if query_analytics else 'disabled'})"
        )
    
    def _build_predefined_questions(self) -> Dict[str, List[str]]:
        """
        Build predefined related questions for common agricultural topics.
        
        Returns:
            Dictionary mapping topics to related questions
        """
        return {
            # Disease-related questions
            'canker': [
                "What are the symptoms of citrus canker?",
                "How do I prevent citrus canker in my orchard?",
                "What government schemes help with citrus canker management?",
                "Is citrus canker contagious to other plants?",
                "What are the best treatments for citrus canker?"
            ],
            'greening': [
                "What causes citrus greening disease?",
                "How do I identify citrus greening symptoms?",
                "What government support is available for HLB management?",
                "Can citrus greening be cured?",
                "How do I control Asian citrus psyllid?"
            ],
            'hlb': [
                "What is the difference between HLB and citrus greening?",
                "What are early signs of HLB infection?",
                "What government schemes help with HLB control?",
                "How do I prevent HLB in new plantings?",
                "What insecticides work against psyllids?"
            ],
            'psyllid': [
                "How do I identify Asian citrus psyllid?",
                "What diseases do psyllids spread?",
                "What are the best pesticides for psyllid control?",
                "When should I spray for psyllids?",
                "Are there biological controls for psyllids?"
            ],
            'melanose': [
                "What are the symptoms of citrus melanose?",
                "How do I prevent melanose in citrus?",
                "What fungicides work for melanose control?",
                "Does melanose affect fruit quality?",
                "When should I spray for melanose?"
            ],
            'scab': [
                "What causes citrus scab?",
                "How do I identify citrus scab symptoms?",
                "What fungicides control citrus scab?",
                "Does scab reduce fruit yield?",
                "How do I prevent scab in rainy season?"
            ],
            
            # Scheme-related questions
            'subsidy': [
                "What subsidies are available for citrus farmers?",
                "How do I apply for agricultural subsidies?",
                "What documents are needed for subsidy applications?",
                "What is the eligibility criteria for farm subsidies?",
                "How long does subsidy approval take?"
            ],
            'pmksy': [
                "What is Pradhan Mantri Krishi Sinchai Yojana?",
                "How do I apply for PMKSY benefits?",
                "What irrigation support does PMKSY provide?",
                "What is the subsidy amount under PMKSY?",
                "Can I get drip irrigation subsidy under PMKSY?"
            ],
            'pmfby': [
                "What is Pradhan Mantri Fasal Bima Yojana?",
                "How do I enroll in crop insurance?",
                "What crops are covered under PMFBY?",
                "What is the premium for PMFBY?",
                "How do I claim insurance under PMFBY?"
            ],
            'kisan credit card': [
                "How do I apply for Kisan Credit Card?",
                "What is the interest rate on KCC loans?",
                "What documents are needed for KCC?",
                "What is the loan limit on Kisan Credit Card?",
                "Can I use KCC for buying pesticides?"
            ],
            'drip irrigation': [
                "What subsidy is available for drip irrigation?",
                "How much does drip irrigation cost?",
                "What are the benefits of drip irrigation?",
                "How do I install drip irrigation system?",
                "Which government scheme supports drip irrigation?"
            ],
            
            # General agricultural questions
            'fertilizer': [
                "What fertilizers are best for citrus?",
                "When should I apply fertilizer to citrus trees?",
                "What is the NPK ratio for citrus?",
                "Are there subsidies for fertilizer purchase?",
                "What organic fertilizers work for citrus?"
            ],
            'pruning': [
                "When should I prune citrus trees?",
                "How do I prune citrus trees properly?",
                "Does pruning help prevent diseases?",
                "What tools do I need for pruning?",
                "How often should I prune citrus trees?"
            ],
            'irrigation': [
                "How often should I water citrus trees?",
                "What is the best irrigation method for citrus?",
                "What government schemes support irrigation?",
                "How much water do citrus trees need?",
                "Can I get subsidy for irrigation equipment?"
            ],
            'organic': [
                "How do I grow organic citrus?",
                "What organic pesticides work for citrus?",
                "Are there subsidies for organic farming?",
                "What is PKVY scheme for organic farming?",
                "How do I get organic certification?"
            ]
        }
    
    def generate_related_questions(
        self,
        query: str,
        intent: str,
        topics: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> List[str]:
        """
        Generate related questions based on current query.
        
        Args:
            query: Current query text
            intent: Classified intent (disease, scheme, hybrid)
            topics: Optional list of extracted topics from query
            limit: Optional limit (overrides max_questions)
            
        Returns:
            List of related question strings (up to limit)
        """
        if limit is None:
            limit = self.max_questions
        
        related_questions = []
        
        # Strategy 1: Use analytics to find similar queries
        if self.query_analytics and self.query_analytics.is_enabled():
            analytics_questions = self._get_analytics_based_questions(
                query, intent, topics
            )
            related_questions.extend(analytics_questions)
        
        # Strategy 2: Use predefined questions based on detected topics
        predefined_questions = self._get_predefined_questions(query, intent, topics)
        related_questions.extend(predefined_questions)
        
        # Strategy 3: Generate complementary questions based on intent
        complementary_questions = self._get_complementary_questions(query, intent)
        related_questions.extend(complementary_questions)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_questions = []
        for q in related_questions:
            q_normalized = q.lower().strip()
            if q_normalized not in seen and q_normalized != query.lower().strip():
                seen.add(q_normalized)
                unique_questions.append(q)
        
        # Limit to requested number
        return unique_questions[:limit]
    
    def _get_analytics_based_questions(
        self,
        query: str,
        intent: str,
        topics: Optional[List[str]]
    ) -> List[str]:
        """
        Get related questions from query analytics.
        
        Finds:
        - Popular queries with similar topics
        - Trending queries in same intent category
        - Queries that users asked after similar queries
        
        Args:
            query: Current query text
            intent: Query intent
            topics: Extracted topics
            
        Returns:
            List of related questions from analytics
        """
        related = []
        
        try:
            # Get popular queries with same intent
            popular = self.query_analytics.get_popular_queries(
                limit=10,
                days=30,
                intent=intent
            )
            
            # Filter for queries with overlapping topics
            if topics:
                for item in popular:
                    popular_query = item['query']
                    # Check if any topic appears in the popular query
                    if any(topic.lower() in popular_query.lower() for topic in topics):
                        # Reconstruct a natural question from normalized query
                        question = self._denormalize_query(popular_query)
                        related.append(question)
            else:
                # No topics - just use top popular queries
                for item in popular[:3]:
                    question = self._denormalize_query(item['query'])
                    related.append(question)
            
            # Get trending topics and generate questions
            trending = self.query_analytics.get_trending_topics(
                limit=5,
                days=7
            )
            
            for item in trending:
                topic = item['topic']
                topic_type = item['topic_type']
                
                # Generate question based on topic type
                if topic_type == 'disease':
                    related.append(f"What are the symptoms of {topic}?")
                    related.append(f"How do I treat {topic}?")
                elif topic_type == 'pest':
                    related.append(f"How do I control {topic}?")
                elif topic_type == 'scheme':
                    related.append(f"How do I apply for {topic}?")
                    related.append(f"What are the benefits of {topic}?")
            
        except Exception as e:
            logger.debug(f"Failed to get analytics-based questions: {str(e)}")
        
        return related
    
    def _get_predefined_questions(
        self,
        query: str,
        intent: str,
        topics: Optional[List[str]]
    ) -> List[str]:
        """
        Get predefined related questions based on detected topics.
        
        Args:
            query: Current query text
            intent: Query intent
            topics: Extracted topics
            
        Returns:
            List of predefined related questions
        """
        related = []
        query_lower = query.lower()
        
        # Check for topics in predefined questions
        for topic, questions in self._predefined_questions.items():
            if topic in query_lower:
                # Add questions from this topic
                related.extend(questions)
        
        # If topics provided, check those too
        if topics:
            for topic in topics:
                topic_lower = topic.lower()
                if topic_lower in self._predefined_questions:
                    related.extend(self._predefined_questions[topic_lower])
        
        return related
    
    def _get_complementary_questions(
        self,
        query: str,
        intent: str
    ) -> List[str]:
        """
        Generate complementary questions based on intent.
        
        For disease queries, suggest scheme-related questions.
        For scheme queries, suggest disease management questions.
        For hybrid queries, suggest deeper questions on both topics.
        
        Args:
            query: Current query text
            intent: Query intent
            
        Returns:
            List of complementary questions
        """
        complementary = []
        query_lower = query.lower()
        
        if intent == 'disease':
            # Suggest scheme-related questions
            complementary.append("What government schemes can help with disease management?")
            complementary.append("Are there subsidies for buying pesticides?")
            complementary.append("Can I get insurance for crop loss due to disease?")
            
            # Add specific scheme questions based on disease mentioned
            if 'canker' in query_lower or 'greening' in query_lower or 'hlb' in query_lower:
                complementary.append("What financial support is available for replanting diseased trees?")
                complementary.append("Are there subsidies for disease-free planting material?")
        
        elif intent == 'scheme':
            # Suggest disease management questions
            complementary.append("What are the most common citrus diseases in my region?")
            complementary.append("How do I prevent diseases in my citrus orchard?")
            complementary.append("What are the symptoms of major citrus diseases?")
            
            # Add specific disease questions based on scheme mentioned
            if 'insurance' in query_lower or 'pmfby' in query_lower:
                complementary.append("What diseases cause the most crop loss in citrus?")
                complementary.append("How do I document disease damage for insurance claims?")
        
        elif intent == 'hybrid':
            # Suggest deeper questions on both topics
            complementary.append("What are the best practices for integrated disease management?")
            complementary.append("How do I maximize government support for my citrus farm?")
            complementary.append("What preventive measures reduce disease risk?")
        
        return complementary
    
    def _denormalize_query(self, normalized_query: str) -> str:
        """
        Convert normalized query back to natural question format.
        
        Args:
            normalized_query: Normalized query text (lowercase, no punctuation)
            
        Returns:
            Natural question format
        """
        # Capitalize first letter
        question = normalized_query.capitalize()
        
        # Add question mark if not present
        if not question.endswith('?'):
            question += '?'
        
        return question
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about related questions generator.
        
        Returns:
            Dictionary with statistics
        """
        return {
            'max_questions': self.max_questions,
            'analytics_enabled': self.query_analytics is not None and self.query_analytics.is_enabled(),
            'predefined_topics': len(self._predefined_questions),
            'total_predefined_questions': sum(
                len(questions) for questions in self._predefined_questions.values()
            )
        }


def create_related_questions_generator(
    query_analytics=None,
    max_questions: int = 5
) -> RelatedQuestionsGenerator:
    """
    Factory function to create RelatedQuestionsGenerator instance.
    
    Args:
        query_analytics: Optional QueryAnalytics instance
        max_questions: Maximum number of related questions to return
        
    Returns:
        RelatedQuestionsGenerator instance
    """
    return RelatedQuestionsGenerator(
        query_analytics=query_analytics,
        max_questions=max_questions
    )
