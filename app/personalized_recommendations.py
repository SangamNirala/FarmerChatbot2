"""
Personalized Recommendations Module for Agriculture Chatbot RAG System

This module provides personalized recommendations based on user query history,
identifying crop focus, common issues, and providing tailored advice.

Task: 27.4 - Implement Personalized Recommendations
Enhancement: Tailored advice for each farmer
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
from collections import Counter
from datetime import datetime
import re

logger = logging.getLogger(__name__)


class PersonalizedRecommendations:
    """
    Personalized Recommendations system for providing tailored advice to farmers.
    
    Features:
    - Track user query history per session
    - Identify user's crop focus (citrus, general agriculture)
    - Identify common issues (diseases, pests, financial concerns)
    - Provide personalized suggestions based on history
    - Generate actionable tips tailored to user's context
    
    Works with SessionManager to access conversation history.
    """
    
    def __init__(self, enabled: bool = True):
        """
        Initialize Personalized Recommendations system.
        
        Args:
            enabled: Whether personalized recommendations are enabled
        """
        self.enabled = enabled
        
        # Define crop keywords
        self.crop_keywords = {
            'citrus': ['citrus', 'orange', 'lemon', 'lime', 'mandarin', 'grapefruit', 'tangerine'],
            'mango': ['mango', 'mangifera'],
            'banana': ['banana', 'plantain'],
            'grape': ['grape', 'vineyard', 'wine'],
            'apple': ['apple', 'malus'],
            'general': []  # Catch-all for general queries
        }
        
        # Define issue categories
        self.issue_keywords = {
            'disease': [
                'disease', 'canker', 'greening', 'hlb', 'melanose', 'scab',
                'anthracnose', 'black spot', 'brown rot', 'gummosis', 'tristeza',
                'alternaria', 'phytophthora', 'dieback', 'root rot', 'powdery mildew',
                'sooty mold', 'fungus', 'bacterial', 'viral', 'infection'
            ],
            'pest': [
                'pest', 'psyllid', 'aphid', 'mite', 'scale', 'whitefly', 'thrips',
                'leafminer', 'fruit fly', 'mealybug', 'caterpillar', 'borer',
                'insect', 'bug'
            ],
            'symptom': [
                'yellow', 'yellowing', 'leaf curl', 'wilting', 'spots', 'lesions',
                'discoloration', 'defoliation', 'stunted', 'fruit drop', 'gum',
                'oozing', 'decay', 'rot', 'mold'
            ],
            'treatment': [
                'spray', 'pesticide', 'insecticide', 'fungicide', 'treatment',
                'control', 'management', 'prevention', 'copper', 'neem', 'organic'
            ],
            'financial': [
                'subsidy', 'scheme', 'yojana', 'loan', 'credit', 'insurance',
                'compensation', 'assistance', 'support', 'cost', 'price', 'money'
            ],
            'cultivation': [
                'planting', 'pruning', 'irrigation', 'fertilizer', 'soil',
                'nutrition', 'growth', 'harvest', 'yield', 'cultivation'
            ]
        }
        
        logger.info(f"PersonalizedRecommendations initialized (enabled={enabled})")
    
    def generate_recommendations(
        self,
        session_history: List[Dict[str, Any]],
        current_query: str,
        current_intent: str
    ) -> List[str]:
        """
        Generate personalized recommendations based on session history.
        
        Args:
            session_history: List of conversation turns with query, response, intent
            current_query: Current query text
            current_intent: Current query intent
            
        Returns:
            List of personalized recommendation strings (3-5 tips)
        """
        if not self.enabled:
            return []
        
        try:
            # Analyze user's query patterns
            crop_focus = self._identify_crop_focus(session_history, current_query)
            common_issues = self._identify_common_issues(session_history, current_query)
            query_patterns = self._analyze_query_patterns(session_history, current_intent)
            
            # Generate recommendations based on analysis
            recommendations = self._generate_tips(
                crop_focus=crop_focus,
                common_issues=common_issues,
                query_patterns=query_patterns,
                current_intent=current_intent
            )
            
            logger.debug(
                f"Generated {len(recommendations)} personalized recommendations "
                f"(crop={crop_focus}, issues={common_issues})"
            )
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Failed to generate personalized recommendations: {str(e)}")
            return []
    
    def _identify_crop_focus(
        self,
        session_history: List[Dict[str, Any]],
        current_query: str
    ) -> str:
        """
        Identify the user's primary crop focus from query history.
        
        Args:
            session_history: List of conversation turns
            current_query: Current query text
            
        Returns:
            Crop name (e.g., 'citrus', 'mango', 'general')
        """
        # Collect all queries
        all_queries = [turn.get('query', '').lower() for turn in session_history]
        all_queries.append(current_query.lower())
        
        # Count crop mentions
        crop_counts = Counter()
        
        for query in all_queries:
            for crop, keywords in self.crop_keywords.items():
                if crop == 'general':
                    continue
                for keyword in keywords:
                    if keyword in query:
                        crop_counts[crop] += 1
                        break  # Count each crop once per query
        
        # Return most common crop, or 'citrus' as default (since this is citrus-focused system)
        if crop_counts:
            return crop_counts.most_common(1)[0][0]
        else:
            return 'citrus'  # Default to citrus
    
    def _identify_common_issues(
        self,
        session_history: List[Dict[str, Any]],
        current_query: str
    ) -> List[str]:
        """
        Identify common issues the user is facing.
        
        Args:
            session_history: List of conversation turns
            current_query: Current query text
            
        Returns:
            List of issue categories (e.g., ['disease', 'pest', 'financial'])
        """
        # Collect all queries
        all_queries = [turn.get('query', '').lower() for turn in session_history]
        all_queries.append(current_query.lower())
        
        # Count issue mentions
        issue_counts = Counter()
        
        for query in all_queries:
            for issue_type, keywords in self.issue_keywords.items():
                for keyword in keywords:
                    if keyword in query:
                        issue_counts[issue_type] += 1
                        break  # Count each issue type once per query
        
        # Return top 3 issues
        common_issues = [issue for issue, count in issue_counts.most_common(3)]
        
        return common_issues
    
    def _analyze_query_patterns(
        self,
        session_history: List[Dict[str, Any]],
        current_intent: str
    ) -> Dict[str, Any]:
        """
        Analyze query patterns to understand user behavior.
        
        Args:
            session_history: List of conversation turns
            current_intent: Current query intent
            
        Returns:
            Dictionary with pattern analysis
        """
        # Count intents
        intent_counts = Counter()
        intent_counts[current_intent] += 1
        
        for turn in session_history:
            intent = turn.get('intent', '')
            if intent:
                intent_counts[intent] += 1
        
        # Determine if user is exploring multiple topics
        is_exploring = len(intent_counts) > 1
        
        # Determine primary intent
        primary_intent = intent_counts.most_common(1)[0][0] if intent_counts else current_intent
        
        # Check if user has asked about schemes
        has_asked_schemes = intent_counts.get('scheme', 0) > 0 or intent_counts.get('hybrid', 0) > 0
        
        # Check if user has asked about diseases
        has_asked_diseases = intent_counts.get('disease', 0) > 0 or intent_counts.get('hybrid', 0) > 0
        
        return {
            'intent_distribution': dict(intent_counts),
            'is_exploring': is_exploring,
            'primary_intent': primary_intent,
            'has_asked_schemes': has_asked_schemes,
            'has_asked_diseases': has_asked_diseases,
            'total_queries': len(session_history) + 1
        }
    
    def _generate_tips(
        self,
        crop_focus: str,
        common_issues: List[str],
        query_patterns: Dict[str, Any],
        current_intent: str
    ) -> List[str]:
        """
        Generate personalized tips based on analysis.
        
        Args:
            crop_focus: User's primary crop focus
            common_issues: List of common issues user is facing
            query_patterns: Query pattern analysis
            current_intent: Current query intent
            
        Returns:
            List of personalized tip strings
        """
        tips = []
        
        # Tip 1: Crop-specific advice
        if crop_focus == 'citrus':
            if 'disease' in common_issues:
                tips.append(
                    "💡 Regular monitoring: Check your citrus trees weekly for early signs of "
                    "disease like leaf discoloration or unusual spots to catch problems early."
                )
            elif 'pest' in common_issues:
                tips.append(
                    "💡 Integrated Pest Management: Combine biological controls (like predatory "
                    "insects) with targeted spraying for effective pest management."
                )
            else:
                tips.append(
                    "💡 Preventive care: Maintain proper spacing between citrus trees and ensure "
                    "good air circulation to prevent disease spread."
                )
        
        # Tip 2: Issue-specific advice
        if 'disease' in common_issues and 'treatment' in common_issues:
            tips.append(
                "💡 Treatment timing: Apply treatments early in the morning or late evening "
                "for better effectiveness and to avoid harming beneficial insects."
            )
        elif 'disease' in common_issues:
            tips.append(
                "💡 Sanitation is key: Remove and destroy infected plant material immediately "
                "to prevent disease spread to healthy trees."
            )
        
        # Tip 3: Financial advice if not already asked
        if not query_patterns['has_asked_schemes'] and query_patterns['total_queries'] >= 2:
            tips.append(
                "💡 Government support: Don't forget to explore government schemes like PMFBY "
                "(crop insurance) and National Horticulture Mission for financial assistance."
            )
        
        # Tip 4: Cross-topic suggestion
        if query_patterns['primary_intent'] == 'disease' and not query_patterns['has_asked_schemes']:
            tips.append(
                "💡 Financial planning: Consider crop insurance schemes to protect against "
                "disease-related losses. Ask me about available government schemes!"
            )
        elif query_patterns['primary_intent'] == 'scheme' and not query_patterns['has_asked_diseases']:
            tips.append(
                "💡 Disease prevention: Many schemes support preventive measures. Ask me about "
                "common citrus diseases to stay ahead of potential problems."
            )
        
        # Tip 5: Seasonal advice (general)
        if 'disease' in common_issues or 'pest' in common_issues:
            tips.append(
                "💡 Seasonal awareness: Disease and pest pressure varies by season. Monsoon "
                "increases fungal disease risk, while summer may bring more pest activity."
            )
        
        # Tip 6: Record keeping
        if query_patterns['total_queries'] >= 3:
            tips.append(
                "💡 Keep records: Document your treatments, observations, and results. This "
                "helps track what works best for your orchard and supports insurance claims."
            )
        
        # Tip 7: Cultivation advice
        if 'cultivation' in common_issues:
            tips.append(
                "💡 Soil health: Regular soil testing helps optimize fertilizer use and "
                "maintain tree health. Many government schemes provide subsidized soil testing."
            )
        
        # Tip 8: Symptom monitoring
        if 'symptom' in common_issues:
            tips.append(
                "💡 Early detection: Take photos of symptoms and track their progression. "
                "This helps with accurate diagnosis and treatment planning."
            )
        
        # Return 3-5 tips (prioritize first tips, which are more specific)
        return tips[:5] if len(tips) >= 5 else tips[:3] if len(tips) >= 3 else tips
    
    def is_enabled(self) -> bool:
        """Check if personalized recommendations are enabled."""
        return self.enabled


def create_personalized_recommendations(enabled: bool = True) -> PersonalizedRecommendations:
    """
    Factory function to create PersonalizedRecommendations instance.
    
    Args:
        enabled: Whether personalized recommendations are enabled
        
    Returns:
        PersonalizedRecommendations instance
    """
    return PersonalizedRecommendations(enabled=enabled)
