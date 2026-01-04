"""
Related Topic Suggester for Out-of-Scope Queries
Uses semantic similarity to suggest related in-scope topics.
Task 35.4: Guide users to relevant in-scope information
"""

import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class RelatedTopicSuggester:
    """
    Suggests related in-scope topics when queries are out-of-scope.
    
    Uses semantic similarity to find the closest in-scope topics to the
    out-of-scope query, helping guide users to relevant information that
    is available in the knowledge base.
    
    Example:
    - Query about "mango pests" → Suggest "citrus pests and diseases"
    - Query about "rice farming" → Suggest "citrus cultivation best practices"
    - Query about "wheat diseases" → Suggest "citrus disease management"
    """
    
    # Define in-scope topics with descriptions for better matching
    IN_SCOPE_TOPICS = [
        {
            "topic": "Citrus pests and diseases",
            "description": "Information about common citrus plant pests, diseases, symptoms, and identification",
            "keywords": ["pest", "disease", "insect", "bug", "infection", "symptom", "damage"]
        },
        {
            "topic": "Citrus disease treatment and management",
            "description": "Treatment methods, control strategies, and management practices for citrus diseases",
            "keywords": ["treatment", "control", "manage", "cure", "remedy", "prevention", "spray"]
        },
        {
            "topic": "Citrus plant health and care",
            "description": "General citrus plant health, care practices, and maintenance",
            "keywords": ["health", "care", "maintenance", "growing", "cultivation", "plant"]
        },
        {
            "topic": "Government agricultural schemes",
            "description": "Government schemes, subsidies, and financial assistance programs for farmers",
            "keywords": ["scheme", "subsidy", "government", "assistance", "support", "program", "benefit"]
        },
        {
            "topic": "Agricultural loans and financial support",
            "description": "Agricultural loans, credit facilities, and financial support for farmers",
            "keywords": ["loan", "credit", "finance", "money", "funding", "bank", "financial"]
        },
        {
            "topic": "Crop insurance and farmer protection",
            "description": "Crop insurance schemes and farmer protection programs",
            "keywords": ["insurance", "protection", "compensation", "loss", "damage", "coverage"]
        },
        {
            "topic": "Citrus cultivation best practices",
            "description": "Best practices for citrus cultivation, farming techniques, and crop management",
            "keywords": ["cultivation", "farming", "growing", "technique", "practice", "method"]
        }
    ]
    
    def __init__(self, embedding_model=None):
        """
        Initialize related topic suggester.
        
        Args:
            embedding_model: Optional embedding model for semantic similarity.
                           If None, uses keyword-based matching.
        """
        self.embedding_model = embedding_model
        self.topic_embeddings = None
        
        if embedding_model:
            self._precompute_embeddings()
            logger.info("RelatedTopicSuggester initialized with embeddings")
        else:
            logger.info("RelatedTopicSuggester initialized (keyword-based)")
    
    def _precompute_embeddings(self):
        """Precompute embeddings for all in-scope topics."""
        try:
            # Create text representations for embedding
            topic_texts = [
                f"{t['topic']}. {t['description']}"
                for t in self.IN_SCOPE_TOPICS
            ]
            
            # Generate embeddings
            self.topic_embeddings = self.embedding_model.embed_documents(topic_texts)
            logger.info(f"Precomputed embeddings for {len(self.topic_embeddings)} topics")
            
        except Exception as e:
            logger.error(f"Error precomputing embeddings: {str(e)}")
            self.topic_embeddings = None
    
    def suggest(
        self,
        query: str,
        out_of_scope_topics: Optional[List[str]] = None,
        max_suggestions: int = 3
    ) -> List[str]:
        """
        Suggest related in-scope topics for an out-of-scope query.
        
        Args:
            query: The out-of-scope query
            out_of_scope_topics: List of identified out-of-scope topics
            max_suggestions: Maximum number of suggestions to return (default: 3)
            
        Returns:
            List of suggested in-scope topics (up to max_suggestions)
        """
        try:
            logger.info(f"Suggesting topics for query: {query[:100]}...")
            
            # Use embedding-based similarity if available
            if self.embedding_model and self.topic_embeddings:
                suggestions = self._suggest_with_embeddings(query, max_suggestions)
            else:
                # Fall back to keyword-based matching
                suggestions = self._suggest_with_keywords(
                    query,
                    out_of_scope_topics,
                    max_suggestions
                )
            
            logger.info(f"Generated {len(suggestions)} topic suggestions")
            return suggestions
            
        except Exception as e:
            logger.error(f"Error suggesting topics: {str(e)}")
            return self._get_default_suggestions(max_suggestions)
    
    def _suggest_with_embeddings(
        self,
        query: str,
        max_suggestions: int
    ) -> List[str]:
        """
        Suggest topics using semantic similarity with embeddings.
        
        Args:
            query: User query
            max_suggestions: Maximum number of suggestions
            
        Returns:
            List of suggested topics
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.embed_query(query)
            
            # Calculate cosine similarity with all topics
            query_embedding_2d = np.array(query_embedding).reshape(1, -1)
            topic_embeddings_2d = np.array(self.topic_embeddings)
            
            similarities = cosine_similarity(query_embedding_2d, topic_embeddings_2d)[0]
            
            # Get top-k most similar topics
            top_indices = np.argsort(similarities)[::-1][:max_suggestions]
            
            suggestions = [
                self.IN_SCOPE_TOPICS[idx]["topic"]
                for idx in top_indices
            ]
            
            logger.info(f"Embedding-based suggestions: {suggestions}")
            return suggestions
            
        except Exception as e:
            logger.error(f"Error in embedding-based suggestion: {str(e)}")
            return self._suggest_with_keywords(query, None, max_suggestions)
    
    def _suggest_with_keywords(
        self,
        query: str,
        out_of_scope_topics: Optional[List[str]],
        max_suggestions: int
    ) -> List[str]:
        """
        Suggest topics using keyword matching.
        
        Args:
            query: User query
            out_of_scope_topics: Out-of-scope topics
            max_suggestions: Maximum number of suggestions
            
        Returns:
            List of suggested topics
        """
        query_lower = query.lower()
        
        # Combine query and out-of-scope topics for keyword extraction
        search_text = query_lower
        if out_of_scope_topics:
            search_text += " " + " ".join(out_of_scope_topics).lower()
        
        # Score each topic based on keyword matches
        topic_scores = []
        for topic_info in self.IN_SCOPE_TOPICS:
            score = 0
            
            # Check keyword matches
            for keyword in topic_info["keywords"]:
                if keyword in search_text:
                    score += 1
            
            topic_scores.append((topic_info["topic"], score))
        
        # Sort by score (descending) and get top suggestions
        topic_scores.sort(key=lambda x: x[1], reverse=True)
        
        # If no keyword matches, return default suggestions
        if topic_scores[0][1] == 0:
            return self._get_default_suggestions(max_suggestions)
        
        suggestions = [topic for topic, score in topic_scores[:max_suggestions]]
        
        logger.info(f"Keyword-based suggestions: {suggestions}")
        return suggestions
    
    def _get_default_suggestions(self, max_suggestions: int = 3) -> List[str]:
        """
        Get default topic suggestions.
        
        Args:
            max_suggestions: Maximum number of suggestions
            
        Returns:
            List of default suggested topics
        """
        default_topics = [
            "Citrus pests and diseases",
            "Government agricultural schemes",
            "Citrus disease treatment and management"
        ]
        return default_topics[:max_suggestions]
    
    def suggest_with_scores(
        self,
        query: str,
        max_suggestions: int = 3
    ) -> List[Tuple[str, float]]:
        """
        Suggest topics with similarity scores.
        
        Args:
            query: User query
            max_suggestions: Maximum number of suggestions
            
        Returns:
            List of tuples (topic, similarity_score)
        """
        try:
            if self.embedding_model and self.topic_embeddings:
                # Generate query embedding
                query_embedding = self.embedding_model.embed_query(query)
                
                # Calculate similarities
                query_embedding_2d = np.array(query_embedding).reshape(1, -1)
                topic_embeddings_2d = np.array(self.topic_embeddings)
                
                similarities = cosine_similarity(query_embedding_2d, topic_embeddings_2d)[0]
                
                # Get top-k with scores
                top_indices = np.argsort(similarities)[::-1][:max_suggestions]
                
                suggestions = [
                    (self.IN_SCOPE_TOPICS[idx]["topic"], float(similarities[idx]))
                    for idx in top_indices
                ]
                
                return suggestions
            else:
                # Return suggestions without scores
                topics = self.suggest(query, None, max_suggestions)
                return [(topic, 0.0) for topic in topics]
                
        except Exception as e:
            logger.error(f"Error getting suggestions with scores: {str(e)}")
            topics = self._get_default_suggestions(max_suggestions)
            return [(topic, 0.0) for topic in topics]
    
    def format_suggestions(
        self,
        suggestions: List[str],
        as_prompt: bool = True
    ) -> str:
        """
        Format suggestions as actionable prompts.
        
        Args:
            suggestions: List of suggested topics
            as_prompt: If True, format as "You might want to ask about:"
            
        Returns:
            Formatted suggestion string
        """
        if not suggestions:
            return ""
        
        if as_prompt:
            formatted = "You might want to ask about:\n"
            for i, topic in enumerate(suggestions, 1):
                formatted += f"{i}. {topic}\n"
            return formatted.strip()
        else:
            return ", ".join(suggestions)
    
    def get_topic_info(self, topic_name: str) -> Optional[Dict]:
        """
        Get detailed information about a specific topic.
        
        Args:
            topic_name: Name of the topic
            
        Returns:
            Topic information dictionary or None if not found
        """
        for topic_info in self.IN_SCOPE_TOPICS:
            if topic_info["topic"].lower() == topic_name.lower():
                return topic_info
        return None
    
    def get_all_topics(self) -> List[str]:
        """
        Get list of all in-scope topics.
        
        Returns:
            List of topic names
        """
        return [topic["topic"] for topic in self.IN_SCOPE_TOPICS]
    
    def get_topics_by_category(self) -> Dict[str, List[str]]:
        """
        Get topics organized by category.
        
        Returns:
            Dictionary mapping categories to topic lists
        """
        categories = {
            "Citrus Health": [
                "Citrus pests and diseases",
                "Citrus disease treatment and management",
                "Citrus plant health and care",
                "Citrus cultivation best practices"
            ],
            "Government Support": [
                "Government agricultural schemes",
                "Agricultural loans and financial support",
                "Crop insurance and farmer protection"
            ]
        }
        return categories
