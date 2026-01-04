"""
Embedding Model Factory
Creates embedding models based on configuration.
Supports both Google Generative AI embeddings and HuggingFace multilingual embeddings.
"""

import logging
from typing import Union
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


class EmbeddingModelFactory:
    """
    Factory for creating embedding models.
    
    Supports:
    - Google Generative AI embeddings (text-embedding-004)
    - HuggingFace multilingual embeddings (multilingual-e5-large)
    """
    
    @staticmethod
    def create_embedding_model(
        model_type: str = "google",
        model_name: str = None,
        api_key: str = None
    ) -> Union[GoogleGenerativeAIEmbeddings, HuggingFaceEmbeddings]:
        """
        Create an embedding model based on type.
        
        Args:
            model_type: Type of embedding model ("google" or "multilingual")
            model_name: Name of the model (optional, uses defaults if not provided)
            api_key: API key for Google embeddings (required for Google)
            
        Returns:
            Embedding model instance
            
        Raises:
            ValueError: If model_type is invalid or required parameters are missing
        """
        if model_type == "google":
            return EmbeddingModelFactory._create_google_embeddings(api_key)
        elif model_type == "multilingual":
            return EmbeddingModelFactory._create_multilingual_embeddings(model_name)
        else:
            raise ValueError(
                f"Invalid embedding model type: {model_type}. "
                f"Supported types: 'google', 'multilingual'"
            )
    
    @staticmethod
    def _create_google_embeddings(api_key: str = None) -> GoogleGenerativeAIEmbeddings:
        """
        Create Google Generative AI embeddings.
        
        Uses text-embedding-004 model with 768 dimensions.
        
        Args:
            api_key: Google API key (required)
            
        Returns:
            GoogleGenerativeAIEmbeddings instance
            
        Raises:
            ValueError: If API key is not provided
        """
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is required for Google embeddings. "
                "Please set it in your .env file."
            )
        
        logger.info("Creating Google Generative AI embeddings (text-embedding-004)")
        
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/text-embedding-004",
            google_api_key=api_key
        )
        
        logger.info("✓ Google embeddings initialized (dimension: 768)")
        return embeddings
    
    @staticmethod
    def _create_multilingual_embeddings(
        model_name: str = None
    ) -> HuggingFaceEmbeddings:
        """
        Create HuggingFace multilingual embeddings.
        
        Uses multilingual-e5-large model with 1024 dimensions by default.
        This model supports 100+ languages and provides better semantic search
        for non-English queries.
        
        Args:
            model_name: HuggingFace model name (default: intfloat/multilingual-e5-large)
            
        Returns:
            HuggingFaceEmbeddings instance
        """
        if not model_name:
            model_name = "intfloat/multilingual-e5-large"
        
        logger.info(f"Creating HuggingFace multilingual embeddings ({model_name})")
        logger.info("Note: First run will download the model (~2GB)")
        
        # Model configuration for multilingual-e5-large
        model_kwargs = {
            'device': 'cpu',  # Use CPU (change to 'cuda' for GPU)
        }
        
        encode_kwargs = {
            'normalize_embeddings': True,  # Normalize embeddings for cosine similarity
            'batch_size': 32,  # Batch size for encoding
        }
        
        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
        
        logger.info(f"✓ Multilingual embeddings initialized (dimension: 1024)")
        logger.info(f"✓ Model: {model_name}")
        logger.info("✓ Supports 100+ languages including Hindi, Tamil, Telugu, etc.")
        
        return embeddings
    
    @staticmethod
    def get_embedding_dimension(model_type: str) -> int:
        """
        Get the embedding dimension for a model type.
        
        Args:
            model_type: Type of embedding model ("google" or "multilingual")
            
        Returns:
            Embedding dimension
        """
        if model_type == "google":
            return 768
        elif model_type == "multilingual":
            return 1024
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def get_model_info(model_type: str) -> dict:
        """
        Get information about an embedding model.
        
        Args:
            model_type: Type of embedding model ("google" or "multilingual")
            
        Returns:
            Dictionary with model information
        """
        if model_type == "google":
            return {
                "type": "google",
                "name": "text-embedding-004",
                "dimension": 768,
                "languages": ["English (primary)"],
                "description": "Google's text embedding model, optimized for English"
            }
        elif model_type == "multilingual":
            return {
                "type": "multilingual",
                "name": "intfloat/multilingual-e5-large",
                "dimension": 1024,
                "languages": ["100+ languages including Hindi, Tamil, Telugu, etc."],
                "description": "Multilingual embedding model for cross-lingual semantic search"
            }
        else:
            raise ValueError(f"Unknown model type: {model_type}")


def create_embedding_model_from_config(config) -> Union[GoogleGenerativeAIEmbeddings, HuggingFaceEmbeddings]:
    """
    Create embedding model from configuration.
    
    Args:
        config: Configuration object with embedding settings
        
    Returns:
        Embedding model instance
    """
    model_type = config.get("EMBEDDING_MODEL_TYPE", "google")
    model_name = config.get("EMBEDDING_MODEL_NAME")
    api_key = config.get("GEMINI_API_KEY")
    
    logger.info(f"Creating embedding model: type={model_type}")
    
    return EmbeddingModelFactory.create_embedding_model(
        model_type=model_type,
        model_name=model_name,
        api_key=api_key
    )
