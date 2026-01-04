"""
Configuration Management
Handles environment variable loading and validation.
Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 9.6
"""

import os
import logging
from typing import Optional, Dict, Any
from pathlib import Path
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class ConfigurationError(Exception):
    """Raised when configuration is invalid or incomplete."""
    pass


class Config:
    """
    Application configuration manager.
    
    Implements Requirements:
    - 9.1: Read LLM API keys from environment variables
    - 9.2: Read vector database configuration from environment variables
    - 9.3: Read LangChain tracing configuration from environment variables
    - 9.4: Provide .env.example file documenting required variables
    - 9.5: Validate required environment variables at startup
    - 9.6: Fail fast with clear error messages when variables are missing
    """
    
    # Required environment variables
    REQUIRED_VARS = [
        "GEMINI_API_KEY",
    ]
    
    # Optional environment variables with defaults
    OPTIONAL_VARS = {
        "VECTOR_STORE_PATH": "./data/vector_stores",
        "ENVIRONMENT": "development",
        "LOG_LEVEL": "INFO",
        "HOST": "0.0.0.0",
        "PORT": "8000",
        "MAX_QUERY_LENGTH": "10000",
        "RETRIEVAL_TOP_K": "4",
        "SIMILARITY_THRESHOLD": "0.7",
        "LANGCHAIN_TRACING_V2": "false",
        "LANGCHAIN_API_KEY": "",
        "LANGCHAIN_PROJECT": "agriculture-chatbot",
        # Re-ranking configuration (Bonus Feature)
        "RERANKING_ENABLED": "true",
        "RERANKING_MODEL": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "RERANKING_TOP_K": "3",
        "RERANKING_INITIAL_K": "10",
        # Contextual re-ranking configuration (Advanced Feature)
        "CONTEXTUAL_RERANKING_ENABLED": "false",
        "CONTEXT_BOOST_FACTOR": "0.15",
        # Diversity re-ranking configuration (Advanced Feature)
        "DIVERSITY_RERANKING_ENABLED": "false",
        "RELEVANCE_WEIGHT": "0.7",
        "DIVERSITY_WEIGHT": "0.3",
        # Hybrid search configuration (Advanced RAG Feature)
        "HYBRID_SEARCH_ENABLED": "true",
        "BM25_WEIGHT": "0.4",
        "SEMANTIC_WEIGHT": "0.6",
        "FUSION_METHOD": "rrf",
        "RRF_K": "60",
        # Query expansion configuration (Advanced RAG Feature)
        "QUERY_EXPANSION_ENABLED": "true",
        "MAX_SYNONYMS_PER_TERM": "3",
        "SPELL_CORRECTION_ENABLED": "true",
        "DOMAIN_SPELL_CORRECTION_ENABLED": "true",  # Task 37.2: Domain-specific spell correction
        "MIXED_LANGUAGE_NORMALIZATION_ENABLED": "true",  # Task 37.4: Mixed-language normalization
        # Query decomposition configuration (Advanced RAG Feature)
        "QUERY_DECOMPOSITION_ENABLED": "true",
        # Confidence scoring configuration (Advanced Feature)
        "CONFIDENCE_THRESHOLD": "0.5",
        # Out-of-scope detection configuration (Task 35.1)
        "OUT_OF_SCOPE_THRESHOLD": "0.3",
        # Scope analysis configuration (Task 35.2)
        "SCOPE_ANALYSIS_ENABLED": "true",
        # Fallback response configuration (Task 35.3)
        "FALLBACK_RESPONSE_ENABLED": "true",
        # Related topic suggestion configuration (Task 35.4)
        "SUGGEST_RELATED_TOPICS": "true",
        "MAX_SUGGESTED_TOPICS": "3",
        # Scope detection logging configuration (Task 35.5)
        "LOG_OUT_OF_SCOPE_QUERIES": "true",
        # Ambiguity detection configuration (Clarification Feature)
        "AMBIGUITY_THRESHOLD": "0.6",
        "CLARIFICATION_ENABLED": "true",
        # Multilingual support configuration (Advanced Feature)
        "SUPPORTED_LANGUAGES": "en,hi,ta,te,mr,bn,gu,kn,ml,pa,ur",
        "TRANSLATION_ENABLED": "true",
        # Embedding model configuration (Multilingual Feature)
        "EMBEDDING_MODEL_TYPE": "multilingual",  # "google" or "multilingual"
        "EMBEDDING_MODEL_NAME": "intfloat/multilingual-e5-large",  # HuggingFace model name
        "EMBEDDING_DIMENSION": "1024",  # Dimension for multilingual-e5-large
        # Speech-to-Text configuration (Voice Interface Feature)
        "SPEECH_TO_TEXT_ENABLED": "true",
        # Text-to-Speech configuration (Voice Interface Feature)
        "TEXT_TO_SPEECH_ENABLED": "true",
        "TTS_OUTPUT_DIR": "./data/audio_output",
        "TTS_SLOW_SPEECH": "false",
        # Source citation configuration (Enhanced Citations Feature - Task 33.7)
        "INCLUDE_CITATIONS": "true",
        "CITATION_FORMAT": "inline",  # inline, footnote, bibliography
        "MIN_CITATION_CONFIDENCE": "0.5",  # Only cite sources above this threshold
        "MAX_CITATIONS_PER_RESPONSE": "5",  # Limit number of citations
        "INCLUDE_SOURCE_EXCERPTS": "true",  # Include brief excerpts in citations
        "INCLUDE_CONFIDENCE": "true",
        "INCLUDE_RELEVANCE": "false",
        "INCLUDE_EXCERPT": "false",
        "SORT_BY_CONFIDENCE": "true",
    }
    
    def __init__(self, env_file: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            env_file: Path to .env file (default: .env in current directory)
        """
        # Load environment variables from .env file
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()
        
        # Store configuration
        self._config: Dict[str, Any] = {}
        
        # Validate and load configuration
        self._load_configuration()
    
    def _load_configuration(self):
        """
        Load and validate all configuration variables.
        
        Implements Requirements 9.5 and 9.6:
        - Validate required variables at startup
        - Fail fast with clear error messages
        
        Raises:
            ConfigurationError: If required variables are missing
        """
        logger.info("Loading configuration from environment variables...")
        
        # Check required variables
        missing_vars = []
        for var_name in self.REQUIRED_VARS:
            value = os.getenv(var_name)
            if not value or not value.strip():
                missing_vars.append(var_name)
            else:
                self._config[var_name] = value.strip()
                logger.info(f"✓ {var_name}: {'*' * 10} (set)")
        
        # If any required variables are missing, fail fast
        if missing_vars:
            error_msg = self._generate_missing_vars_error(missing_vars)
            logger.error(error_msg)
            raise ConfigurationError(error_msg)
        
        # Load optional variables with defaults
        for var_name, default_value in self.OPTIONAL_VARS.items():
            value = os.getenv(var_name, default_value)
            self._config[var_name] = value
            
            # Log optional variables (mask sensitive ones)
            if "KEY" in var_name or "API" in var_name:
                if value and value != default_value:
                    logger.info(f"✓ {var_name}: {'*' * 10} (set)")
                else:
                    logger.info(f"  {var_name}: (not set, using default)")
            else:
                logger.info(f"✓ {var_name}: {value}")
        
        logger.info("✓ Configuration loaded successfully")
    
    def _generate_missing_vars_error(self, missing_vars: list) -> str:
        """
        Generate clear error message for missing variables.
        
        Implements Requirement 9.6: Clear error messages for missing variables.
        
        Args:
            missing_vars: List of missing variable names
            
        Returns:
            Formatted error message with instructions
        """
        error_lines = [
            "=" * 70,
            "CONFIGURATION ERROR: Required environment variables are missing",
            "=" * 70,
            "",
            "The following required environment variables are not set:",
            ""
        ]
        
        for var in missing_vars:
            error_lines.append(f"  ✗ {var}")
        
        error_lines.extend([
            "",
            "To fix this:",
            "1. Create a .env file in the project root (or copy .env.example)",
            "2. Add the missing variables with appropriate values:",
            ""
        ])
        
        for var in missing_vars:
            if var == "GEMINI_API_KEY":
                error_lines.append(f"   {var}=your_api_key_here")
                error_lines.append(f"   # Get your API key from: https://makersuite.google.com/app/apikey")
            else:
                error_lines.append(f"   {var}=your_value_here")
        
        error_lines.extend([
            "",
            "3. Restart the application",
            "",
            "For more information, see .env.example",
            "=" * 70
        ])
        
        return "\n".join(error_lines)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        return self._config.get(key, default)
    
    def get_int(self, key: str, default: int = 0) -> int:
        """
        Get configuration value as integer.
        
        Args:
            key: Configuration key
            default: Default value if key not found or conversion fails
            
        Returns:
            Configuration value as integer
        """
        try:
            value = self._config.get(key)
            if value is None:
                return default
            return int(value)
        except (ValueError, TypeError):
            logger.warning(f"Could not convert {key}={value} to int, using default: {default}")
            return default
    
    def get_float(self, key: str, default: float = 0.0) -> float:
        """
        Get configuration value as float.
        
        Args:
            key: Configuration key
            default: Default value if key not found or conversion fails
            
        Returns:
            Configuration value as float
        """
        try:
            value = self._config.get(key)
            if value is None:
                return default
            return float(value)
        except (ValueError, TypeError):
            logger.warning(f"Could not convert {key}={value} to float, using default: {default}")
            return default
    
    def get_bool(self, key: str, default: bool = False) -> bool:
        """
        Get configuration value as boolean.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            
        Returns:
            Configuration value as boolean
        """
        value = self._config.get(key)
        if value is None:
            return default
        
        # Handle string boolean values
        if isinstance(value, str):
            return value.lower() in ('true', '1', 'yes', 'on')
        
        return bool(value)
    
    def get_list(self, key: str, default: Optional[list] = None, separator: str = ',') -> list:
        """
        Get configuration value as list.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            separator: Separator character for splitting string values
            
        Returns:
            Configuration value as list
        """
        value = self._config.get(key)
        if value is None:
            return default or []
        
        # If already a list, return it
        if isinstance(value, list):
            return value
        
        # Split string by separator and strip whitespace
        if isinstance(value, str):
            return [item.strip() for item in value.split(separator) if item.strip()]
        
        # For other types, wrap in list
        return [value]
    
    def get_path(self, key: str, default: Optional[str] = None) -> Optional[Path]:
        """
        Get configuration value as Path object.
        
        Args:
            key: Configuration key
            default: Default value if key not found
            
        Returns:
            Configuration value as Path or None
        """
        value = self._config.get(key, default)
        if value is None:
            return None
        return Path(value)
    
    def validate_paths(self) -> Dict[str, bool]:
        """
        Validate that required paths exist.
        
        Returns:
            Dictionary mapping path names to existence status
        """
        results = {}
        
        # Check vector store path
        vector_store_path = self.get_path("VECTOR_STORE_PATH")
        if vector_store_path:
            results["vector_store_path"] = vector_store_path.exists()
            if not vector_store_path.exists():
                logger.warning(
                    f"Vector store path does not exist: {vector_store_path}. "
                    f"It will be created when vector stores are generated."
                )
        
        return results
    
    def is_langchain_tracing_enabled(self) -> bool:
        """
        Check if LangChain tracing is enabled.
        
        Implements Requirement 9.3: LangChain tracing configuration.
        
        Returns:
            True if tracing is enabled and configured
        """
        tracing_enabled = self.get_bool("LANGCHAIN_TRACING_V2", False)
        
        if tracing_enabled:
            api_key = self.get("LANGCHAIN_API_KEY")
            if not api_key:
                logger.warning(
                    "LANGCHAIN_TRACING_V2 is enabled but LANGCHAIN_API_KEY is not set. "
                    "Tracing will not work."
                )
                return False
            return True
        
        return False
    
    def validate_citation_config(self) -> Dict[str, Any]:
        """
        Validate citation configuration settings.
        
        Task 33.7: Citation Configuration Validation
        
        Returns:
            Dictionary with validation results and warnings
        """
        results = {
            "valid": True,
            "warnings": []
        }
        
        # Validate CITATION_FORMAT
        citation_format = self.get("CITATION_FORMAT", "inline").lower()
        valid_formats = ["inline", "footnote", "bibliography"]
        if citation_format not in valid_formats:
            results["warnings"].append(
                f"Invalid CITATION_FORMAT '{citation_format}'. "
                f"Valid options: {', '.join(valid_formats)}. Using default: 'inline'"
            )
            self._config["CITATION_FORMAT"] = "inline"
        
        # Validate MIN_CITATION_CONFIDENCE
        min_confidence = self.get_float("MIN_CITATION_CONFIDENCE", 0.5)
        if not 0.0 <= min_confidence <= 1.0:
            results["warnings"].append(
                f"MIN_CITATION_CONFIDENCE must be between 0.0 and 1.0. "
                f"Got: {min_confidence}. Using default: 0.5"
            )
            self._config["MIN_CITATION_CONFIDENCE"] = "0.5"
        
        # Validate MAX_CITATIONS_PER_RESPONSE
        max_citations = self.get_int("MAX_CITATIONS_PER_RESPONSE", 5)
        if max_citations < 1:
            results["warnings"].append(
                f"MAX_CITATIONS_PER_RESPONSE must be at least 1. "
                f"Got: {max_citations}. Using default: 5"
            )
            self._config["MAX_CITATIONS_PER_RESPONSE"] = "5"
        elif max_citations > 20:
            results["warnings"].append(
                f"MAX_CITATIONS_PER_RESPONSE is very high ({max_citations}). "
                f"Consider using a lower value for better readability."
            )
        
        # Log warnings
        for warning in results["warnings"]:
            logger.warning(f"Citation config: {warning}")
        
        # Log citation configuration summary
        if self.get_bool("INCLUDE_CITATIONS", True):
            logger.info("Citation Configuration:")
            logger.info(f"  Format: {self.get('CITATION_FORMAT', 'inline')}")
            logger.info(f"  Min Confidence: {self.get_float('MIN_CITATION_CONFIDENCE', 0.5)}")
            logger.info(f"  Max Citations: {self.get_int('MAX_CITATIONS_PER_RESPONSE', 5)}")
            logger.info(f"  Include Excerpts: {self.get_bool('INCLUDE_SOURCE_EXCERPTS', True)}")
        else:
            logger.info("Citations are disabled (INCLUDE_CITATIONS=false)")
        
        return results
    
    def validate_scope_detection_config(self) -> Dict[str, Any]:
        """
        Validate scope detection configuration settings.
        
        Task 35.8: Scope Detection Configuration Validation
        
        Returns:
            Dictionary with validation results and warnings
        """
        results = {
            "valid": True,
            "warnings": []
        }
        
        # Validate OUT_OF_SCOPE_THRESHOLD
        out_of_scope_threshold = self.get_float("OUT_OF_SCOPE_THRESHOLD", 0.3)
        if not 0.0 <= out_of_scope_threshold <= 1.0:
            results["warnings"].append(
                f"OUT_OF_SCOPE_THRESHOLD must be between 0.0 and 1.0. "
                f"Got: {out_of_scope_threshold}. Using default: 0.3"
            )
            self._config["OUT_OF_SCOPE_THRESHOLD"] = "0.3"
        
        # Validate MAX_SUGGESTED_TOPICS
        max_suggested_topics = self.get_int("MAX_SUGGESTED_TOPICS", 3)
        if max_suggested_topics < 1:
            results["warnings"].append(
                f"MAX_SUGGESTED_TOPICS must be at least 1. "
                f"Got: {max_suggested_topics}. Using default: 3"
            )
            self._config["MAX_SUGGESTED_TOPICS"] = "3"
        elif max_suggested_topics > 10:
            results["warnings"].append(
                f"MAX_SUGGESTED_TOPICS is very high ({max_suggested_topics}). "
                f"Consider using a lower value (3-5) for better user experience."
            )
        
        # Check for logical consistency
        scope_analysis_enabled = self.get_bool("SCOPE_ANALYSIS_ENABLED", True)
        fallback_enabled = self.get_bool("FALLBACK_RESPONSE_ENABLED", True)
        suggest_topics = self.get_bool("SUGGEST_RELATED_TOPICS", True)
        
        if not scope_analysis_enabled and (fallback_enabled or suggest_topics):
            results["warnings"].append(
                "SCOPE_ANALYSIS_ENABLED is false, but FALLBACK_RESPONSE_ENABLED or "
                "SUGGEST_RELATED_TOPICS is true. Fallback responses and topic suggestions "
                "require scope analysis to be enabled."
            )
        
        # Log warnings
        for warning in results["warnings"]:
            logger.warning(f"Scope detection config: {warning}")
        
        # Log scope detection configuration summary
        logger.info("Scope Detection Configuration:")
        logger.info(f"  Out-of-Scope Threshold: {self.get_float('OUT_OF_SCOPE_THRESHOLD', 0.3)}")
        logger.info(f"  Scope Analysis Enabled: {self.get_bool('SCOPE_ANALYSIS_ENABLED', True)}")
        logger.info(f"  Fallback Response Enabled: {self.get_bool('FALLBACK_RESPONSE_ENABLED', True)}")
        logger.info(f"  Suggest Related Topics: {self.get_bool('SUGGEST_RELATED_TOPICS', True)}")
        logger.info(f"  Max Suggested Topics: {self.get_int('MAX_SUGGESTED_TOPICS', 3)}")
        logger.info(f"  Log Out-of-Scope Queries: {self.get_bool('LOG_OUT_OF_SCOPE_QUERIES', True)}")
        
        return results
    
    def get_citation_config(self) -> Dict[str, Any]:
        """
        Get citation configuration as a dictionary.
        
        Task 33.7: Citation Configuration Access
        
        Returns:
            Dictionary with all citation configuration settings
        """
        return {
            "include_citations": self.get_bool("INCLUDE_CITATIONS", True),
            "citation_format": self.get("CITATION_FORMAT", "inline").lower(),
            "min_citation_confidence": self.get_float("MIN_CITATION_CONFIDENCE", 0.5),
            "max_citations_per_response": self.get_int("MAX_CITATIONS_PER_RESPONSE", 5),
            "include_source_excerpts": self.get_bool("INCLUDE_SOURCE_EXCERPTS", True),
            "include_confidence": self.get_bool("INCLUDE_CONFIDENCE", True),
            "include_relevance": self.get_bool("INCLUDE_RELEVANCE", False),
            "sort_by_confidence": self.get_bool("SORT_BY_CONFIDENCE", True),
        }
    
    def get_scope_detection_config(self) -> Dict[str, Any]:
        """
        Get scope detection configuration as a dictionary.
        
        Task 35.8: Scope Detection Configuration Access
        
        Returns:
            Dictionary with all scope detection configuration settings
        """
        return {
            "out_of_scope_threshold": self.get_float("OUT_OF_SCOPE_THRESHOLD", 0.3),
            "scope_analysis_enabled": self.get_bool("SCOPE_ANALYSIS_ENABLED", True),
            "fallback_response_enabled": self.get_bool("FALLBACK_RESPONSE_ENABLED", True),
            "suggest_related_topics": self.get_bool("SUGGEST_RELATED_TOPICS", True),
            "max_suggested_topics": self.get_int("MAX_SUGGESTED_TOPICS", 3),
            "log_out_of_scope_queries": self.get_bool("LOG_OUT_OF_SCOPE_QUERIES", True),
        }
    
    def get_summary(self) -> Dict[str, Any]:
        """
        Get configuration summary (safe for logging).
        
        Returns:
            Dictionary with configuration summary (sensitive values masked)
        """
        summary = {}
        
        for key, value in self._config.items():
            # Mask sensitive values
            if "KEY" in key or "API" in key or "PASSWORD" in key or "SECRET" in key:
                if value:
                    summary[key] = "***" + value[-4:] if len(value) > 4 else "****"
                else:
                    summary[key] = "(not set)"
            else:
                summary[key] = value
        
        return summary
    
    def __repr__(self) -> str:
        """String representation of configuration."""
        return f"Config(vars={len(self._config)})"


# Global configuration instance
_config: Optional[Config] = None


def get_config(reload: bool = False) -> Config:
    """
    Get global configuration instance.
    
    Args:
        reload: Force reload configuration from environment
        
    Returns:
        Config instance
        
    Raises:
        ConfigurationError: If configuration is invalid
    """
    global _config
    
    if _config is None or reload:
        _config = Config()
    
    return _config


def validate_configuration() -> Config:
    """
    Validate configuration and return Config instance.
    
    This is the main entry point for configuration validation.
    Should be called at application startup.
    
    Implements Requirements 9.5 and 9.6:
    - Validate required variables at startup
    - Fail fast with clear error messages
    
    Task 33.7: Validate citation configuration at startup
    Task 35.8: Validate scope detection configuration at startup
    
    Returns:
        Validated Config instance
        
    Raises:
        ConfigurationError: If configuration is invalid
    """
    try:
        config = get_config(reload=True)
        
        # Validate paths
        path_status = config.validate_paths()
        
        # Validate citation configuration (Task 33.7)
        citation_validation = config.validate_citation_config()
        
        # Validate scope detection configuration (Task 35.8)
        scope_detection_validation = config.validate_scope_detection_config()
        
        # Log configuration summary
        logger.info("Configuration validation complete")
        logger.info(f"Configuration summary: {config.get_summary()}")
        
        return config
        
    except ConfigurationError:
        # Re-raise configuration errors
        raise
    except Exception as e:
        # Wrap unexpected errors
        error_msg = f"Unexpected error during configuration validation: {str(e)}"
        logger.error(error_msg)
        raise ConfigurationError(error_msg) from e
