"""
Language Detection Module
Detects the language of user queries to support multilingual interactions.
Enhancement: Support regional languages for better farmer accessibility.
"""

import logging
from typing import Optional, Dict, Any
from langdetect import detect, detect_langs, LangDetectException
from langdetect import DetectorFactory

logger = logging.getLogger(__name__)

# Set seed for consistent results
DetectorFactory.seed = 0


class LanguageDetectionError(Exception):
    """Raised when language detection fails."""
    pass


class LanguageDetector:
    """
    Detects the language of user queries.
    
    Supports multiple languages including:
    - English (en)
    - Hindi (hi)
    - Tamil (ta)
    - Telugu (te)
    - Marathi (mr)
    - Bengali (bn)
    - Gujarati (gu)
    - Kannada (kn)
    - Malayalam (ml)
    - Punjabi (pa)
    - Urdu (ur)
    
    Enhancement: Enables multilingual support for farmers who prefer
    to communicate in their native language.
    """
    
    # Language code to name mapping
    LANGUAGE_NAMES = {
        'en': 'English',
        'hi': 'Hindi',
        'ta': 'Tamil',
        'te': 'Telugu',
        'mr': 'Marathi',
        'bn': 'Bengali',
        'gu': 'Gujarati',
        'kn': 'Kannada',
        'ml': 'Malayalam',
        'pa': 'Punjabi',
        'ur': 'Urdu',
    }
    
    def __init__(self, supported_languages: Optional[list] = None):
        """
        Initialize language detector.
        
        Args:
            supported_languages: List of supported language codes (e.g., ['en', 'hi', 'ta'])
                                If None, all languages are supported.
        """
        self.supported_languages = supported_languages or list(self.LANGUAGE_NAMES.keys())
        logger.info(f"LanguageDetector initialized with supported languages: {self.supported_languages}")
    
    def detect_language(self, text: str) -> str:
        """
        Detect the language of the given text.
        
        Args:
            text: Input text to detect language
            
        Returns:
            Language code (e.g., 'en', 'hi', 'ta')
            
        Raises:
            LanguageDetectionError: If language detection fails
        """
        if not text or not text.strip():
            raise LanguageDetectionError("Cannot detect language of empty text")
        
        try:
            # Detect language
            detected_lang = detect(text)
            
            # Check if detected language is supported
            if detected_lang not in self.supported_languages:
                logger.warning(
                    f"Detected language '{detected_lang}' is not in supported languages. "
                    f"Defaulting to English."
                )
                return 'en'
            
            logger.info(f"Detected language: {detected_lang} ({self.get_language_name(detected_lang)})")
            return detected_lang
            
        except LangDetectException as e:
            error_msg = f"Language detection failed: {str(e)}"
            logger.error(error_msg)
            raise LanguageDetectionError(error_msg) from e
    
    def detect_language_with_confidence(self, text: str) -> Dict[str, Any]:
        """
        Detect language with confidence scores for all possible languages.
        
        Args:
            text: Input text to detect language
            
        Returns:
            Dictionary with:
                - language: Detected language code
                - language_name: Human-readable language name
                - confidence: Confidence score (0.0 to 1.0)
                - probabilities: List of all language probabilities
                
        Raises:
            LanguageDetectionError: If language detection fails
        """
        if not text or not text.strip():
            raise LanguageDetectionError("Cannot detect language of empty text")
        
        try:
            # Detect language with probabilities
            lang_probs = detect_langs(text)
            
            # Get the most probable language
            top_lang = lang_probs[0]
            detected_lang = top_lang.lang
            confidence = top_lang.prob
            
            # Check if detected language is supported
            if detected_lang not in self.supported_languages:
                logger.warning(
                    f"Detected language '{detected_lang}' (confidence: {confidence:.2f}) "
                    f"is not in supported languages. Defaulting to English."
                )
                detected_lang = 'en'
                confidence = 0.5  # Lower confidence for fallback
            
            # Build result
            result = {
                'language': detected_lang,
                'language_name': self.get_language_name(detected_lang),
                'confidence': confidence,
                'probabilities': [
                    {
                        'language': lp.lang,
                        'language_name': self.get_language_name(lp.lang),
                        'probability': lp.prob
                    }
                    for lp in lang_probs
                ]
            }
            
            logger.info(
                f"Detected language: {detected_lang} ({result['language_name']}) "
                f"with confidence: {confidence:.2f}"
            )
            
            return result
            
        except LangDetectException as e:
            error_msg = f"Language detection failed: {str(e)}"
            logger.error(error_msg)
            raise LanguageDetectionError(error_msg) from e
    
    def is_supported_language(self, language_code: str) -> bool:
        """
        Check if a language is supported.
        
        Args:
            language_code: Language code to check (e.g., 'en', 'hi')
            
        Returns:
            True if language is supported, False otherwise
        """
        return language_code in self.supported_languages
    
    def get_language_name(self, language_code: str) -> str:
        """
        Get human-readable language name from code.
        
        Args:
            language_code: Language code (e.g., 'en', 'hi')
            
        Returns:
            Language name (e.g., 'English', 'Hindi')
        """
        return self.LANGUAGE_NAMES.get(language_code, language_code.upper())
    
    def get_supported_languages(self) -> list:
        """
        Get list of supported language codes.
        
        Returns:
            List of supported language codes
        """
        return self.supported_languages.copy()
    
    def get_supported_languages_info(self) -> list:
        """
        Get detailed information about supported languages.
        
        Returns:
            List of dictionaries with language code and name
        """
        return [
            {
                'code': lang_code,
                'name': self.get_language_name(lang_code)
            }
            for lang_code in self.supported_languages
        ]


def create_language_detector(supported_languages: Optional[list] = None) -> LanguageDetector:
    """
    Factory function to create a LanguageDetector instance.
    
    Args:
        supported_languages: List of supported language codes
        
    Returns:
        LanguageDetector instance
    """
    return LanguageDetector(supported_languages=supported_languages)
