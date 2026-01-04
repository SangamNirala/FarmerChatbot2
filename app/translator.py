"""
Translation Module
Translates queries and responses between languages for multilingual support.
Enhancement: Process queries in farmer's native language.
"""

import logging
import re
from typing import Optional, Dict, Any, Tuple, List
from deep_translator import GoogleTranslator
from deep_translator.exceptions import TranslationNotFound, NotValidPayload

logger = logging.getLogger(__name__)


class TranslationError(Exception):
    """Raised when translation fails."""
    pass


class Translator:
    """
    Translates text between languages using Google Translate.
    
    Supports translation of:
    - User queries from regional languages to English for processing
    - System responses from English back to user's language
    
    Enhancement: Enables farmers to interact in their native language
    while the system processes queries in English.
    
    Features:
    - Preserves formatting (bullet points, numbered lists)
    - Handles agricultural terminology
    - Provides translation confidence scores
    """
    
    # Language code mapping (langdetect -> Google Translate)
    LANGUAGE_CODE_MAP = {
        'en': 'en',
        'hi': 'hi',
        'ta': 'ta',
        'te': 'te',
        'mr': 'mr',
        'bn': 'bn',
        'gu': 'gu',
        'kn': 'kn',
        'ml': 'ml',
        'pa': 'pa',
        'ur': 'ur',
    }
    
    # Agricultural terminology that should be preserved or handled carefully
    AGRICULTURAL_TERMS = {
        'citrus canker': ['सिट्रस कैंकर', 'சிட்ரஸ் கேங்கர்', 'సిట్రస్ క్యాంకర్'],
        'citrus greening': ['सिट्रस ग्रीनिंग', 'சிட்ரஸ் கிரீனிங்', 'సిట్రస్ గ్రీనింగ్'],
        'huanglongbing': ['हुआंगलोंगबिंग', 'ஹுவாங்லாங்பிங்', 'హువాంగ్లాంగ్బింగ్'],
        'HLB': ['एचएलबी', 'எச்எல்பி', 'హెచ్ఎల్బి'],
        'asian citrus psyllid': ['एशियाई सिट्रस सिलिड', 'ஆசிய சிட்ரஸ் சைலிட்', 'ఆసియా సిట్రస్ సైలిడ్'],
        'fungicide': ['कवकनाशी', 'பூஞ்சைக் கொல்லி', 'శిలీంద్ర నాశిని'],
        'pesticide': ['कीटनाशक', 'பூச்சிக்கொல்லி', 'పురుగుమందు'],
        'subsidy': ['सब्सिडी', 'மானியம்', 'సబ్సిడీ'],
        'scheme': ['योजना', 'திட்டம்', 'పథకం'],
    }
    
    def __init__(self, enabled: bool = True):
        """
        Initialize translator.
        
        Args:
            enabled: Whether translation is enabled (default: True)
        """
        self.enabled = enabled
        logger.info(f"Translator initialized (enabled: {enabled})")
    
    def _extract_formatting_markers(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Extract formatting markers (bullet points, numbers) from text.
        
        Args:
            text: Text with formatting
            
        Returns:
            Tuple of (text_without_markers, list of marker positions)
        """
        markers = []
        
        # Pattern for numbered lists (1. 2. 3. etc.)
        numbered_pattern = r'^(\d+)\.\s+'
        # Pattern for bullet points (-, *, •)
        bullet_pattern = r'^([•\-\*])\s+'
        
        lines = text.split('\n')
        processed_lines = []
        
        for i, line in enumerate(lines):
            # Check for numbered list
            numbered_match = re.match(numbered_pattern, line.strip())
            if numbered_match:
                markers.append({
                    'line': i,
                    'type': 'numbered',
                    'marker': numbered_match.group(1),
                    'original': numbered_match.group(0)
                })
                # Remove the marker for translation
                processed_lines.append(re.sub(numbered_pattern, '', line.strip()))
                continue
            
            # Check for bullet point
            bullet_match = re.match(bullet_pattern, line.strip())
            if bullet_match:
                markers.append({
                    'line': i,
                    'type': 'bullet',
                    'marker': bullet_match.group(1),
                    'original': bullet_match.group(0)
                })
                # Remove the marker for translation
                processed_lines.append(re.sub(bullet_pattern, '', line.strip()))
                continue
            
            # No marker found
            processed_lines.append(line)
        
        return '\n'.join(processed_lines), markers
    
    def _restore_formatting_markers(self, text: str, markers: List[Dict[str, Any]]) -> str:
        """
        Restore formatting markers to translated text.
        
        Args:
            text: Translated text without markers
            markers: List of marker positions from extraction
            
        Returns:
            Text with formatting markers restored
        """
        if not markers:
            return text
        
        lines = text.split('\n')
        
        for marker_info in markers:
            line_idx = marker_info['line']
            if line_idx < len(lines):
                marker_type = marker_info['type']
                
                if marker_type == 'numbered':
                    # Restore numbered list marker
                    lines[line_idx] = f"{marker_info['marker']}. {lines[line_idx].strip()}"
                elif marker_type == 'bullet':
                    # Restore bullet point marker
                    lines[line_idx] = f"{marker_info['marker']} {lines[line_idx].strip()}"
        
        return '\n'.join(lines)
    
    def _calculate_confidence_score(
        self,
        original_text: str,
        translated_text: str,
        source_language: str,
        target_language: str
    ) -> float:
        """
        Calculate confidence score for translation.
        
        Confidence is based on:
        - Text length (longer texts may have lower confidence)
        - Presence of agricultural terms (may affect translation quality)
        - Language pair (some pairs translate better than others)
        
        Args:
            original_text: Original text
            translated_text: Translated text
            source_language: Source language code
            target_language: Target language code
            
        Returns:
            Confidence score between 0.0 and 1.0
        """
        confidence = 1.0
        
        # Factor 1: Text length (longer texts may have lower confidence)
        text_length = len(original_text)
        if text_length > 1000:
            confidence -= 0.1
        elif text_length > 500:
            confidence -= 0.05
        
        # Factor 2: Check for agricultural terminology
        # Agricultural terms may not translate perfectly
        lower_text = original_text.lower()
        term_count = sum(1 for term in self.AGRICULTURAL_TERMS.keys() if term in lower_text)
        if term_count > 5:
            confidence -= 0.1
        elif term_count > 2:
            confidence -= 0.05
        
        # Factor 3: Language pair quality
        # Some language pairs translate better than others
        # English <-> Hindi typically has good quality
        # English <-> Tamil/Telugu may have slightly lower quality
        if target_language in ['ta', 'te', 'ml', 'kn']:
            confidence -= 0.05
        
        # Factor 4: Check if translation seems valid
        # If translated text is empty or too short, reduce confidence
        if not translated_text or len(translated_text) < len(original_text) * 0.3:
            confidence -= 0.2
        
        # Ensure confidence is between 0.0 and 1.0
        return max(0.0, min(1.0, confidence))
    
    def translate_to_english(self, text: str, source_language: str) -> Tuple[str, Dict[str, Any]]:
        """
        Translate text from source language to English.
        
        Args:
            text: Text to translate
            source_language: Source language code (e.g., 'hi', 'ta')
            
        Returns:
            Tuple of (translated_text, metadata)
            metadata contains:
                - original_text: Original text before translation
                - source_language: Source language code
                - target_language: Target language code ('en')
                - translation_performed: Whether translation was performed
                
        Raises:
            TranslationError: If translation fails
        """
        if not self.enabled:
            logger.info("Translation disabled, returning original text")
            return text, {
                'original_text': text,
                'source_language': source_language,
                'target_language': 'en',
                'translation_performed': False
            }
        
        # If already English, no translation needed
        if source_language == 'en':
            logger.info("Text is already in English, no translation needed")
            return text, {
                'original_text': text,
                'source_language': 'en',
                'target_language': 'en',
                'translation_performed': False
            }
        
        # Validate input
        if not text or not text.strip():
            raise TranslationError("Cannot translate empty text")
        
        # Map language code
        source_lang = self.LANGUAGE_CODE_MAP.get(source_language, source_language)
        
        try:
            # Translate to English
            translator = GoogleTranslator(source=source_lang, target='en')
            translated_text = translator.translate(text)
            
            logger.info(
                f"Translated from {source_language} to English: "
                f"'{text[:50]}...' -> '{translated_text[:50]}...'"
            )
            
            return translated_text, {
                'original_text': text,
                'source_language': source_language,
                'target_language': 'en',
                'translation_performed': True
            }
            
        except (TranslationNotFound, NotValidPayload) as e:
            error_msg = f"Translation failed from {source_language} to English: {str(e)}"
            logger.error(error_msg)
            raise TranslationError(error_msg) from e
        except Exception as e:
            error_msg = f"Unexpected translation error: {str(e)}"
            logger.error(error_msg)
            raise TranslationError(error_msg) from e
    
    def translate_from_english(self, text: str, target_language: str) -> Tuple[str, Dict[str, Any]]:
        """
        Translate text from English to target language.
        
        This method:
        - Preserves formatting (bullet points, numbered lists)
        - Handles agricultural terminology
        - Provides translation confidence scores
        
        Args:
            text: Text to translate (in English)
            target_language: Target language code (e.g., 'hi', 'ta')
            
        Returns:
            Tuple of (translated_text, metadata)
            metadata contains:
                - original_text: Original text before translation
                - source_language: Source language code ('en')
                - target_language: Target language code
                - translation_performed: Whether translation was performed
                - confidence_score: Translation confidence (0.0 to 1.0)
                - formatting_preserved: Whether formatting was preserved
                
        Raises:
            TranslationError: If translation fails
        """
        if not self.enabled:
            logger.info("Translation disabled, returning original text")
            return text, {
                'original_text': text,
                'source_language': 'en',
                'target_language': target_language,
                'translation_performed': False,
                'confidence_score': 1.0,
                'formatting_preserved': True
            }
        
        # If target is English, no translation needed
        if target_language == 'en':
            logger.info("Target language is English, no translation needed")
            return text, {
                'original_text': text,
                'source_language': 'en',
                'target_language': 'en',
                'translation_performed': False,
                'confidence_score': 1.0,
                'formatting_preserved': True
            }
        
        # Validate input
        if not text or not text.strip():
            raise TranslationError("Cannot translate empty text")
        
        # Map language code
        target_lang = self.LANGUAGE_CODE_MAP.get(target_language, target_language)
        
        try:
            # Step 1: Extract formatting markers
            text_without_markers, markers = self._extract_formatting_markers(text)
            
            # Step 2: Translate the text
            translator = GoogleTranslator(source='en', target=target_lang)
            translated_text = translator.translate(text_without_markers)
            
            # Step 3: Restore formatting markers
            final_text = self._restore_formatting_markers(translated_text, markers)
            
            # Step 4: Calculate confidence score
            confidence = self._calculate_confidence_score(
                text, final_text, 'en', target_language
            )
            
            logger.info(
                f"Translated from English to {target_language}: "
                f"'{text[:50]}...' -> '{final_text[:50]}...' "
                f"(confidence: {confidence:.2f})"
            )
            
            return final_text, {
                'original_text': text,
                'source_language': 'en',
                'target_language': target_language,
                'translation_performed': True,
                'confidence_score': confidence,
                'formatting_preserved': len(markers) > 0
            }
            
        except (TranslationNotFound, NotValidPayload) as e:
            error_msg = f"Translation failed from English to {target_language}: {str(e)}"
            logger.error(error_msg)
            raise TranslationError(error_msg) from e
        except Exception as e:
            error_msg = f"Unexpected translation error: {str(e)}"
            logger.error(error_msg)
            raise TranslationError(error_msg) from e
    
    def translate_query(
        self,
        query: str,
        source_language: str
    ) -> Dict[str, Any]:
        """
        Translate a user query to English for processing.
        
        This is a convenience method that wraps translate_to_english
        and returns a structured result suitable for query processing.
        
        Args:
            query: User query in any supported language
            source_language: Detected language of the query
            
        Returns:
            Dictionary with:
                - translated_query: Query translated to English
                - original_query: Original query text
                - original_language: Original language code
                - translation_performed: Whether translation was performed
                
        Raises:
            TranslationError: If translation fails
        """
        translated_text, metadata = self.translate_to_english(query, source_language)
        
        return {
            'translated_query': translated_text,
            'original_query': metadata['original_text'],
            'original_language': metadata['source_language'],
            'translation_performed': metadata['translation_performed']
        }
    
    def translate_response(
        self,
        response: str,
        target_language: str
    ) -> Dict[str, Any]:
        """
        Translate a system response to the user's language.
        
        This is a convenience method that wraps translate_from_english
        and returns a structured result suitable for response delivery.
        
        Features:
        - Preserves formatting (bullet points, numbered lists)
        - Handles agricultural terminology
        - Provides translation confidence scores
        
        Args:
            response: System response in English
            target_language: Target language for the response
            
        Returns:
            Dictionary with:
                - translated_response: Response translated to target language
                - original_response: Original response in English
                - target_language: Target language code
                - translation_performed: Whether translation was performed
                - confidence_score: Translation confidence (0.0 to 1.0)
                - formatting_preserved: Whether formatting was preserved
                
        Raises:
            TranslationError: If translation fails
        """
        translated_text, metadata = self.translate_from_english(response, target_language)
        
        return {
            'translated_response': translated_text,
            'original_response': metadata['original_text'],
            'target_language': metadata['target_language'],
            'translation_performed': metadata['translation_performed'],
            'confidence_score': metadata['confidence_score'],
            'formatting_preserved': metadata['formatting_preserved']
        }
    
    def is_enabled(self) -> bool:
        """
        Check if translation is enabled.
        
        Returns:
            True if translation is enabled, False otherwise
        """
        return self.enabled
    
    def get_supported_languages(self) -> list:
        """
        Get list of supported language codes.
        
        Returns:
            List of supported language codes
        """
        return list(self.LANGUAGE_CODE_MAP.keys())


def create_translator(enabled: bool = True) -> Translator:
    """
    Factory function to create a Translator instance.
    
    Args:
        enabled: Whether translation is enabled
        
    Returns:
        Translator instance
    """
    return Translator(enabled=enabled)
