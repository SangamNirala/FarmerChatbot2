"""
Text-to-Speech Module
Converts text responses to audio files for voice response support.
Enhancement: Return audio responses to farmers.
"""

import logging
import os
import tempfile
import base64
from typing import Optional, Dict, Any, Literal
from pathlib import Path
from gtts import gTTS
from gtts.lang import tts_langs

logger = logging.getLogger(__name__)


class TextToSpeechError(Exception):
    """Raised when text-to-speech conversion fails."""
    pass


class TextToSpeech:
    """
    Converts text to speech audio files using Google Text-to-Speech (gTTS).
    
    Supports:
    - Multiple languages (Hindi, Tamil, Telugu, English, etc.)
    - Multiple output formats (file path, base64 encoded audio)
    - Automatic language detection
    - Slow/normal speech speed
    
    Enhancement: Enables farmers to receive audio responses in their native language.
    """
    
    # Language code mapping for TTS
    # Maps our internal language codes to gTTS language codes
    LANGUAGE_CODE_MAP = {
        'en': 'en',      # English
        'hi': 'hi',      # Hindi
        'ta': 'ta',      # Tamil
        'te': 'te',      # Telugu
        'mr': 'mr',      # Marathi
        'bn': 'bn',      # Bengali
        'gu': 'gu',      # Gujarati
        'kn': 'kn',      # Kannada
        'ml': 'ml',      # Malayalam
        'pa': 'pa',      # Punjabi (Gurmukhi)
        'ur': 'ur',      # Urdu
    }
    
    # Default language
    DEFAULT_LANGUAGE = 'en'
    
    def __init__(self, enabled: bool = True, output_dir: Optional[str] = None):
        """
        Initialize text-to-speech converter.
        
        Args:
            enabled: Whether text-to-speech is enabled (default: True)
            output_dir: Directory to save audio files (default: temp directory)
        """
        self.enabled = enabled
        self.output_dir = output_dir or tempfile.gettempdir()
        
        # Create output directory if it doesn't exist
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        
        # Get available languages from gTTS
        try:
            self.available_languages = tts_langs()
            logger.info(f"TextToSpeech initialized with {len(self.available_languages)} languages")
        except Exception as e:
            logger.warning(f"Could not fetch available languages: {e}")
            self.available_languages = {}
        
        logger.info(f"TextToSpeech initialized (enabled: {enabled}, output_dir: {self.output_dir})")
    
    def _validate_language(self, language: str) -> str:
        """
        Validate and map language code.
        
        Args:
            language: Language code to validate
            
        Returns:
            Valid gTTS language code
            
        Raises:
            TextToSpeechError: If language is not supported
        """
        # Map to gTTS language code
        gtts_lang = self.LANGUAGE_CODE_MAP.get(language, language)
        
        # Check if language is available in gTTS
        if self.available_languages and gtts_lang not in self.available_languages:
            # Try to find a close match
            if language in self.available_languages:
                gtts_lang = language
            else:
                logger.warning(
                    f"Language '{language}' not supported by gTTS. "
                    f"Falling back to {self.DEFAULT_LANGUAGE}"
                )
                gtts_lang = self.DEFAULT_LANGUAGE
        
        return gtts_lang
    
    def generate_speech(
        self,
        text: str,
        language: str = 'en',
        slow: bool = False,
        output_format: Literal['file', 'base64'] = 'file'
    ) -> Dict[str, Any]:
        """
        Generate speech audio from text.
        
        Args:
            text: Text to convert to speech
            language: Language code (e.g., 'en', 'hi', 'ta')
            slow: Whether to use slow speech speed (default: False)
            output_format: Output format - 'file' returns file path, 'base64' returns encoded audio
            
        Returns:
            Dictionary with:
                - format: Output format ('file' or 'base64')
                - language: Language code used
                - file_path: Path to audio file (if format='file')
                - audio_base64: Base64 encoded audio (if format='base64')
                - duration_estimate: Estimated duration in seconds
                
        Raises:
            TextToSpeechError: If speech generation fails
        """
        if not self.enabled:
            raise TextToSpeechError("Text-to-speech is disabled")
        
        # Validate inputs
        if not text or not text.strip():
            raise TextToSpeechError("Text cannot be empty")
        
        # Validate and map language
        gtts_lang = self._validate_language(language)
        
        logger.info(
            f"Generating speech: language={gtts_lang}, "
            f"slow={slow}, format={output_format}, "
            f"text_length={len(text)}"
        )
        
        try:
            # Create gTTS object
            tts = gTTS(
                text=text,
                lang=gtts_lang,
                slow=slow
            )
            
            # Generate temporary file path
            temp_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix='.mp3',
                dir=self.output_dir
            )
            temp_path = temp_file.name
            temp_file.close()
            
            # Save audio to file
            tts.save(temp_path)
            
            logger.info(f"Speech generated successfully: {temp_path}")
            
            # Estimate duration (rough estimate: ~150 words per minute for normal speech)
            word_count = len(text.split())
            words_per_minute = 75 if slow else 150
            duration_estimate = (word_count / words_per_minute) * 60
            
            # Prepare result based on output format
            result = {
                'format': output_format,
                'language': language,
                'duration_estimate': round(duration_estimate, 2)
            }
            
            if output_format == 'file':
                result['file_path'] = temp_path
            elif output_format == 'base64':
                # Read file and encode as base64
                with open(temp_path, 'rb') as audio_file:
                    audio_data = audio_file.read()
                    audio_base64 = base64.b64encode(audio_data).decode('utf-8')
                    result['audio_base64'] = audio_base64
                
                # Clean up temporary file
                try:
                    os.unlink(temp_path)
                    logger.debug(f"Cleaned up temporary file: {temp_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file: {str(e)}")
            
            return result
            
        except Exception as e:
            error_msg = f"Failed to generate speech: {str(e)}"
            logger.error(error_msg)
            raise TextToSpeechError(error_msg) from e
    
    def generate_speech_file(
        self,
        text: str,
        output_path: str,
        language: str = 'en',
        slow: bool = False
    ) -> Dict[str, Any]:
        """
        Generate speech audio and save to specific file path.
        
        Args:
            text: Text to convert to speech
            output_path: Path where audio file should be saved
            language: Language code (e.g., 'en', 'hi', 'ta')
            slow: Whether to use slow speech speed (default: False)
            
        Returns:
            Dictionary with generation details
            
        Raises:
            TextToSpeechError: If speech generation fails
        """
        if not self.enabled:
            raise TextToSpeechError("Text-to-speech is disabled")
        
        # Validate inputs
        if not text or not text.strip():
            raise TextToSpeechError("Text cannot be empty")
        
        # Validate and map language
        gtts_lang = self._validate_language(language)
        
        logger.info(f"Generating speech to file: {output_path}")
        
        try:
            # Create gTTS object
            tts = gTTS(
                text=text,
                lang=gtts_lang,
                slow=slow
            )
            
            # Ensure output directory exists
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save audio to specified path
            tts.save(output_path)
            
            logger.info(f"Speech saved successfully: {output_path}")
            
            # Estimate duration
            word_count = len(text.split())
            words_per_minute = 75 if slow else 150
            duration_estimate = (word_count / words_per_minute) * 60
            
            return {
                'file_path': output_path,
                'language': language,
                'duration_estimate': round(duration_estimate, 2),
                'file_size': os.path.getsize(output_path)
            }
            
        except Exception as e:
            error_msg = f"Failed to generate speech file: {str(e)}"
            logger.error(error_msg)
            raise TextToSpeechError(error_msg) from e
    
    def generate_speech_base64(
        self,
        text: str,
        language: str = 'en',
        slow: bool = False
    ) -> str:
        """
        Generate speech audio and return as base64 encoded string.
        
        This is useful for embedding audio in JSON responses or web applications.
        
        Args:
            text: Text to convert to speech
            language: Language code (e.g., 'en', 'hi', 'ta')
            slow: Whether to use slow speech speed (default: False)
            
        Returns:
            Base64 encoded audio string
            
        Raises:
            TextToSpeechError: If speech generation fails
        """
        result = self.generate_speech(
            text=text,
            language=language,
            slow=slow,
            output_format='base64'
        )
        
        return result['audio_base64']
    
    def is_enabled(self) -> bool:
        """
        Check if text-to-speech is enabled.
        
        Returns:
            True if enabled, False otherwise
        """
        return self.enabled
    
    def get_supported_languages(self) -> Dict[str, str]:
        """
        Get dictionary of supported languages.
        
        Returns:
            Dictionary mapping language codes to language names
        """
        # Return our supported languages that are also available in gTTS
        supported = {}
        for code, gtts_code in self.LANGUAGE_CODE_MAP.items():
            if gtts_code in self.available_languages:
                supported[code] = self.available_languages[gtts_code]
        
        return supported
    
    def get_available_gtts_languages(self) -> Dict[str, str]:
        """
        Get all available gTTS languages.
        
        Returns:
            Dictionary mapping language codes to language names
        """
        return self.available_languages.copy()
    
    def cleanup_old_files(self, max_age_hours: int = 24):
        """
        Clean up old audio files from output directory.
        
        Args:
            max_age_hours: Maximum age of files to keep (default: 24 hours)
        """
        import time
        
        try:
            output_path = Path(self.output_dir)
            current_time = time.time()
            max_age_seconds = max_age_hours * 3600
            
            deleted_count = 0
            for file_path in output_path.glob('*.mp3'):
                file_age = current_time - file_path.stat().st_mtime
                if file_age > max_age_seconds:
                    try:
                        file_path.unlink()
                        deleted_count += 1
                    except Exception as e:
                        logger.warning(f"Failed to delete old file {file_path}: {e}")
            
            if deleted_count > 0:
                logger.info(f"Cleaned up {deleted_count} old audio files")
                
        except Exception as e:
            logger.warning(f"Failed to cleanup old files: {e}")


def create_text_to_speech(
    enabled: bool = True,
    output_dir: Optional[str] = None
) -> TextToSpeech:
    """
    Factory function to create a TextToSpeech instance.
    
    Args:
        enabled: Whether text-to-speech is enabled
        output_dir: Directory to save audio files
        
    Returns:
        TextToSpeech instance
    """
    return TextToSpeech(enabled=enabled, output_dir=output_dir)
