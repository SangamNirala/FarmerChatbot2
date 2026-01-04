"""
Speech-to-Text Module
Converts audio files to text for voice query support.
Enhancement: Accept voice queries from farmers.
"""

import logging
import os
import tempfile
from typing import Optional, Dict, Any
from pathlib import Path
import speech_recognition as sr
from pydub import AudioSegment

logger = logging.getLogger(__name__)


class SpeechToTextError(Exception):
    """Raised when speech-to-text conversion fails."""
    pass


class SpeechToText:
    """
    Converts audio files to text using Google Speech Recognition.
    
    Supports:
    - Multiple audio formats (WAV, MP3, OGG, FLAC, M4A)
    - Multiple languages (Hindi, Tamil, Telugu, English, etc.)
    - Automatic audio format conversion
    
    Enhancement: Enables farmers to submit voice queries in their native language.
    """
    
    # Supported audio formats
    SUPPORTED_FORMATS = ['wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm']
    
    # Language code mapping for speech recognition
    LANGUAGE_CODE_MAP = {
        'en': 'en-IN',  # English (India)
        'hi': 'hi-IN',  # Hindi
        'ta': 'ta-IN',  # Tamil
        'te': 'te-IN',  # Telugu
        'mr': 'mr-IN',  # Marathi
        'bn': 'bn-IN',  # Bengali
        'gu': 'gu-IN',  # Gujarati
        'kn': 'kn-IN',  # Kannada
        'ml': 'ml-IN',  # Malayalam
        'pa': 'pa-IN',  # Punjabi
        'ur': 'ur-IN',  # Urdu
    }
    
    def __init__(self, enabled: bool = True):
        """
        Initialize speech-to-text converter.
        
        Args:
            enabled: Whether speech-to-text is enabled (default: True)
        """
        self.enabled = enabled
        self.recognizer = sr.Recognizer()
        
        # Configure recognizer for better accuracy
        self.recognizer.energy_threshold = 300  # Minimum audio energy to consider for recording
        self.recognizer.dynamic_energy_threshold = True  # Automatically adjust energy threshold
        self.recognizer.pause_threshold = 0.8  # Seconds of silence to consider end of phrase
        
        logger.info(f"SpeechToText initialized (enabled: {enabled})")
    
    def convert_audio_format(self, audio_path: str, target_format: str = 'wav') -> str:
        """
        Convert audio file to target format.
        
        Args:
            audio_path: Path to input audio file
            target_format: Target format (default: 'wav')
            
        Returns:
            Path to converted audio file
            
        Raises:
            SpeechToTextError: If conversion fails
        """
        try:
            # Get file extension
            file_ext = Path(audio_path).suffix.lower().lstrip('.')
            
            # If already in target format, return as is
            if file_ext == target_format:
                return audio_path
            
            logger.info(f"Converting audio from {file_ext} to {target_format}")
            
            # Load audio file
            audio = AudioSegment.from_file(audio_path, format=file_ext)
            
            # Create temporary file for converted audio
            temp_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix=f'.{target_format}'
            )
            temp_path = temp_file.name
            temp_file.close()
            
            # Export to target format
            audio.export(temp_path, format=target_format)
            
            logger.info(f"Audio converted successfully: {temp_path}")
            return temp_path
            
        except Exception as e:
            error_msg = f"Failed to convert audio format: {str(e)}"
            logger.error(error_msg)
            raise SpeechToTextError(error_msg) from e
    
    def transcribe_audio(
        self,
        audio_path: str,
        language: str = 'en',
        show_all: bool = False
    ) -> Dict[str, Any]:
        """
        Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file
            language: Language code (e.g., 'en', 'hi', 'ta')
            show_all: Return all possible transcriptions with confidence scores
            
        Returns:
            Dictionary with:
                - text: Transcribed text
                - language: Language code used
                - confidence: Confidence score (if available)
                - alternatives: Alternative transcriptions (if show_all=True)
                
        Raises:
            SpeechToTextError: If transcription fails
        """
        if not self.enabled:
            raise SpeechToTextError("Speech-to-text is disabled")
        
        # Validate audio file exists
        if not os.path.exists(audio_path):
            raise SpeechToTextError(f"Audio file not found: {audio_path}")
        
        # Validate file format
        file_ext = Path(audio_path).suffix.lower().lstrip('.')
        if file_ext not in self.SUPPORTED_FORMATS:
            raise SpeechToTextError(
                f"Unsupported audio format: {file_ext}. "
                f"Supported formats: {', '.join(self.SUPPORTED_FORMATS)}"
            )
        
        # Convert to WAV if needed
        wav_path = audio_path
        temp_file_created = False
        
        try:
            if file_ext != 'wav':
                wav_path = self.convert_audio_format(audio_path, 'wav')
                temp_file_created = True
            
            # Map language code to speech recognition format
            speech_language = self.LANGUAGE_CODE_MAP.get(language, 'en-IN')
            
            logger.info(f"Transcribing audio: {audio_path} (language: {speech_language})")
            
            # Load audio file
            with sr.AudioFile(wav_path) as source:
                # Adjust for ambient noise
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                
                # Record audio data
                audio_data = self.recognizer.record(source)
            
            # Perform speech recognition
            try:
                if show_all:
                    # Get all possible transcriptions with confidence scores
                    result = self.recognizer.recognize_google(
                        audio_data,
                        language=speech_language,
                        show_all=True
                    )
                    
                    if not result or 'alternative' not in result:
                        raise SpeechToTextError("No speech detected in audio")
                    
                    alternatives = result['alternative']
                    best_result = alternatives[0]
                    
                    return {
                        'text': best_result.get('transcript', ''),
                        'language': language,
                        'confidence': best_result.get('confidence', 0.0),
                        'alternatives': [
                            {
                                'text': alt.get('transcript', ''),
                                'confidence': alt.get('confidence', 0.0)
                            }
                            for alt in alternatives
                        ]
                    }
                else:
                    # Get best transcription
                    text = self.recognizer.recognize_google(
                        audio_data,
                        language=speech_language
                    )
                    
                    logger.info(f"Transcription successful: '{text[:50]}...'")
                    
                    return {
                        'text': text,
                        'language': language,
                        'confidence': 1.0,  # Google doesn't provide confidence without show_all
                        'alternatives': []
                    }
                    
            except sr.UnknownValueError:
                error_msg = "Could not understand audio - speech not clear or no speech detected"
                logger.warning(error_msg)
                raise SpeechToTextError(error_msg)
            
            except sr.RequestError as e:
                error_msg = f"Speech recognition service error: {str(e)}"
                logger.error(error_msg)
                raise SpeechToTextError(error_msg) from e
        
        finally:
            # Clean up temporary file if created
            if temp_file_created and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                    logger.debug(f"Cleaned up temporary file: {wav_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file: {str(e)}")
    
    def transcribe_audio_file(
        self,
        audio_file_content: bytes,
        filename: str,
        language: str = 'en'
    ) -> Dict[str, Any]:
        """
        Transcribe audio from file content (bytes).
        
        This is useful for handling uploaded files in web applications.
        
        Args:
            audio_file_content: Audio file content as bytes
            filename: Original filename (used to determine format)
            language: Language code (e.g., 'en', 'hi', 'ta')
            
        Returns:
            Dictionary with transcription results
            
        Raises:
            SpeechToTextError: If transcription fails
        """
        # Create temporary file
        file_ext = Path(filename).suffix.lower()
        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=file_ext
        )
        
        try:
            # Write audio content to temporary file
            temp_file.write(audio_file_content)
            temp_file.close()
            
            # Transcribe the temporary file
            result = self.transcribe_audio(
                audio_path=temp_file.name,
                language=language
            )
            
            return result
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file.name):
                try:
                    os.unlink(temp_file.name)
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file: {str(e)}")
    
    def is_enabled(self) -> bool:
        """
        Check if speech-to-text is enabled.
        
        Returns:
            True if enabled, False otherwise
        """
        return self.enabled
    
    def get_supported_formats(self) -> list:
        """
        Get list of supported audio formats.
        
        Returns:
            List of supported format extensions
        """
        return self.SUPPORTED_FORMATS.copy()
    
    def get_supported_languages(self) -> list:
        """
        Get list of supported language codes.
        
        Returns:
            List of supported language codes
        """
        return list(self.LANGUAGE_CODE_MAP.keys())


def create_speech_to_text(enabled: bool = True) -> SpeechToText:
    """
    Factory function to create a SpeechToText instance.
    
    Args:
        enabled: Whether speech-to-text is enabled
        
    Returns:
        SpeechToText instance
    """
    return SpeechToText(enabled=enabled)
