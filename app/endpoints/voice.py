"""
Voice Interface Endpoints
"""

import logging
import os
import base64
from typing import Optional, Literal
from fastapi import APIRouter, HTTPException, status, UploadFile, File
from fastapi.responses import FileResponse

from app.startup import ApplicationState
from app.api_models import QueryRequest, QueryResponse
from app.speech_to_text import SpeechToTextError
from app.text_to_speech import TextToSpeechError

logger = logging.getLogger(__name__)

router = APIRouter()


def create_voice_router(app_state: ApplicationState) -> APIRouter:
    """Create voice interface router with application state"""
    
    # Import the query processing logic
    from app.endpoints.query import create_query_router
    
    # Create a temporary query router to get access to process_query
    temp_query_router = create_query_router(app_state)
    
    # Extract the process_query function from the router
    # We'll need to call it directly
    async def process_query_internal(request):
        """Internal query processing for voice queries"""
        from app.api_models import QueryRequest, QueryResponse
        import uuid
        import time
        from fastapi import HTTPException, status
        
        # This is a simplified version - in production, you'd want to reuse the logic
        # For now, we'll import and call the query processing directly
        query_id = f"query-{uuid.uuid4()}"
        start_time = time.time()
        
        try:
            logger.info(f"Received query (ID: {query_id}): '{request.question[:100]}...'")
            
            if app_state.query_router is None or app_state.session_manager is None:
                logger.error("System not initialized")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="System not initialized. Please try again later."
                )
            
            # Process query (simplified - full logic is in query endpoint)
            original_query = request.question
            detected_language = 'en'
            translation_performed = False
            query_to_process = original_query
            
            # Handle session
            session_id = request.session_id
            if not session_id:
                session_id = app_state.session_manager.create_session()
            
            conversation_context, recent_intents = app_state.session_manager.get_conversation_context(session_id)
            
            # Route query
            result = app_state.query_router.route_query(
                query_to_process,
                conversation_context=conversation_context,
                recent_intents=recent_intents
            )
            
            intent = result.get("intent", "unknown")
            answer = result.get("final_answer", "")
            confidence = result.get("confidence", 0.5)
            sources = result.get("sources", [])
            
            # Add to session
            app_state.session_manager.add_turn(
                session_id=session_id,
                query=original_query,
                response=answer,
                intent=intent
            )
            
            return QueryResponse(
                success=True,
                intent=intent,
                answer=answer,
                query_id=query_id,
                session_id=session_id,
                confidence=confidence,
                sources=sources,
                language=detected_language,
                original_language=detected_language,
                translation_performed=translation_performed
            )
            
        except Exception as e:
            logger.error(f"Query processing failed: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process query: {str(e)}"
            )
    
    @router.post(
        "/query/voice",
        response_model=QueryResponse,
        summary="Submit voice query",
        description="Submit an audio file containing a voice query in any supported language"
    )
    async def voice_query_endpoint(
        audio_file: UploadFile = File(..., description="Audio file (WAV, MP3, OGG, FLAC, M4A)"),
        session_id: Optional[str] = None,
        language: Optional[str] = None
    ):
        """
        Process a voice query from an audio file.
        
        Args:
            audio_file: Audio file containing the voice query
            session_id: Optional session ID for multi-turn conversations
            language: Optional language code (auto-detected if not provided)
            
        Returns:
            QueryResponse with transcribed query and answer
        """
        if app_state.speech_to_text is None or not app_state.speech_to_text.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Speech-to-text service is not available"
            )
        
        try:
            # Validate file format
            filename = audio_file.filename
            file_ext = filename.split('.')[-1].lower() if '.' in filename else ''
            
            if file_ext not in app_state.speech_to_text.get_supported_formats():
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported audio format: {file_ext}. "
                           f"Supported formats: {', '.join(app_state.speech_to_text.get_supported_formats())}"
                )
            
            # Read audio file content
            audio_content = await audio_file.read()
            
            if not audio_content:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Audio file is empty"
                )
            
            logger.info(f"Received voice query: {filename} ({len(audio_content)} bytes)")
            
            # Transcribe audio to text
            try:
                transcription_language = language if language else 'en'
                
                transcription_result = app_state.speech_to_text.transcribe_audio_file(
                    audio_file_content=audio_content,
                    filename=filename,
                    language=transcription_language
                )
                
                transcribed_text = transcription_result['text']
                transcription_confidence = transcription_result.get('confidence', 1.0)
                
                logger.info(
                    f"Audio transcribed successfully: '{transcribed_text[:50]}...' "
                    f"(confidence: {transcription_confidence:.2f})"
                )
                
            except SpeechToTextError as e:
                logger.error(f"Speech-to-text failed: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Failed to transcribe audio: {str(e)}"
                )
            
            # Process the transcribed text as a normal query
            query_request = QueryRequest(
                question=transcribed_text,
                session_id=session_id
            )
            
            # Call the query processing function
            response = await process_query_internal(query_request)
            
            # Add transcription info to response
            response_dict = response.dict()
            response_dict['audio_transcription'] = transcribed_text
            response_dict['transcription_confidence'] = transcription_confidence
            
            return QueryResponse(**response_dict)
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Voice query processing failed: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process voice query: {str(e)}"
            )

    @router.get(
        "/query/voice/response/{query_id}",
        summary="Get voice response for a query",
        description="Generate and return an audio file for a text response"
    )
    async def get_voice_response(
        query_id: str,
        language: Optional[str] = None,
        output_format: Literal['file', 'base64', 'both'] = 'both',
        slow: bool = False
    ):
        """
        Generate and return an audio response for a previous query.
        
        Args:
            query_id: Session ID from a previous query
            language: Language code for TTS (defaults to session language)
            output_format: Output format - 'file', 'base64', or 'both'
            slow: Whether to use slow speech speed (default: False)
            
        Returns:
            JSON with audio file information
        """
        if app_state.text_to_speech is None or not app_state.text_to_speech.is_enabled():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Text-to-speech service is not available"
            )
        
        if app_state.session_manager is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Session manager not initialized"
            )
        
        try:
            session = app_state.session_manager.get_session(query_id)
            
            if session is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Query/session {query_id} not found or expired"
                )
            
            if not session.history:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"No responses found for session {query_id}"
                )
            
            last_turn = session.history[-1]
            response_text = last_turn.get('response', '')
            
            if not response_text:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="No response text found for this query"
                )
            
            # Determine language for TTS
            if language is None:
                language = app_state.session_manager.get_preferred_language(query_id)
                if language is None:
                    language = 'en'
            
            logger.info(
                f"Generating voice response for query {query_id}: "
                f"language={language}, format={output_format}, slow={slow}"
            )
            
            # Check cache first
            cache_key = f"{query_id}_{language}_{slow}"
            cached_audio = app_state.audio_cache.get(cache_key)
            
            if cached_audio:
                logger.info(f"Using cached audio for {cache_key}")
                
                result = {
                    'success': True,
                    'query_id': query_id,
                    'language': language,
                    'duration_estimate': cached_audio['duration_estimate'],
                    'cached': True
                }
                
                if output_format in ['file', 'both']:
                    result['audio_url'] = f"/audio/{cache_key}.mp3"
                    result['file_path'] = cached_audio['file_path']
                
                if output_format in ['base64', 'both']:
                    try:
                        with open(cached_audio['file_path'], 'rb') as audio_file:
                            audio_data = audio_file.read()
                            audio_base64 = base64.b64encode(audio_data).decode('utf-8')
                            result['audio_base64'] = audio_base64
                    except Exception as e:
                        logger.warning(f"Failed to read cached audio file: {str(e)}")
                        del app_state.audio_cache[cache_key]
                        cached_audio = None
                
                if cached_audio:
                    return result
            
            # Generate new audio
            try:
                tts_result = app_state.text_to_speech.generate_speech(
                    text=response_text,
                    language=language,
                    slow=slow,
                    output_format='file'
                )
                
                file_path = tts_result['file_path']
                duration_estimate = tts_result['duration_estimate']
                
                # Cache the result
                app_state.audio_cache[cache_key] = {
                    'file_path': file_path,
                    'duration_estimate': duration_estimate,
                    'language': language
                }
                
                logger.info(f"Generated and cached audio: {cache_key}")
                
                result = {
                    'success': True,
                    'query_id': query_id,
                    'language': language,
                    'duration_estimate': duration_estimate,
                    'cached': False
                }
                
                if output_format in ['file', 'both']:
                    result['audio_url'] = f"/audio/{cache_key}.mp3"
                    result['file_path'] = file_path
                
                if output_format in ['base64', 'both']:
                    with open(file_path, 'rb') as audio_file:
                        audio_data = audio_file.read()
                        audio_base64 = base64.b64encode(audio_data).decode('utf-8')
                        result['audio_base64'] = audio_base64
                
                return result
                
            except TextToSpeechError as e:
                logger.error(f"Text-to-speech generation failed: {str(e)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to generate audio: {str(e)}"
                )
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Voice response generation failed: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to generate voice response: {str(e)}"
            )

    @router.get(
        "/audio/{filename}",
        summary="Serve audio file",
        description="Serve a cached audio file"
    )
    async def serve_audio_file(filename: str):
        """
        Serve a cached audio file.
        
        Args:
            filename: Name of the audio file (e.g., "query_id_en.mp3")
            
        Returns:
            Audio file
        """
        cache_key = filename.replace('.mp3', '')
        
        cached_audio = app_state.audio_cache.get(cache_key)
        
        if cached_audio is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Audio file not found: {filename}"
            )
        
        file_path = cached_audio['file_path']
        
        if not os.path.exists(file_path):
            del app_state.audio_cache[cache_key]
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Audio file not found on disk: {filename}"
            )
        
        return FileResponse(
            path=file_path,
            media_type="audio/mpeg",
            filename=filename
        )
    
    return router
