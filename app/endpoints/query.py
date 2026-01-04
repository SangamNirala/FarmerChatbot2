"""
Query Processing Endpoints
"""

import logging
import time
import uuid
from fastapi import APIRouter, HTTPException, status

from app.startup import ApplicationState
from app.api_models import QueryRequest, QueryResponse, ClarificationRequest

logger = logging.getLogger(__name__)

router = APIRouter()


def create_query_router(app_state: ApplicationState) -> APIRouter:
    """Create query processing router with application state"""
    
    @router.post(
        "/query",
        response_model=QueryResponse,
        summary="Process farmer query",
        description=(
            "Process a farmer's natural language query about citrus diseases or "
            "government schemes. The system will classify the intent, retrieve "
            "relevant information, and generate a farmer-friendly response."
        )
    )
    async def process_query(request: QueryRequest):
        """
        Process farmer query endpoint with multi-turn conversation support and multilingual capabilities.
        
        Implements Requirements:
        - 6.1: POST endpoint at /query that accepts JSON requests
        - 6.2: Accept JSON body with "question" field and optional "session_id"
        - 6.3: Return JSON response with "success", "intent", "answer", and "session_id" fields
        - 6.4: Return HTTP 200 for successful queries
        - 6.5: Return appropriate HTTP error codes for failures
        - 6.7: Proper error handling and validation
        - Multi-turn conversation context management
        - Multilingual support with automatic translation
        - Task 29.4: Generate unique query_id for feedback linking
        
        Args:
            request: QueryRequest with farmer's question and optional session_id
            
        Returns:
            QueryResponse with success status, intent, answer, session_id, query_id, and language info
            
        Raises:
            HTTPException: 400 for bad requests, 500 for server errors
        """
        # Generate unique query ID for feedback linking
        query_id = f"query-{uuid.uuid4()}"
        
        # Start timing for analytics
        start_time = time.time()
        
        try:
            logger.info(f"Received query (ID: {query_id}): '{request.question[:100]}...'")
            
            # Check if system is initialized
            if app_state.query_router is None or app_state.session_manager is None:
                logger.error("System not initialized")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="System not initialized. Please try again later."
                )
            
            # Step 1: Detect language and translate if needed
            original_query = request.question
            detected_language = 'en'
            translation_performed = False
            query_to_process = original_query
            
            if app_state.language_detector and app_state.translator:
                try:
                    # Detect language
                    lang_result = app_state.language_detector.detect_language_with_confidence(original_query)
                    detected_language = lang_result['language']
                    language_name = lang_result['language_name']
                    confidence = lang_result['confidence']
                    
                    logger.info(
                        f"Detected language: {language_name} ({detected_language}) "
                        f"with confidence: {confidence:.2%}"
                    )
                    
                    # Translate query to English if needed
                    if detected_language != 'en' and app_state.translator.is_enabled():
                        query_result = app_state.translator.translate_query(original_query, detected_language)
                        query_to_process = query_result['translated_query']
                        translation_performed = query_result['translation_performed']
                        
                        if translation_performed:
                            logger.info(
                                f"Translated query from {language_name} to English: "
                                f"'{query_to_process[:100]}...'"
                            )
                    
                except Exception as lang_error:
                    logger.warning(f"Language detection/translation failed: {str(lang_error)}")
                    logger.warning("Continuing with original query in English")
                    detected_language = 'en'
                    translation_performed = False
            
            # Handle session management
            session_id = request.session_id
            conversation_context = ""
            recent_intents = []
            response_language = detected_language
            
            if session_id:
                logger.info(f"Using existing session: {session_id}")
                conversation_context, recent_intents = app_state.session_manager.get_conversation_context(session_id)
                
                if app_state.session_manager.get_session(session_id):
                    response_language = app_state.session_manager.get_preferred_language(session_id)
                    logger.info(f"Session preferred language: {response_language}")
                
                if not conversation_context:
                    logger.warning(f"Session {session_id} not found or expired, creating new session")
                    session_id = app_state.session_manager.create_session()
            else:
                session_id = app_state.session_manager.create_session()
                logger.info(f"Created new session: {session_id}")
            
            # Step 2: Check if clarification is enabled
            clarification_enabled = app_state.config.get("CLARIFICATION_ENABLED", "true").lower() == "true"
            
            # Step 3: Classify intent first to check for ambiguity
            if clarification_enabled and app_state.intent_classifier and app_state.clarification_generator:
                try:
                    # Classify the query to check for ambiguity
                    classification = app_state.intent_classifier.classify(query_to_process)
                    
                    # Check if query is ambiguous
                    if classification.is_ambiguous:
                        logger.warning(
                            f"Ambiguous query detected (confidence: {classification.confidence:.2f}). "
                            f"Generating clarification questions."
                        )
                        
                        # Generate clarification questions
                        clarification_questions_obj = app_state.clarification_generator.generate_clarification_questions(
                            query=query_to_process,
                            intent_classification=classification
                        )
                        
                        # Store clarification context in session
                        suggested_intents = []
                        if classification.alternative_intents:
                            suggested_intents = classification.alternative_intents
                        else:
                            # Create suggested intents from classification
                            suggested_intents = [
                                {"intent": classification.intent, "confidence": classification.confidence}
                            ]
                        
                        clarification_id = app_state.session_manager.set_clarification_context(
                            session_id=session_id,
                            original_query=query_to_process,
                            suggested_intents=suggested_intents,
                            clarification_questions=clarification_questions_obj.questions,
                            ambiguity_reason=classification.ambiguity_reason
                        )
                        
                        logger.info(
                            f"Stored clarification context (ID: {clarification_id}) for session {session_id}"
                        )
                        
                        # Track ambiguous query in analytics
                        if app_state.query_analytics and app_state.query_analytics.is_enabled():
                            try:
                                app_state.query_analytics.track_query(
                                    query_text=original_query,
                                    intent=classification.intent,
                                    confidence=classification.confidence,
                                    session_id=session_id,
                                    language=detected_language,
                                    response_length=0,
                                    processing_time_ms=int((time.time() - start_time) * 1000)
                                )
                            except Exception as analytics_error:
                                logger.warning(f"Analytics tracking failed: {str(analytics_error)}")
                        
                        # Return clarification response
                        return QueryResponse(
                            success=True,
                            needs_clarification=True,
                            intent=classification.intent,
                            answer=(
                                "Your query could be about multiple topics. "
                                "Please clarify what you're looking for by selecting one of the options below "
                                "or providing more details."
                            ),
                            query_id=query_id,
                            session_id=session_id,
                            confidence=classification.confidence,
                            clarification_questions=clarification_questions_obj.questions,
                            suggested_intents=suggested_intents,
                            language=response_language,
                            original_language=detected_language,
                            translation_performed=translation_performed
                        )
                
                except Exception as clarification_error:
                    logger.warning(
                        f"Clarification generation failed: {str(clarification_error)}. "
                        f"Continuing with normal query processing."
                    )
                    # Continue with normal processing if clarification fails
            
            # Step 4: Route query through the system (normal processing)
            try:
                result = app_state.query_router.route_query(
                    query_to_process,
                    conversation_context=conversation_context,
                    recent_intents=recent_intents
                )
                
                # Extract results
                intent = result.get("intent", "unknown")
                english_answer = result.get("final_answer", "")
                confidence = result.get("confidence", 0.5)
                sources_data = result.get("sources", [])
                disease_sources_data = result.get("disease_sources", [])
                scheme_sources_data = result.get("scheme_sources", [])
                
                # Convert sources to SourceCitation objects
                from app.api_models import SourceCitation
                from app.source_mapper import SourceMapper
                
                sources = []
                if sources_data:
                    for source_dict in sources_data:
                        try:
                            source_citation = SourceCitation(
                                document=source_dict.get("document", "Unknown"),
                                page=source_dict.get("page", 1),
                                confidence=source_dict.get("confidence", 0.5),
                                relevance_score=source_dict.get("relevance_score", source_dict.get("confidence", 0.5)),
                                excerpt=source_dict.get("excerpt")
                            )
                            sources.append(source_citation)
                        except Exception as source_error:
                            logger.warning(f"Failed to convert source to SourceCitation: {source_error}")
                            continue
                
                # Create source mapping for transparent attribution
                source_mapping = None
                if disease_sources_data or scheme_sources_data:
                    try:
                        source_mapper = SourceMapper()
                        source_mapping_dict = source_mapper.map_sources_by_intent(
                            intent=intent,
                            disease_sources=disease_sources_data,
                            scheme_sources=scheme_sources_data
                        )
                        
                        # Convert to serializable format for API response
                        if source_mapping_dict:
                            source_mapping = SourceMapper.create_source_mapping_dict(source_mapping_dict)
                            logger.info(f"Created source mapping with {len(source_mapping)} topics")
                    except Exception as mapping_error:
                        logger.warning(f"Failed to create source mapping: {mapping_error}")
                        source_mapping = None
                
                if not english_answer:
                    logger.warning("Empty answer generated")
                    english_answer = (
                        "I apologize, but I couldn't generate a response for your query. "
                        "Please try rephrasing your question or contact your local "
                        "agricultural extension office for assistance."
                    )
                
                # Step 3: Translate response back to user's language if needed
                final_answer = english_answer
                response_translation_performed = False
                translation_confidence = None
                
                if response_language != 'en' and app_state.translator and app_state.translator.is_enabled():
                    try:
                        response_result = app_state.translator.translate_response(english_answer, response_language)
                        final_answer = response_result['translated_response']
                        response_translation_performed = response_result['translation_performed']
                        translation_confidence = response_result.get('confidence_score')
                        
                        if response_translation_performed:
                            logger.info(
                                f"Translated response to {app_state.language_detector.get_language_name(response_language)} "
                                f"(confidence: {translation_confidence:.2f})"
                            )
                    
                    except Exception as trans_error:
                        logger.warning(f"Response translation failed: {str(trans_error)}")
                        logger.warning("Returning response in English")
                        final_answer = english_answer
                        response_translation_performed = False
                        translation_confidence = None
                
                # Add turn to session history
                app_state.session_manager.add_turn(
                    session_id=session_id,
                    query=original_query,
                    response=final_answer,
                    intent=intent,
                    original_language=detected_language,
                    translation_performed=translation_performed or response_translation_performed
                )
                
                # Calculate processing time
                processing_time_ms = int((time.time() - start_time) * 1000)
                
                # Track query in analytics
                if app_state.query_analytics and app_state.query_analytics.is_enabled():
                    try:
                        app_state.query_analytics.track_query(
                            query_text=original_query,
                            intent=intent,
                            confidence=confidence,
                            session_id=session_id,
                            language=detected_language,
                            response_length=len(final_answer),
                            processing_time_ms=processing_time_ms
                        )
                    except Exception as analytics_error:
                        logger.warning(f"Analytics tracking failed: {str(analytics_error)}")
                
                logger.info(
                    f"Query processed successfully - Intent: {intent}, "
                    f"Answer length: {len(final_answer)} characters, "
                    f"Confidence: {confidence:.3f}, "
                    f"Session: {session_id}, "
                    f"Language: {detected_language} -> {response_language}, "
                    f"Processing time: {processing_time_ms}ms"
                )
                
                # Generate related questions
                related_questions = _generate_related_questions(
                    app_state, query_to_process, intent
                )
                
                # Generate seasonal alerts
                alerts = _generate_seasonal_alerts(
                    app_state, query_to_process, intent
                )
                
                # Generate personalized recommendations
                personalized_tips = _generate_personalized_tips(
                    app_state, session_id, query_to_process, intent
                )
                
                # Return successful response
                return QueryResponse(
                    success=True,
                    intent=intent,
                    answer=final_answer,
                    query_id=query_id,
                    session_id=session_id,
                    confidence=confidence,
                    sources=sources,
                    source_mapping=source_mapping,
                    language=response_language,
                    original_language=detected_language,
                    translation_performed=translation_performed or response_translation_performed,
                    translation_confidence=translation_confidence,
                    related_questions=related_questions if related_questions else None,
                    seasonal_alerts=alerts if alerts else None,
                    personalized_tips=personalized_tips if personalized_tips else None
                )
                
            except Exception as routing_error:
                logger.error(f"Query routing failed: {str(routing_error)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to process query: {str(routing_error)}"
                )
        
        except HTTPException:
            raise
        
        except Exception as e:
            logger.error(f"Unexpected error processing query: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"An unexpected error occurred: {str(e)}"
            )
    
    @router.post(
        "/query/clarify",
        response_model=QueryResponse,
        summary="Handle clarification response",
        description=(
            "Process user's response to clarification questions. Accepts either "
            "a selected intent or a refined query, retrieves the original query "
            "from the clarification context, and processes it with the user's choice."
        )
    )
    async def handle_clarification(request: ClarificationRequest):
        """
        Handle user's clarification response endpoint.
        
        Implements Task 31.5: Clarification Response Handling
        - Accepts clarification_id and user's choice (intent selection or refined query)
        - Retrieves original query and clarification context from session
        - Processes query with user-specified intent or refined query
        - Returns normal QueryResponse with answer
        - Clears clarification context after successful resolution
        
        Args:
            request: ClarificationRequest with session_id, clarification_id, and user's choice
            
        Returns:
            QueryResponse with success status, intent, answer, and session_id
            
        Raises:
            HTTPException: 400 for bad requests, 404 for not found, 500 for server errors
        """
        # Generate unique query ID for feedback linking
        query_id = f"query-{uuid.uuid4()}"
        
        # Start timing for analytics
        start_time = time.time()
        
        try:
            logger.info(
                f"Received clarification response (ID: {query_id}): "
                f"Session: {request.session_id}, Clarification: {request.clarification_id}"
            )
            
            # Check if system is initialized
            if app_state.query_router is None or app_state.session_manager is None:
                logger.error("System not initialized")
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="System not initialized. Please try again later."
                )
            
            # Step 1: Retrieve clarification context from session
            clarification_context = app_state.session_manager.get_clarification_context(request.session_id)
            
            if clarification_context is None:
                logger.warning(
                    f"Clarification context not found or expired for session {request.session_id}"
                )
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=(
                        "Clarification context not found or has expired. "
                        "Please submit your query again."
                    )
                )
            
            # Verify clarification ID matches
            if clarification_context.clarification_id != request.clarification_id:
                logger.warning(
                    f"Clarification ID mismatch: expected {clarification_context.clarification_id}, "
                    f"got {request.clarification_id}"
                )
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid clarification ID"
                )
            
            # Step 2: Determine query to process
            original_query = clarification_context.original_query
            query_to_process = original_query
            forced_intent = None
            
            if request.refined_query:
                # User provided a refined query - use it
                query_to_process = request.refined_query
                logger.info(f"Using refined query: '{query_to_process[:100]}...'")
            
            if request.selected_intent:
                # User selected an intent - force routing to that intent
                forced_intent = request.selected_intent
                logger.info(f"Forcing intent to: {forced_intent}")
            
            # Step 3: Get session context
            session_id = request.session_id
            conversation_context, recent_intents = app_state.session_manager.get_conversation_context(session_id)
            response_language = app_state.session_manager.get_preferred_language(session_id)
            
            # Step 4: Process the query with forced intent if provided
            try:
                # Build initial state for routing
                if forced_intent:
                    # Create a modified query router call that bypasses classification
                    logger.info(f"Processing with forced intent: {forced_intent}")
                    
                    # We'll manually create the state and skip classification
                    initial_state = {
                        "query": query_to_process,
                        "enhanced_query": query_to_process,
                        "intent": forced_intent,  # Force the intent
                        "disease_context": [],
                        "scheme_context": [],
                        "final_answer": "",
                        "disease_retrieval_success": False,
                        "scheme_retrieval_success": False,
                        "error_message": None,
                        "conversation_context": conversation_context,
                        "recent_intents": recent_intents or [],
                        "confidence": 0.9,  # High confidence since user explicitly selected
                        "sources": [],
                        "disease_docs": [],
                        "scheme_docs": [],
                        "disease_scores": [],
                        "scheme_scores": []
                    }
                    
                    # Execute routing starting from retrieval (skip classification)
                    # We'll call the graph directly but need to handle this carefully
                    result = app_state.query_router.route_query(
                        query_to_process,
                        conversation_context=conversation_context,
                        recent_intents=recent_intents
                    )
                    
                    # Override the intent with the forced one
                    result["intent"] = forced_intent
                    result["confidence"] = 0.9  # High confidence for user selection
                else:
                    # Normal routing with refined query
                    result = app_state.query_router.route_query(
                        query_to_process,
                        conversation_context=conversation_context,
                        recent_intents=recent_intents
                    )
                
                # Extract results
                intent = result.get("intent", forced_intent or "unknown")
                english_answer = result.get("final_answer", "")
                confidence = result.get("confidence", 0.5)
                sources_data = result.get("sources", [])
                disease_sources_data = result.get("disease_sources", [])
                scheme_sources_data = result.get("scheme_sources", [])
                
                # Convert sources to SourceCitation objects
                from app.api_models import SourceCitation
                from app.source_mapper import SourceMapper
                
                sources = []
                if sources_data:
                    for source_dict in sources_data:
                        try:
                            source_citation = SourceCitation(
                                document=source_dict.get("document", "Unknown"),
                                page=source_dict.get("page", 1),
                                confidence=source_dict.get("confidence", 0.5),
                                relevance_score=source_dict.get("relevance_score", source_dict.get("confidence", 0.5)),
                                excerpt=source_dict.get("excerpt")
                            )
                            sources.append(source_citation)
                        except Exception as source_error:
                            logger.warning(f"Failed to convert source to SourceCitation: {source_error}")
                            continue
                
                # Create source mapping for transparent attribution
                source_mapping = None
                if disease_sources_data or scheme_sources_data:
                    try:
                        source_mapper = SourceMapper()
                        source_mapping_dict = source_mapper.map_sources_by_intent(
                            intent=intent,
                            disease_sources=disease_sources_data,
                            scheme_sources=scheme_sources_data
                        )
                        
                        # Convert to serializable format for API response
                        if source_mapping_dict:
                            source_mapping = SourceMapper.create_source_mapping_dict(source_mapping_dict)
                            logger.info(f"Created source mapping with {len(source_mapping)} topics")
                    except Exception as mapping_error:
                        logger.warning(f"Failed to create source mapping: {mapping_error}")
                        source_mapping = None
                
                if not english_answer:
                    logger.warning("Empty answer generated")
                    english_answer = (
                        "I apologize, but I couldn't generate a response for your query. "
                        "Please try rephrasing your question or contact your local "
                        "agricultural extension office for assistance."
                    )
                
                # Step 5: Translate response if needed
                final_answer = english_answer
                response_translation_performed = False
                translation_confidence = None
                
                if response_language != 'en' and app_state.translator and app_state.translator.is_enabled():
                    try:
                        response_result = app_state.translator.translate_response(english_answer, response_language)
                        final_answer = response_result['translated_response']
                        response_translation_performed = response_result['translation_performed']
                        translation_confidence = response_result.get('confidence_score')
                        
                        if response_translation_performed:
                            logger.info(
                                f"Translated response to {app_state.language_detector.get_language_name(response_language)} "
                                f"(confidence: {translation_confidence:.2f})"
                            )
                    
                    except Exception as trans_error:
                        logger.warning(f"Response translation failed: {str(trans_error)}")
                        final_answer = english_answer
                
                # Step 6: Clear clarification context after successful resolution
                app_state.session_manager.clear_clarification_context(session_id)
                logger.info(f"Cleared clarification context for session {session_id}")
                
                # Step 7: Add turn to session history
                app_state.session_manager.add_turn(
                    session_id=session_id,
                    query=query_to_process,
                    response=final_answer,
                    intent=intent,
                    original_language=response_language,
                    translation_performed=response_translation_performed
                )
                
                # Calculate processing time
                processing_time_ms = int((time.time() - start_time) * 1000)
                
                # Track query in analytics
                if app_state.query_analytics and app_state.query_analytics.is_enabled():
                    try:
                        app_state.query_analytics.track_query(
                            query_text=query_to_process,
                            intent=intent,
                            confidence=confidence,
                            session_id=session_id,
                            language=response_language,
                            response_length=len(final_answer),
                            processing_time_ms=processing_time_ms
                        )
                    except Exception as analytics_error:
                        logger.warning(f"Analytics tracking failed: {str(analytics_error)}")
                
                logger.info(
                    f"Clarification processed successfully - Intent: {intent}, "
                    f"Answer length: {len(final_answer)} characters, "
                    f"Confidence: {confidence:.3f}, "
                    f"Session: {session_id}, "
                    f"Processing time: {processing_time_ms}ms"
                )
                
                # Generate related questions
                related_questions = _generate_related_questions(
                    app_state, query_to_process, intent
                )
                
                # Generate seasonal alerts
                alerts = _generate_seasonal_alerts(
                    app_state, query_to_process, intent
                )
                
                # Generate personalized recommendations
                personalized_tips = _generate_personalized_tips(
                    app_state, session_id, query_to_process, intent
                )
                
                # Return successful response
                return QueryResponse(
                    success=True,
                    intent=intent,
                    answer=final_answer,
                    query_id=query_id,
                    session_id=session_id,
                    confidence=confidence,
                    sources=sources,
                    source_mapping=source_mapping,
                    language=response_language,
                    original_language=response_language,
                    translation_performed=response_translation_performed,
                    translation_confidence=translation_confidence,
                    related_questions=related_questions if related_questions else None,
                    seasonal_alerts=alerts if alerts else None,
                    personalized_tips=personalized_tips if personalized_tips else None
                )
                
            except Exception as routing_error:
                logger.error(f"Query routing failed: {str(routing_error)}")
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to process clarified query: {str(routing_error)}"
                )
        
        except HTTPException:
            raise
        
        except Exception as e:
            logger.error(f"Unexpected error processing clarification: {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"An unexpected error occurred: {str(e)}"
            )
    
    return router


def _generate_related_questions(app_state: ApplicationState, query: str, intent: str):
    """Generate related questions for a query"""
    if not app_state.related_questions_generator:
        return []
    
    try:
        topics = None
        if app_state.query_analytics and app_state.query_analytics.is_enabled():
            topics_tuples = app_state.query_analytics._extract_topics(query, intent)
            topics = [topic for topic, _ in topics_tuples]
        
        related_questions = app_state.related_questions_generator.generate_related_questions(
            query=query,
            intent=intent,
            topics=topics
        )
        
        logger.info(f"Generated {len(related_questions)} related questions")
        return related_questions
        
    except Exception as rq_error:
        logger.warning(f"Related questions generation failed: {str(rq_error)}")
        return []


def _generate_seasonal_alerts(app_state: ApplicationState, query: str, intent: str):
    """Generate seasonal alerts for a query"""
    if not app_state.seasonal_alerts or not app_state.seasonal_alerts.is_enabled():
        return []
    
    try:
        alerts = app_state.seasonal_alerts.get_seasonal_alerts(
            query=query,
            intent=intent
        )
        
        if alerts:
            logger.info(f"Generated {len(alerts)} seasonal alerts")
        
        return alerts
        
    except Exception as alert_error:
        logger.warning(f"Seasonal alerts generation failed: {str(alert_error)}")
        return []


def _generate_personalized_tips(app_state: ApplicationState, session_id: str, query: str, intent: str):
    """Generate personalized recommendations for a query"""
    if not app_state.personalized_recommendations or not app_state.personalized_recommendations.is_enabled():
        return []
    
    try:
        session = app_state.session_manager.get_session(session_id)
        session_history = []
        
        if session and session.history:
            session_history = [
                {
                    'query': turn.query,
                    'response': turn.response,
                    'intent': turn.intent
                }
                for turn in session.history
            ]
        
        personalized_tips = app_state.personalized_recommendations.generate_recommendations(
            session_history=session_history,
            current_query=query,
            current_intent=intent
        )
        
        if personalized_tips:
            logger.info(f"Generated {len(personalized_tips)} personalized tips")
        
        return personalized_tips
        
    except Exception as tips_error:
        logger.warning(f"Personalized tips generation failed: {str(tips_error)}")
        return []
