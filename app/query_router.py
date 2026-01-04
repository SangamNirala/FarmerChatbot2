"""
Query Routing System with LangGraph
Orchestrates workflow and routes queries to appropriate retrievers based on intent.
Enhanced with error handling and graceful degradation.
"""

import logging
from typing import TypedDict, Literal, Optional
from langgraph.graph import StateGraph, END
from app.intent_classifier import IntentClassifier
from app.error_handling import (
    retry_with_exponential_backoff,
    handle_llm_error,
    handle_vector_store_error,
    graceful_degradation_message,
    ErrorContext,
    LLMAPIError,
    VectorStoreError
)

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """
    State definition for the LangGraph workflow.
    
    Attributes:
        query: The original farmer query
        enhanced_query: Query after enhancement (spell correction + synonym expansion)
        intent: Classified intent (disease, scheme, or hybrid)
        disease_context: Retrieved chunks from disease knowledge base
        scheme_context: Retrieved chunks from scheme knowledge base
        final_answer: Generated response text
        disease_retrieval_success: Whether disease retrieval succeeded (for graceful degradation)
        scheme_retrieval_success: Whether scheme retrieval succeeded (for graceful degradation)
        error_message: Optional error message if something went wrong
        conversation_context: Previous conversation history (formatted string)
        recent_intents: List of recent intent classifications
        confidence: Confidence score for the answer (0.0 to 1.0)
        sources: Source documents with scores
        disease_docs: Retrieved disease documents (for confidence calculation)
        scheme_docs: Retrieved scheme documents (for confidence calculation)
        disease_scores: Relevance scores for disease documents
        scheme_scores: Relevance scores for scheme documents
    """
    query: str
    enhanced_query: str
    intent: Literal["disease", "scheme", "hybrid"]
    disease_context: list[str]
    scheme_context: list[str]
    final_answer: str
    disease_retrieval_success: bool
    scheme_retrieval_success: bool
    error_message: Optional[str]
    conversation_context: str
    recent_intents: list[str]
    confidence: float
    sources: list[dict]
    disease_docs: list
    scheme_docs: list
    disease_scores: list[float]
    scheme_scores: list[float]


class QueryRouter:
    """
    Routes queries to appropriate knowledge bases using LangGraph workflows.
    
    Implements a state machine that:
    1. Enhances query (spell correction + synonym expansion)
    2. Classifies query intent
    3. Routes to appropriate vector store(s)
    4. Retrieves relevant context
    5. Generates farmer-friendly response
    """
    
    def __init__(
        self,
        intent_classifier: IntentClassifier,
        disease_retriever: Optional[object] = None,
        scheme_retriever: Optional[object] = None,
        response_generator: Optional[object] = None,
        confidence_scorer: Optional[object] = None,
        query_enhancer: Optional[object] = None
    ):
        """
        Initialize the query router with required components.
        
        Args:
            intent_classifier: IntentClassifier instance for query classification
            disease_retriever: VectorStoreRetriever for disease knowledge base
            scheme_retriever: VectorStoreRetriever for scheme knowledge base
            response_generator: ResponseGenerator for answer synthesis
            confidence_scorer: ConfidenceScorer for calculating answer confidence
            query_enhancer: QueryEnhancer for query expansion and spell correction
        """
        self.intent_classifier = intent_classifier
        self.disease_retriever = disease_retriever
        self.scheme_retriever = scheme_retriever
        self.response_generator = response_generator
        self.confidence_scorer = confidence_scorer
        self.query_enhancer = query_enhancer
        
        # Build the LangGraph workflow
        self.graph = self._build_graph()
        
        logger.info("QueryRouter initialized with LangGraph workflow")
    
    def _build_graph(self) -> StateGraph:
        """
        Build LangGraph workflow with nodes and conditional edges.
        
        Workflow: Enhance → Classify → Route → Retrieve → Generate
        
        Returns:
            Compiled StateGraph ready for execution
        """
        # Create workflow with AgentState
        workflow = StateGraph(AgentState)
        
        # Add nodes for each step in the workflow
        workflow.add_node("enhance", self._enhance_node)
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve_disease", self._retrieve_disease_node)
        workflow.add_node("retrieve_scheme", self._retrieve_scheme_node)
        workflow.add_node("retrieve_hybrid", self._retrieve_hybrid_node)
        workflow.add_node("generate", self._generate_node)
        
        # Add edge from enhancement to classification
        workflow.add_edge("enhance", "classify")
        
        # Add conditional edges based on intent classification
        workflow.add_conditional_edges(
            "classify",
            self._route_query,
            {
                "disease": "retrieve_disease",
                "scheme": "retrieve_scheme",
                "hybrid": "retrieve_hybrid"
            }
        )
        
        # Add edges from retrieval nodes to generation
        workflow.add_edge("retrieve_disease", "generate")
        workflow.add_edge("retrieve_scheme", "generate")
        workflow.add_edge("retrieve_hybrid", "generate")
        
        # Add edge from generation to end
        workflow.add_edge("generate", END)
        
        # Set entry point to enhancement
        workflow.set_entry_point("enhance")
        
        logger.info("LangGraph workflow built successfully with query enhancement")
        
        return workflow.compile()
    
    def _enhance_node(self, state: AgentState) -> AgentState:
        """
        Node: Enhance query with spell correction and synonym expansion.
        
        This node applies query enhancement before classification to improve:
        - Spell correction for typos and colloquial language
        - Synonym expansion for better retrieval coverage
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with enhanced_query
        """
        original_query = state["query"]
        
        # If query enhancer is not available, use original query
        if not self.query_enhancer or not self.query_enhancer.enabled:
            logger.info("Query enhancement disabled - using original query")
            state["enhanced_query"] = original_query
            return state
        
        try:
            logger.info(f"Enhancing query: '{original_query[:100]}...'")
            
            # Apply spell correction and synonym expansion using expand_query
            # expand_query already includes spell correction by default
            enhanced_query = self.query_enhancer.expand_query(
                original_query,
                apply_spell_correction=self.query_enhancer.spell_correction_enabled
            )
            
            # Log original and enhanced queries for analysis
            if enhanced_query != original_query:
                logger.info(
                    f"Query enhanced:\n"
                    f"  Original: '{original_query}'\n"
                    f"  Enhanced: '{enhanced_query}'"
                )
            else:
                logger.info("Query unchanged after enhancement")
            
            state["enhanced_query"] = enhanced_query
            return state
            
        except Exception as e:
            logger.error(f"Query enhancement failed: {str(e)}")
            # Fall back to original query on error
            logger.warning("Falling back to original query")
            state["enhanced_query"] = original_query
            return state
    
    def _classify_node(self, state: AgentState) -> AgentState:
        """
        Node: Classify query intent using IntentClassifier with retry logic.
        
        Uses enhanced_query for classification to benefit from spell correction
        and synonym expansion. Also detects ambiguous queries that need clarification.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with intent classification and ambiguity detection
        """
        # Use enhanced query for classification
        query = state.get("enhanced_query", state["query"])
        logger.info(f"Classifying query: '{query[:100]}...'")
        
        @retry_with_exponential_backoff(max_retries=3)
        def classify_with_retry():
            try:
                return self.intent_classifier.classify(query)
            except Exception as e:
                logger.error(f"Classification error: {str(e)}")
                raise LLMAPIError(f"Intent classification failed: {str(e)}")
        
        try:
            # Classify the query with retry logic
            classification = classify_with_retry()
            
            # Update state with intent and classification details
            state["intent"] = classification.intent
            state["confidence"] = classification.confidence
            state["classification"] = classification  # Store full classification object
            
            # Log ambiguity detection
            if classification.is_ambiguous:
                logger.warning(
                    f"Ambiguous query detected - Intent: '{classification.intent}', "
                    f"Confidence: {classification.confidence:.2f}, "
                    f"Reason: {classification.ambiguity_reason}"
                )
                if classification.alternative_intents:
                    logger.info(f"Alternative intents: {classification.alternative_intents}")
            else:
                logger.info(
                    f"Query classified as '{classification.intent}' "
                    f"with confidence {classification.confidence:.2f}"
                )
            
            return state
            
        except Exception as e:
            logger.error(f"Classification failed after retries: {str(e)}")
            # Default to disease intent on error
            state["intent"] = "disease"
            state["confidence"] = 0.3
            state["error_message"] = handle_llm_error(e, "intent classification")
            return state
    
    def _route_query(self, state: AgentState) -> str:
        """
        Conditional edge function: Route based on intent.
        
        Args:
            state: Current agent state
            
        Returns:
            Next node name based on intent
        """
        intent = state["intent"]
        logger.info(f"Routing query with intent: {intent}")
        return intent
    
    def _retrieve_disease_node(self, state: AgentState) -> AgentState:
        """
        Node: Retrieve context from disease knowledge base with error handling.
        Supports contextual re-ranking using conversation history.
        Stores documents and scores for confidence calculation.
        Uses enhanced_query for better retrieval.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with disease context, documents, and scores
        """
        # Use enhanced query for retrieval
        query = state.get("enhanced_query", state["query"])
        logger.info("Retrieving from disease knowledge base...")
        
        try:
            if self.disease_retriever:
                # Retrieve documents from disease vector store
                @retry_with_exponential_backoff(max_retries=2)
                def retrieve_with_retry():
                    try:
                        # Extract conversation history for contextual re-ranking
                        conversation_history = self._extract_conversation_history(state)
                        return self.disease_retriever.retrieve(
                            query, 
                            conversation_history=conversation_history
                        )
                    except Exception as e:
                        logger.error(f"Disease retrieval error: {str(e)}")
                        raise VectorStoreError(f"Disease retrieval failed: {str(e)}")
                
                docs = retrieve_with_retry()
                
                # Extract text content and store documents
                state["disease_context"] = [doc.page_content for doc in docs]
                state["disease_docs"] = docs
                state["disease_retrieval_success"] = True
                
                # Get source information with confidence scores
                try:
                    conversation_history = self._extract_conversation_history(state)
                    disease_sources = self.disease_retriever.retrieve_with_confidence(
                        query,
                        conversation_history=conversation_history
                    )
                    state["disease_sources"] = disease_sources
                except Exception as e:
                    logger.warning(f"Failed to get disease source confidence: {e}")
                    state["disease_sources"] = []
                
                # Try to get scores if available (from re-ranking)
                # For now, use placeholder scores (will be improved with actual scores)
                state["disease_scores"] = [1.0] * len(docs)
                
                logger.info(
                    f"Retrieved {len(state['disease_context'])} chunks "
                    f"from disease knowledge base"
                )
            else:
                logger.warning("Disease retriever not configured")
                state["disease_context"] = []
                state["disease_docs"] = []
                state["disease_scores"] = []
                state["disease_sources"] = []
                state["disease_retrieval_success"] = False
            
            # Ensure scheme_context is initialized
            if "scheme_context" not in state:
                state["scheme_context"] = []
                state["scheme_docs"] = []
                state["scheme_scores"] = []
                state["scheme_sources"] = []
                state["scheme_retrieval_success"] = False
            
            return state
            
        except Exception as e:
            logger.error(f"Disease retrieval failed: {str(e)}")
            state["disease_context"] = []
            state["disease_docs"] = []
            state["disease_scores"] = []
            state["disease_sources"] = []
            state["disease_retrieval_success"] = False
            if "scheme_context" not in state:
                state["scheme_context"] = []
                state["scheme_docs"] = []
                state["scheme_scores"] = []
                state["scheme_sources"] = []
                state["scheme_retrieval_success"] = False
            return state
    
    def _retrieve_scheme_node(self, state: AgentState) -> AgentState:
        """
        Node: Retrieve context from scheme knowledge base with error handling.
        Supports contextual re-ranking using conversation history.
        Stores documents and scores for confidence calculation.
        Uses enhanced_query for better retrieval.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with scheme context, documents, and scores
        """
        # Use enhanced query for retrieval
        query = state.get("enhanced_query", state["query"])
        logger.info("Retrieving from scheme knowledge base...")
        
        try:
            if self.scheme_retriever:
                # Retrieve documents from scheme vector store
                @retry_with_exponential_backoff(max_retries=2)
                def retrieve_with_retry():
                    try:
                        # Extract conversation history for contextual re-ranking
                        conversation_history = self._extract_conversation_history(state)
                        return self.scheme_retriever.retrieve(
                            query,
                            conversation_history=conversation_history
                        )
                    except Exception as e:
                        logger.error(f"Scheme retrieval error: {str(e)}")
                        raise VectorStoreError(f"Scheme retrieval failed: {str(e)}")
                
                docs = retrieve_with_retry()
                
                # Extract text content and store documents
                state["scheme_context"] = [doc.page_content for doc in docs]
                state["scheme_docs"] = docs
                state["scheme_retrieval_success"] = True
                
                # Get source information with confidence scores
                try:
                    conversation_history = self._extract_conversation_history(state)
                    scheme_sources = self.scheme_retriever.retrieve_with_confidence(
                        query,
                        conversation_history=conversation_history
                    )
                    state["scheme_sources"] = scheme_sources
                except Exception as e:
                    logger.warning(f"Failed to get scheme source confidence: {e}")
                    state["scheme_sources"] = []
                
                # Try to get scores if available (from re-ranking)
                state["scheme_scores"] = [1.0] * len(docs)
                
                logger.info(
                    f"Retrieved {len(state['scheme_context'])} chunks "
                    f"from scheme knowledge base"
                )
            else:
                logger.warning("Scheme retriever not configured")
                state["scheme_context"] = []
                state["scheme_docs"] = []
                state["scheme_scores"] = []
                state["scheme_sources"] = []
                state["scheme_retrieval_success"] = False
            
            # Ensure disease_context is initialized
            if "disease_context" not in state:
                state["disease_context"] = []
                state["disease_docs"] = []
                state["disease_sources"] = []
                state["disease_scores"] = []
                state["disease_retrieval_success"] = False
            
            return state
            
        except Exception as e:
            logger.error(f"Scheme retrieval failed: {str(e)}")
            state["scheme_context"] = []
            state["scheme_docs"] = []
            state["scheme_scores"] = []
            state["scheme_sources"] = []
            state["scheme_retrieval_success"] = False
            if "disease_context" not in state:
                state["disease_context"] = []
                state["disease_docs"] = []
                state["disease_scores"] = []
                state["disease_retrieval_success"] = False
            return state
    
    def _retrieve_hybrid_node(self, state: AgentState) -> AgentState:
        """
        Node: Retrieve context from both knowledge bases with graceful degradation.
        Supports contextual re-ranking using conversation history.
        Uses enhanced_query for better retrieval.
        
        Implements graceful degradation: if one retrieval fails, continue with the other.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with both disease and scheme context
        """
        # Use enhanced query for retrieval
        query = state.get("enhanced_query", state["query"])
        logger.info("Retrieving from both knowledge bases (hybrid)...")
        
        # Extract conversation history for contextual re-ranking
        conversation_history = self._extract_conversation_history(state)
        
        # Track success for graceful degradation
        disease_success = False
        scheme_success = False
        
        # Storage for source information with confidence scores
        disease_sources = []
        scheme_sources = []
        
        # Try disease retrieval
        try:
            if self.disease_retriever:
                @retry_with_exponential_backoff(max_retries=2)
                def retrieve_disease_with_retry():
                    try:
                        return self.disease_retriever.retrieve(
                            query,
                            conversation_history=conversation_history
                        )
                    except Exception as e:
                        logger.error(f"Disease retrieval error: {str(e)}")
                        raise VectorStoreError(f"Disease retrieval failed: {str(e)}")
                
                disease_docs = retrieve_disease_with_retry()
                state["disease_context"] = [doc.page_content for doc in disease_docs]
                
                # Get source information with confidence scores
                try:
                    disease_sources = self.disease_retriever.retrieve_with_confidence(
                        query,
                        conversation_history=conversation_history
                    )
                    state["disease_sources"] = disease_sources
                except Exception as e:
                    logger.warning(f"Failed to get disease source confidence: {e}")
                    state["disease_sources"] = []
                
                disease_success = True
                logger.info(
                    f"Retrieved {len(state['disease_context'])} chunks "
                    f"from disease knowledge base"
                )
            else:
                logger.warning("Disease retriever not configured")
                state["disease_context"] = []
                state["disease_sources"] = []
        except Exception as e:
            logger.error(f"Disease retrieval failed in hybrid mode: {str(e)}")
            state["disease_context"] = []
            state["disease_sources"] = []
        
        # Try scheme retrieval (continue even if disease failed)
        try:
            if self.scheme_retriever:
                @retry_with_exponential_backoff(max_retries=2)
                def retrieve_scheme_with_retry():
                    try:
                        return self.scheme_retriever.retrieve(
                            query,
                            conversation_history=conversation_history
                        )
                    except Exception as e:
                        logger.error(f"Scheme retrieval error: {str(e)}")
                        raise VectorStoreError(f"Scheme retrieval failed: {str(e)}")
                
                scheme_docs = retrieve_scheme_with_retry()
                state["scheme_context"] = [doc.page_content for doc in scheme_docs]
                
                # Get source information with confidence scores
                try:
                    scheme_sources = self.scheme_retriever.retrieve_with_confidence(
                        query,
                        conversation_history=conversation_history
                    )
                    state["scheme_sources"] = scheme_sources
                except Exception as e:
                    logger.warning(f"Failed to get scheme source confidence: {e}")
                    state["scheme_sources"] = []
                
                scheme_success = True
                logger.info(
                    f"Retrieved {len(state['scheme_context'])} chunks "
                    f"from scheme knowledge base"
                )
            else:
                logger.warning("Scheme retriever not configured")
                state["scheme_context"] = []
                state["scheme_sources"] = []
        except Exception as e:
            logger.error(f"Scheme retrieval failed in hybrid mode: {str(e)}")
            state["scheme_context"] = []
            state["scheme_sources"] = []
        
        # Store success status for graceful degradation
        state["disease_retrieval_success"] = disease_success
        state["scheme_retrieval_success"] = scheme_success
        
        # Log graceful degradation status
        if disease_success and scheme_success:
            logger.info("✓ Hybrid retrieval: Both knowledge bases succeeded")
        elif disease_success or scheme_success:
            logger.warning(
                f"⚠ Hybrid retrieval: Partial success "
                f"(disease: {disease_success}, scheme: {scheme_success})"
            )
        else:
            logger.error("✗ Hybrid retrieval: Both knowledge bases failed")
        
        return state
    
    def _generate_node(self, state: AgentState) -> AgentState:
        """
        Node: Generate response from retrieved context with retry logic, graceful degradation, and conversation context.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with final answer
        """
        query = state["query"]
        intent = state["intent"]
        disease_context = state.get("disease_context", [])
        scheme_context = state.get("scheme_context", [])
        disease_sources = state.get("disease_sources", [])
        scheme_sources = state.get("scheme_sources", [])
        disease_success = state.get("disease_retrieval_success", True)
        scheme_success = state.get("scheme_retrieval_success", True)
        conversation_context = state.get("conversation_context", "")
        
        logger.info("Generating response...")
        
        try:
            if self.response_generator:
                # Generate response using context with retry logic
                @retry_with_exponential_backoff(max_retries=3)
                def generate_with_retry():
                    try:
                        return self.response_generator.generate(
                            query=query,
                            intent=intent,
                            disease_context=disease_context,
                            scheme_context=scheme_context,
                            conversation_context=conversation_context,
                            disease_sources=disease_sources,
                            scheme_sources=scheme_sources
                        )
                    except Exception as e:
                        logger.error(f"Response generation error: {str(e)}")
                        raise LLMAPIError(f"Response generation failed: {str(e)}")
                
                answer = generate_with_retry()
                
                # Add graceful degradation message if applicable
                degradation_msg = graceful_degradation_message(
                    intent=intent,
                    disease_success=disease_success,
                    scheme_success=scheme_success
                )
                
                if degradation_msg:
                    answer += degradation_msg
                
                # Calculate confidence score if confidence scorer is available
                if self.confidence_scorer:
                    # Combine documents and scores from both sources
                    all_docs = state.get("disease_docs", []) + state.get("scheme_docs", [])
                    all_scores = state.get("disease_scores", []) + state.get("scheme_scores", [])
                    
                    if all_docs and all_scores:
                        confidence, sources, is_out_of_scope, out_of_scope_reason = \
                            self.confidence_scorer.calculate_confidence(
                                all_docs, all_scores, intent
                            )
                        
                        # Add disclaimer if confidence is low
                        answer = self.confidence_scorer.add_confidence_disclaimer(
                            answer, confidence
                        )
                        
                        state["confidence"] = confidence
                        state["sources"] = sources
                        state["is_out_of_scope"] = is_out_of_scope
                        state["out_of_scope_reason"] = out_of_scope_reason
                        
                        logger.info(
                            f"Confidence calculated: {confidence:.3f} "
                            f"({self.confidence_scorer.get_confidence_level(confidence)})"
                        )
                    else:
                        state["confidence"] = 0.5  # Default medium confidence
                        state["sources"] = []
                else:
                    state["confidence"] = 0.5  # Default medium confidence
                    state["sources"] = []
                
                state["final_answer"] = answer
                
                logger.info(
                    f"Generated response ({len(answer)} characters)"
                )
            else:
                logger.warning("Response generator not configured")
                # Create a simple fallback response
                answer = self._create_fallback_response(
                    intent, disease_context, scheme_context
                )
                
                # Add graceful degradation message if applicable
                degradation_msg = graceful_degradation_message(
                    intent=intent,
                    disease_success=disease_success,
                    scheme_success=scheme_success
                )
                
                if degradation_msg:
                    answer += degradation_msg
                
                # Calculate confidence score if confidence scorer is available
                if self.confidence_scorer:
                    # Combine documents and scores from both sources
                    all_docs = state.get("disease_docs", []) + state.get("scheme_docs", [])
                    all_scores = state.get("disease_scores", []) + state.get("scheme_scores", [])
                    
                    if all_docs and all_scores:
                        confidence, sources, is_out_of_scope, out_of_scope_reason = \
                            self.confidence_scorer.calculate_confidence(
                                all_docs, all_scores, intent
                            )
                        
                        # Add disclaimer if confidence is low
                        answer = self.confidence_scorer.add_confidence_disclaimer(
                            answer, confidence
                        )
                        
                        state["confidence"] = confidence
                        state["sources"] = sources
                        state["is_out_of_scope"] = is_out_of_scope
                        state["out_of_scope_reason"] = out_of_scope_reason
                    else:
                        state["confidence"] = 0.5  # Default medium confidence
                        state["is_out_of_scope"] = False
                        state["out_of_scope_reason"] = ""
                        state["sources"] = []
                else:
                    state["confidence"] = 0.5  # Default medium confidence
                    state["sources"] = []
                
                state["final_answer"] = answer
            
            return state
            
        except Exception as e:
            logger.error(f"Response generation failed after retries: {str(e)}")
            error_msg = handle_llm_error(e, "response generation")
            state["final_answer"] = error_msg
            state["error_message"] = error_msg
            return state
    
    def _create_fallback_response(
        self,
        intent: str,
        disease_context: list[str],
        scheme_context: list[str]
    ) -> str:
        """
        Create a simple fallback response when generator is not available.
        
        Args:
            intent: Query intent
            disease_context: Disease context chunks
            scheme_context: Scheme context chunks
            
        Returns:
            Fallback response string
        """
        response_parts = []
        
        if disease_context:
            response_parts.append("Disease Information:")
            response_parts.append("\n".join(disease_context[:2]))
        
        if scheme_context:
            if response_parts:
                response_parts.append("\n\nScheme Information:")
            else:
                response_parts.append("Scheme Information:")
            response_parts.append("\n".join(scheme_context[:2]))
        
        if not response_parts:
            return "No relevant information found in the knowledge base."
        
        return "\n".join(response_parts)
    
    def _extract_conversation_history(self, state: AgentState) -> Optional[List[dict]]:
        """
        Extract conversation history from state for contextual re-ranking.
        
        This method converts the conversation_context string and recent_intents
        into a structured format that the reranker can use for contextual boosting.
        
        Note: Since the state contains a formatted string rather than structured history,
        we create a simplified history structure using recent_intents and the current query.
        For full conversation history, the session manager should be used directly.
        
        Args:
            state: Current agent state
            
        Returns:
            List of conversation turn dictionaries or None if no history available
        """
        conversation_context = state.get("conversation_context", "")
        recent_intents = state.get("recent_intents", [])
        
        if not conversation_context and not recent_intents:
            return None
        
        # Create a simplified conversation history structure
        # This is a basic implementation - for full history, integrate with session manager
        history = []
        
        # If we have recent intents, create placeholder history entries
        # In a full implementation, this would come from the session manager
        if recent_intents:
            for intent in recent_intents[-3:]:  # Last 3 intents
                history.append({
                    "query": "",  # Not available in current state
                    "response": "",  # Not available in current state
                    "intent": intent
                })
        
        # If conversation context is available, try to extract key information
        if conversation_context:
            # The conversation_context is a formatted string
            # For now, we'll use it as-is in a single history entry
            # A more sophisticated implementation would parse the string
            if not history:
                history.append({
                    "query": conversation_context[:200],  # Use first part as query context
                    "response": "",
                    "intent": recent_intents[-1] if recent_intents else "unknown"
                })
        
        return history if history else None
    
    def route_query(self, query: str, conversation_context: str = "", recent_intents: list = None) -> dict:
        """
        Execute routing workflow for a query with enhanced error handling and conversation context.
        
        Args:
            query: The farmer's natural language query
            conversation_context: Previous conversation history (formatted string)
            recent_intents: List of recent intent classifications
            
        Returns:
            Dictionary containing the final state with answer
        """
        logger.info(f"Routing query: '{query[:100]}...'")
        
        if conversation_context:
            logger.info(f"Using conversation context ({len(conversation_context)} chars)")
        
        try:
            # Initialize state with all required fields
            initial_state = {
                "query": query,
                "enhanced_query": query,  # Will be updated by enhance node
                "intent": "disease",  # Will be updated by classify node
                "disease_context": [],
                "scheme_context": [],
                "final_answer": "",
                "disease_retrieval_success": False,
                "scheme_retrieval_success": False,
                "error_message": None,
                "conversation_context": conversation_context,
                "recent_intents": recent_intents or [],
                "confidence": 0.5,
                "sources": [],
                "disease_docs": [],
                "scheme_docs": [],
                "disease_scores": [],
                "scheme_scores": []
            }
            
            # Execute the workflow
            final_state = self.graph.invoke(initial_state)
            
            logger.info("Query routing completed successfully")
            
            return final_state
            
        except Exception as e:
            logger.error(f"Query routing failed: {str(e)}")
            # Return error state
            return {
                "query": query,
                "intent": "unknown",
                "disease_context": [],
                "scheme_context": [],
                "final_answer": handle_llm_error(e, "query routing"),
                "disease_retrieval_success": False,
                "scheme_retrieval_success": False,
                "error_message": str(e),
                "conversation_context": conversation_context,
                "recent_intents": recent_intents or []
            }
