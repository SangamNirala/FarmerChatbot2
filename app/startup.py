"""
Application Startup and Initialization
Handles component initialization and configuration
"""

import logging
from typing import Dict, Any, Optional

from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import validate_configuration, ConfigurationError
from app.embedding_factory import create_embedding_model_from_config
from app.document_processor import DocumentProcessor
from app.intent_classifier import IntentClassifier
from app.clarification_generator import ClarificationGenerator
from app.retriever import VectorStoreRetriever
from app.reranker import ReRanker
from app.hybrid_retriever import HybridRetriever
from app.query_enhancer import QueryEnhancer
from app.response_generator import ResponseGenerator
from app.query_router import QueryRouter
from app.session_manager import SessionManager
from app.language_detector import create_language_detector, LanguageDetector
from app.speech_to_text import create_speech_to_text, SpeechToText
from app.text_to_speech import create_text_to_speech, TextToSpeech
from app.translator import create_translator, Translator
from app.query_analytics import create_query_analytics, QueryAnalytics
from app.related_questions import create_related_questions_generator, RelatedQuestionsGenerator
from app.seasonal_alerts import create_seasonal_alerts, SeasonalAlerts
from app.personalized_recommendations import create_personalized_recommendations, PersonalizedRecommendations
from app.feedback_manager import create_feedback_manager, FeedbackManager
from app.confidence_scorer import ConfidenceScorer

logger = logging.getLogger(__name__)


class ApplicationState:
    """Container for application-wide components"""
    
    def __init__(self):
        self.query_router: Optional[QueryRouter] = None
        self.disease_retriever: Optional[VectorStoreRetriever] = None
        self.scheme_retriever: Optional[VectorStoreRetriever] = None
        self.disease_hybrid_retriever: Optional[HybridRetriever] = None
        self.scheme_hybrid_retriever: Optional[HybridRetriever] = None
        self.classifier_llm: Optional[ChatGoogleGenerativeAI] = None
        self.generator_llm: Optional[ChatGoogleGenerativeAI] = None
        self.session_manager: Optional[SessionManager] = None
        self.language_detector: Optional[LanguageDetector] = None
        self.translator: Optional[Translator] = None
        self.speech_to_text: Optional[SpeechToText] = None
        self.text_to_speech: Optional[TextToSpeech] = None
        self.query_analytics: Optional[QueryAnalytics] = None
        self.related_questions_generator: Optional[RelatedQuestionsGenerator] = None
        self.seasonal_alerts: Optional[SeasonalAlerts] = None
        self.personalized_recommendations: Optional[PersonalizedRecommendations] = None
        self.feedback_manager: Optional[FeedbackManager] = None
        self.intent_classifier: Optional[IntentClassifier] = None
        self.clarification_generator: Optional[ClarificationGenerator] = None
        self.config: Optional[Dict[str, str]] = None
        self.audio_cache: Dict[str, Dict[str, Any]] = {}


def initialize_application() -> ApplicationState:
    """
    Initialize all application components.
    
    Returns:
        ApplicationState with all initialized components
        
    Raises:
        ConfigurationError: If configuration is invalid
        RuntimeError: If initialization fails
    """
    logger.info("=" * 70)
    logger.info("AGRICULTURE CHATBOT RAG SYSTEM - STARTING UP")
    logger.info("=" * 70)
    
    state = ApplicationState()
    
    try:
        # Validate configuration
        logger.info("Validating configuration...")
        config = validate_configuration()
        logger.info("✓ Configuration validated")
        
        # Get configuration values
        api_key = config.get("GEMINI_API_KEY")
        vector_store_path = config.get("VECTOR_STORE_PATH")
        retrieval_k = config.get_int("RETRIEVAL_TOP_K", 4)
        similarity_threshold = config.get_float("SIMILARITY_THRESHOLD", 0.7)
        
        logger.info(f"Vector store path: {vector_store_path}")
        
        # Initialize embedding model
        logger.info("Initializing embedding model...")
        embedding_model = create_embedding_model_from_config(config)
        logger.info("✓ Embedding model initialized")
        
        # Load vector stores
        logger.info("Loading vector stores...")
        disease_vs, scheme_vs = DocumentProcessor.load_vector_stores(
            vector_store_path=vector_store_path,
            embedding_model=embedding_model
        )
        logger.info("✓ Vector stores loaded")
        
        # Load BM25 indexes for hybrid search
        state.disease_hybrid_retriever, state.scheme_hybrid_retriever = _load_hybrid_retrievers(
            config, vector_store_path
        )
        
        # Initialize query enhancer
        query_enhancer = _initialize_query_enhancer(config)
        
        # Initialize re-ranker
        reranker = _initialize_reranker(config)
        
        # Get configuration for retrievers
        hybrid_enabled = config.get_bool("HYBRID_SEARCH_ENABLED", True)
        bm25_weight = config.get_float("BM25_WEIGHT", 0.4)
        semantic_weight = config.get_float("SEMANTIC_WEIGHT", 0.6)
        fusion_method = config.get("FUSION_METHOD", "rrf")
        rrf_k = config.get_int("RRF_K", 60)
        query_expansion_enabled = config.get_bool("QUERY_EXPANSION_ENABLED", True)
        reranking_initial_k = config.get_int("RERANKING_INITIAL_K", 10)
        
        # Validate weights
        if abs((bm25_weight + semantic_weight) - 1.0) > 0.01:
            logger.warning(
                f"BM25_WEIGHT ({bm25_weight}) + SEMANTIC_WEIGHT ({semantic_weight}) "
                f"should sum to 1.0. Normalizing weights..."
            )
            total = bm25_weight + semantic_weight
            bm25_weight = bm25_weight / total
            semantic_weight = semantic_weight / total
            logger.info(f"Normalized weights: BM25={bm25_weight:.2f}, Semantic={semantic_weight:.2f}")
        
        # Check if hybrid search can be enabled
        if hybrid_enabled and (state.disease_hybrid_retriever is None or state.scheme_hybrid_retriever is None):
            logger.warning("Hybrid search enabled but BM25 indexes not loaded. Disabling hybrid search.")
            hybrid_enabled = False
        
        # Adjust retrieval k based on re-ranking
        actual_retrieval_k = reranking_initial_k if reranker else retrieval_k
        
        # Initialize retrievers
        logger.info("Initializing retrievers...")
        state.disease_retriever = VectorStoreRetriever(
            disease_vs,
            k=actual_retrieval_k,
            similarity_threshold=similarity_threshold,
            reranker=reranker,
            hybrid_retriever=state.disease_hybrid_retriever,
            hybrid_enabled=hybrid_enabled,
            bm25_weight=bm25_weight,
            semantic_weight=semantic_weight,
            fusion_method=fusion_method,
            rrf_k=rrf_k,
            query_enhancer=query_enhancer,
            query_expansion_enabled=query_expansion_enabled
        )
        state.scheme_retriever = VectorStoreRetriever(
            scheme_vs,
            k=actual_retrieval_k,
            similarity_threshold=similarity_threshold,
            reranker=reranker,
            hybrid_retriever=state.scheme_hybrid_retriever,
            hybrid_enabled=hybrid_enabled,
            bm25_weight=bm25_weight,
            semantic_weight=semantic_weight,
            fusion_method=fusion_method,
            rrf_k=rrf_k,
            query_enhancer=query_enhancer,
            query_expansion_enabled=query_expansion_enabled
        )
        logger.info(
            f"✓ Retrievers initialized (k={actual_retrieval_k}, "
            f"reranking={'enabled' if reranker else 'disabled'}, "
            f"hybrid={'enabled' if hybrid_enabled else 'disabled'}, "
            f"query_expansion={'enabled' if query_expansion_enabled else 'disabled'})"
        )
        
        # Initialize LLMs
        logger.info("Initializing LLMs...")
        state.classifier_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.0
        )
        state.generator_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.3
        )
        logger.info("✓ LLMs initialized")
        
        # Initialize core components
        logger.info("Initializing system components...")
        ambiguity_threshold = config.get_float("AMBIGUITY_THRESHOLD", 0.6)
        intent_classifier = IntentClassifier(
            state.classifier_llm,
            ambiguity_threshold=ambiguity_threshold
        )
        response_generator = ResponseGenerator(state.generator_llm)
        confidence_scorer = ConfidenceScorer(
            low_confidence_threshold=config.get_float("CONFIDENCE_THRESHOLD", 0.5),
            high_confidence_threshold=0.7,
            out_of_scope_threshold=config.get_float("OUT_OF_SCOPE_THRESHOLD", 0.3)
        )
        logger.info("✓ Confidence scorer initialized")
        
        # Store intent_classifier and config in state for ambiguity handling
        state.intent_classifier = intent_classifier
        state.config = config
        
        # Initialize clarification generator
        clarification_enabled = config.get("CLARIFICATION_ENABLED", "true").lower() == "true"
        if clarification_enabled:
            state.clarification_generator = ClarificationGenerator(state.classifier_llm)
            logger.info("✓ Clarification generator initialized")
        else:
            logger.info("Clarification generator disabled")
        
        # Initialize query router
        state.query_router = QueryRouter(
            intent_classifier=intent_classifier,
            disease_retriever=state.disease_retriever,
            scheme_retriever=state.scheme_retriever,
            response_generator=response_generator,
            confidence_scorer=confidence_scorer,
            query_enhancer=query_enhancer
        )
        logger.info("✓ Query router initialized with query enhancement")
        
        # Initialize session manager
        state.session_manager = SessionManager(
            max_turns=5,
            session_timeout_minutes=30
        )
        logger.info("✓ Session manager initialized")
        
        # Initialize multilingual support
        state.language_detector, state.translator = _initialize_multilingual_support(config)
        
        # Initialize speech services
        state.speech_to_text = _initialize_speech_to_text(config)
        state.text_to_speech = _initialize_text_to_speech(config)
        
        # Initialize analytics and recommendations
        state.query_analytics = _initialize_query_analytics(config)
        state.related_questions_generator = _initialize_related_questions(config, state.query_analytics)
        state.seasonal_alerts = _initialize_seasonal_alerts(config)
        state.personalized_recommendations = _initialize_personalized_recommendations(config)
        
        # Initialize feedback manager
        state.feedback_manager = _initialize_feedback_manager(config)
        
        logger.info("=" * 70)
        logger.info("✓ SYSTEM READY - All components initialized successfully")
        logger.info("=" * 70)
        
        return state
        
    except ConfigurationError as e:
        logger.error(str(e))
        raise RuntimeError(str(e))
    except Exception as e:
        logger.error(f"Failed to initialize system: {str(e)}")
        raise RuntimeError(f"System initialization failed: {str(e)}")


def _load_hybrid_retrievers(config, vector_store_path):
    """Load BM25 indexes for hybrid search"""
    logger.info("Loading BM25 indexes for hybrid search...")
    
    disease_hybrid = None
    scheme_hybrid = None
    
    try:
        disease_hybrid = HybridRetriever.load(
            vector_store_path=vector_store_path,
            collection="disease"
        )
        logger.info("✓ Disease BM25 index loaded")
    except Exception as e:
        logger.warning(f"Failed to load disease BM25 index: {str(e)}")
        logger.warning("Hybrid search will be disabled for disease queries")
    
    try:
        scheme_hybrid = HybridRetriever.load(
            vector_store_path=vector_store_path,
            collection="scheme"
        )
        logger.info("✓ Scheme BM25 index loaded")
    except Exception as e:
        logger.warning(f"Failed to load scheme BM25 index: {str(e)}")
        logger.warning("Hybrid search will be disabled for scheme queries")
    
    return disease_hybrid, scheme_hybrid


def _initialize_query_enhancer(config):
    """Initialize query enhancer if enabled"""
    query_expansion_enabled = config.get_bool("QUERY_EXPANSION_ENABLED", True)
    
    if not query_expansion_enabled:
        logger.info("Query expansion disabled")
        return None
    
    max_synonyms = config.get_int("MAX_SYNONYMS_PER_TERM", 3)
    spell_correction_enabled = config.get_bool("SPELL_CORRECTION_ENABLED", True)
    domain_spell_correction_enabled = config.get_bool("DOMAIN_SPELL_CORRECTION_ENABLED", True)  # Task 37.2
    
    logger.info(
        f"Initializing query enhancer with max_synonyms={max_synonyms}, "
        f"spell_correction={spell_correction_enabled}, "
        f"domain_spell_correction={domain_spell_correction_enabled}"
    )
    try:
        query_enhancer = QueryEnhancer(
            enabled=True,
            max_synonyms=max_synonyms,
            spell_correction_enabled=spell_correction_enabled,
            domain_spell_correction_enabled=domain_spell_correction_enabled  # Task 37.2
        )
        stats = query_enhancer.get_statistics()
        logger.info(
            f"✓ Query enhancer initialized (Advanced RAG Features: Query expansion + Spell correction) "
            f"- {stats['total_terms']} terms, {stats['total_synonyms']} synonyms, "
            f"{stats['spell_dict_size']} spell check terms, "
            f"{stats['domain_misspellings_count']} domain misspellings"  # Task 37.2
        )
        return query_enhancer
    except Exception as e:
        logger.warning(f"Failed to initialize query enhancer: {str(e)}")
        logger.warning("Continuing without query expansion")
        return None


def _initialize_reranker(config):
    """Initialize re-ranker if enabled"""
    reranking_enabled = config.get_bool("RERANKING_ENABLED", True)
    
    if not reranking_enabled:
        logger.info("Re-ranking disabled")
        return None
    
    reranking_model = config.get("RERANKING_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranking_top_k = config.get_int("RERANKING_TOP_K", 3)
    
    logger.info(f"Initializing re-ranker with model: {reranking_model}")
    try:
        contextual_reranking_enabled = config.get_bool("CONTEXTUAL_RERANKING_ENABLED", False)
        context_boost_factor = config.get_float("CONTEXT_BOOST_FACTOR", 0.15)
        diversity_reranking_enabled = config.get_bool("DIVERSITY_RERANKING_ENABLED", False)
        relevance_weight = config.get_float("RELEVANCE_WEIGHT", 0.7)
        diversity_weight = config.get_float("DIVERSITY_WEIGHT", 0.3)
        
        reranker = ReRanker(
            model_name=reranking_model,
            top_k=reranking_top_k,
            enabled=True,
            contextual_reranking_enabled=contextual_reranking_enabled,
            context_boost_factor=context_boost_factor,
            diversity_reranking_enabled=diversity_reranking_enabled,
            relevance_weight=relevance_weight,
            diversity_weight=diversity_weight
        )
        logger.info("✓ Re-ranker initialized (Bonus Feature: Improved retrieval accuracy)")
        if contextual_reranking_enabled:
            logger.info(f"✓ Contextual re-ranking enabled with boost factor: {context_boost_factor}")
        if diversity_reranking_enabled:
            logger.info(f"✓ Diversity re-ranking enabled (relevance: {relevance_weight}, diversity: {diversity_weight})")
        return reranker
    except Exception as e:
        logger.warning(f"Failed to initialize re-ranker: {str(e)}")
        logger.warning("Continuing without re-ranking")
        return None


def _initialize_multilingual_support(config):
    """Initialize multilingual support components"""
    supported_languages = config.get_list('SUPPORTED_LANGUAGES', default=['en'])
    translation_enabled = config.get_bool('TRANSLATION_ENABLED', default=True)
    
    language_detector = create_language_detector(supported_languages=supported_languages)
    translator = create_translator(enabled=translation_enabled)
    
    logger.info(
        f"✓ Multilingual support initialized "
        f"(languages: {', '.join(supported_languages)}, "
        f"translation: {'enabled' if translation_enabled else 'disabled'})"
    )
    
    return language_detector, translator


def _initialize_speech_to_text(config):
    """Initialize speech-to-text service"""
    speech_to_text_enabled = config.get_bool('SPEECH_TO_TEXT_ENABLED', default=True)
    speech_to_text = create_speech_to_text(enabled=speech_to_text_enabled)
    
    logger.info(f"✓ Speech-to-text initialized (enabled: {'yes' if speech_to_text_enabled else 'no'})")
    return speech_to_text


def _initialize_text_to_speech(config):
    """Initialize text-to-speech service"""
    text_to_speech_enabled = config.get_bool('TEXT_TO_SPEECH_ENABLED', default=True)
    tts_output_dir = config.get('TTS_OUTPUT_DIR', default='./audio_cache')
    text_to_speech = create_text_to_speech(
        enabled=text_to_speech_enabled,
        output_dir=tts_output_dir
    )
    
    logger.info(
        f"✓ Text-to-speech initialized "
        f"(enabled: {'yes' if text_to_speech_enabled else 'no'}, "
        f"output_dir: {tts_output_dir})"
    )
    return text_to_speech


def _initialize_query_analytics(config):
    """Initialize query analytics"""
    analytics_enabled = config.get_bool('ANALYTICS_ENABLED', default=True)
    analytics_db_path = config.get('ANALYTICS_DB_PATH', default='./data/analytics.db')
    query_analytics = create_query_analytics(
        db_path=analytics_db_path,
        enabled=analytics_enabled
    )
    
    logger.info(
        f"✓ Query analytics initialized "
        f"(enabled: {'yes' if analytics_enabled else 'no'}, "
        f"database: {analytics_db_path})"
    )
    return query_analytics


def _initialize_related_questions(config, query_analytics):
    """Initialize related questions generator"""
    max_related_questions = config.get_int('MAX_RELATED_QUESTIONS', default=5)
    related_questions_generator = create_related_questions_generator(
        query_analytics=query_analytics,
        max_questions=max_related_questions
    )
    
    stats = related_questions_generator.get_statistics()
    logger.info(
        f"✓ Related questions generator initialized "
        f"(max_questions={max_related_questions}, "
        f"analytics={'enabled' if stats['analytics_enabled'] else 'disabled'}, "
        f"predefined_topics={stats['predefined_topics']})"
    )
    return related_questions_generator


def _initialize_seasonal_alerts(config):
    """Initialize seasonal alerts"""
    seasonal_alerts_enabled = config.get_bool('SEASONAL_ALERTS_ENABLED', default=True)
    seasonal_alerts = create_seasonal_alerts(enabled=seasonal_alerts_enabled)
    
    alerts_stats = seasonal_alerts.get_statistics()
    logger.info(
        f"✓ Seasonal alerts initialized "
        f"(enabled: {'yes' if seasonal_alerts_enabled else 'no'}, "
        f"current_season={alerts_stats['current_season']}, "
        f"patterns={alerts_stats['total_seasonal_patterns']})"
    )
    return seasonal_alerts


def _initialize_personalized_recommendations(config):
    """Initialize personalized recommendations"""
    personalized_recommendations_enabled = config.get_bool('PERSONALIZED_RECOMMENDATIONS_ENABLED', default=True)
    personalized_recommendations = create_personalized_recommendations(enabled=personalized_recommendations_enabled)
    
    logger.info(
        f"✓ Personalized recommendations initialized "
        f"(enabled: {'yes' if personalized_recommendations_enabled else 'no'})"
    )
    return personalized_recommendations


def _initialize_feedback_manager(config):
    """Initialize feedback manager"""
    feedback_enabled = config.get_bool('FEEDBACK_ENABLED', default=True)
    feedback_db_path = config.get('FEEDBACK_DB_PATH', default='./data/feedback.db')
    feedback_manager = create_feedback_manager(
        db_path=feedback_db_path,
        enabled=feedback_enabled
    )
    
    logger.info(
        f"✓ Feedback manager initialized "
        f"(enabled: {'yes' if feedback_enabled else 'no'}, "
        f"database: {feedback_db_path})"
    )
    return feedback_manager
