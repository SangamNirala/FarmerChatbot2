"""
Session Manager for Multi-turn Conversations
Manages conversation history and session state for contextual interactions.
"""

import logging
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from threading import Lock

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """Represents a single turn in a conversation."""
    query: str
    response: str
    intent: str
    timestamp: datetime = field(default_factory=datetime.now)
    original_language: str = 'en'  # Language of the original query
    translation_performed: bool = False  # Whether translation was used
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "query": self.query,
            "response": self.response,
            "intent": self.intent,
            "timestamp": self.timestamp.isoformat(),
            "original_language": self.original_language,
            "translation_performed": self.translation_performed
        }


@dataclass
class ClarificationContext:
    """Represents clarification context for an ambiguous query."""
    clarification_id: str
    original_query: str
    suggested_intents: List[Dict[str, float]]
    clarification_questions: List[str]
    ambiguity_reason: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "clarification_id": self.clarification_id,
            "original_query": self.original_query,
            "suggested_intents": self.suggested_intents,
            "clarification_questions": self.clarification_questions,
            "ambiguity_reason": self.ambiguity_reason,
            "created_at": self.created_at.isoformat()
        }
    
    def is_expired(self, timeout_minutes: int = 5) -> bool:
        """
        Check if clarification context has expired.
        
        Args:
            timeout_minutes: Timeout in minutes (default: 5)
            
        Returns:
            True if expired, False otherwise
        """
        return datetime.now() - self.created_at > timedelta(minutes=timeout_minutes)


@dataclass
class ConversationSession:
    """Represents a conversation session with history."""
    session_id: str
    history: List[ConversationTurn] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    last_accessed: datetime = field(default_factory=datetime.now)
    max_turns: int = 5  # Keep last 5 exchanges
    preferred_language: str = 'en'  # User's preferred language for responses
    clarification_context: Optional[ClarificationContext] = None  # Active clarification context
    
    def add_turn(
        self,
        query: str,
        response: str,
        intent: str,
        original_language: str = 'en',
        translation_performed: bool = False
    ) -> None:
        """
        Add a conversation turn to history.
        
        Implements context window management by keeping only the last N turns.
        
        Args:
            query: User's query
            response: System's response
            intent: Classified intent
            original_language: Language of the original query
            translation_performed: Whether translation was used
        """
        turn = ConversationTurn(
            query=query,
            response=response,
            intent=intent,
            original_language=original_language,
            translation_performed=translation_performed
        )
        self.history.append(turn)
        
        # Update preferred language based on most recent query
        if original_language != 'en':
            self.preferred_language = original_language
        
        # Keep only last max_turns exchanges
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]
        
        self.last_accessed = datetime.now()
        
        logger.info(
            f"Added turn to session {self.session_id}. "
            f"History size: {len(self.history)}/{self.max_turns}, "
            f"Language: {original_language}"
        )
    
    def set_clarification_context(
        self,
        original_query: str,
        suggested_intents: List[Dict[str, float]],
        clarification_questions: List[str],
        ambiguity_reason: Optional[str] = None
    ) -> str:
        """
        Store clarification context for an ambiguous query.
        
        Args:
            original_query: The original ambiguous query
            suggested_intents: List of possible intents with confidence scores
            clarification_questions: List of clarifying questions
            ambiguity_reason: Explanation of why the query is ambiguous
            
        Returns:
            clarification_id: Unique identifier for this clarification
        """
        clarification_id = str(uuid.uuid4())
        
        self.clarification_context = ClarificationContext(
            clarification_id=clarification_id,
            original_query=original_query,
            suggested_intents=suggested_intents,
            clarification_questions=clarification_questions,
            ambiguity_reason=ambiguity_reason
        )
        
        self.last_accessed = datetime.now()
        
        logger.info(
            f"Set clarification context for session {self.session_id}. "
            f"Clarification ID: {clarification_id}, "
            f"Suggested intents: {len(suggested_intents)}"
        )
        
        return clarification_id
    
    def get_clarification_context(self, timeout_minutes: int = 5) -> Optional[ClarificationContext]:
        """
        Retrieve clarification context if it exists and hasn't expired.
        
        Args:
            timeout_minutes: Timeout in minutes (default: 5)
            
        Returns:
            ClarificationContext if exists and not expired, None otherwise
        """
        if self.clarification_context is None:
            return None
        
        # Check if expired
        if self.clarification_context.is_expired(timeout_minutes):
            logger.info(
                f"Clarification context expired for session {self.session_id}. "
                f"Clarification ID: {self.clarification_context.clarification_id}"
            )
            self.clarification_context = None
            return None
        
        return self.clarification_context
    
    def clear_clarification_context(self) -> None:
        """Clear the clarification context after successful resolution."""
        if self.clarification_context:
            logger.info(
                f"Cleared clarification context for session {self.session_id}. "
                f"Clarification ID: {self.clarification_context.clarification_id}"
            )
            self.clarification_context = None
    
    def get_context_string(self) -> str:
        """
        Get conversation history as a formatted string for LLM context.
        
        Returns:
            Formatted conversation history
        """
        if not self.history:
            return ""
        
        context_parts = ["Previous conversation:"]
        for idx, turn in enumerate(self.history, 1):
            context_parts.append(f"\nTurn {idx}:")
            context_parts.append(f"Farmer: {turn.query}")
            context_parts.append(f"Assistant: {turn.response[:200]}...")  # Truncate long responses
        
        return "\n".join(context_parts)
    
    def get_recent_intents(self) -> List[str]:
        """
        Get list of recent intents from conversation history.
        
        Returns:
            List of intent strings
        """
        return [turn.intent for turn in self.history]
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            "session_id": self.session_id,
            "history": [turn.to_dict() for turn in self.history],
            "created_at": self.created_at.isoformat(),
            "last_accessed": self.last_accessed.isoformat(),
            "turn_count": len(self.history),
            "max_turns": self.max_turns,
            "preferred_language": self.preferred_language
        }
        
        # Include clarification context if it exists
        if self.clarification_context:
            result["clarification_context"] = self.clarification_context.to_dict()
        
        return result


class SessionManager:
    """
    Manages conversation sessions with in-memory storage.
    
    Features:
    - Session creation and retrieval
    - Conversation history management
    - Context window management (last 5 exchanges)
    - Session expiration and cleanup
    - Clarification context storage and retrieval
    - Thread-safe operations
    
    Note: Uses in-memory storage. For production, consider Redis or database.
    """
    
    def __init__(
        self,
        max_turns: int = 5,
        session_timeout_minutes: int = 30,
        clarification_timeout_minutes: int = 5
    ):
        """
        Initialize session manager.
        
        Args:
            max_turns: Maximum number of conversation turns to keep
            session_timeout_minutes: Session expiration time in minutes
            clarification_timeout_minutes: Clarification context timeout in minutes
        """
        self.sessions: Dict[str, ConversationSession] = {}
        self.max_turns = max_turns
        self.session_timeout = timedelta(minutes=session_timeout_minutes)
        self.clarification_timeout_minutes = clarification_timeout_minutes
        self.lock = Lock()  # Thread safety for concurrent requests
        
        logger.info(
            f"SessionManager initialized (max_turns={max_turns}, "
            f"timeout={session_timeout_minutes}min, "
            f"clarification_timeout={clarification_timeout_minutes}min)"
        )
    
    def create_session(self) -> str:
        """
        Create a new conversation session.
        
        Returns:
            New session ID (UUID)
        """
        session_id = str(uuid.uuid4())
        
        with self.lock:
            session = ConversationSession(
                session_id=session_id,
                max_turns=self.max_turns
            )
            self.sessions[session_id] = session
        
        logger.info(f"Created new session: {session_id}")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """
        Get an existing session by ID.
        
        Args:
            session_id: Session identifier
            
        Returns:
            ConversationSession if found and not expired, None otherwise
        """
        with self.lock:
            session = self.sessions.get(session_id)
            
            if session is None:
                logger.warning(f"Session not found: {session_id}")
                return None
            
            # Check if session has expired
            if datetime.now() - session.last_accessed > self.session_timeout:
                logger.info(f"Session expired: {session_id}")
                del self.sessions[session_id]
                return None
            
            return session
    
    def add_turn(
        self,
        session_id: str,
        query: str,
        response: str,
        intent: str,
        original_language: str = 'en',
        translation_performed: bool = False
    ) -> bool:
        """
        Add a conversation turn to a session.
        
        Args:
            session_id: Session identifier
            query: User's query
            response: System's response
            intent: Classified intent
            original_language: Language of the original query
            translation_performed: Whether translation was used
            
        Returns:
            True if successful, False if session not found
        """
        session = self.get_session(session_id)
        
        if session is None:
            logger.error(f"Cannot add turn: session {session_id} not found")
            return False
        
        with self.lock:
            session.add_turn(query, response, intent, original_language, translation_performed)
        
        return True
    
    def get_conversation_context(self, session_id: str) -> Tuple[str, List[str]]:
        """
        Get conversation context for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Tuple of (context_string, recent_intents)
        """
        session = self.get_session(session_id)
        
        if session is None:
            return "", []
        
        return session.get_context_string(), session.get_recent_intents()
    
    def get_preferred_language(self, session_id: str) -> str:
        """
        Get the preferred language for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Language code (e.g., 'en', 'hi', 'ta') or 'en' if session not found
        """
        session = self.get_session(session_id)
        
        if session is None:
            return 'en'
        
        return session.preferred_language
    
    def set_clarification_context(
        self,
        session_id: str,
        original_query: str,
        suggested_intents: List[Dict[str, float]],
        clarification_questions: List[str],
        ambiguity_reason: Optional[str] = None
    ) -> Optional[str]:
        """
        Store clarification context for an ambiguous query.
        
        Args:
            session_id: Session identifier
            original_query: The original ambiguous query
            suggested_intents: List of possible intents with confidence scores
            clarification_questions: List of clarifying questions
            ambiguity_reason: Explanation of why the query is ambiguous
            
        Returns:
            clarification_id if successful, None if session not found
        """
        session = self.get_session(session_id)
        
        if session is None:
            logger.error(f"Cannot set clarification context: session {session_id} not found")
            return None
        
        with self.lock:
            clarification_id = session.set_clarification_context(
                original_query=original_query,
                suggested_intents=suggested_intents,
                clarification_questions=clarification_questions,
                ambiguity_reason=ambiguity_reason
            )
        
        return clarification_id
    
    def get_clarification_context(self, session_id: str) -> Optional[ClarificationContext]:
        """
        Retrieve clarification context for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            ClarificationContext if exists and not expired, None otherwise
        """
        session = self.get_session(session_id)
        
        if session is None:
            return None
        
        return session.get_clarification_context(self.clarification_timeout_minutes)
    
    def clear_clarification_context(self, session_id: str) -> bool:
        """
        Clear clarification context after successful resolution.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if cleared, False if session not found
        """
        session = self.get_session(session_id)
        
        if session is None:
            logger.error(f"Cannot clear clarification context: session {session_id} not found")
            return False
        
        with self.lock:
            session.clear_clarification_context()
        
        return True
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if deleted, False if not found
        """
        with self.lock:
            if session_id in self.sessions:
                del self.sessions[session_id]
                logger.info(f"Deleted session: {session_id}")
                return True
            
            logger.warning(f"Cannot delete: session {session_id} not found")
            return False
    
    def list_sessions(self) -> List[dict]:
        """
        List all active sessions.
        
        Returns:
            List of session dictionaries
        """
        with self.lock:
            # Clean up expired sessions first
            self._cleanup_expired_sessions()
            
            return [
                session.to_dict()
                for session in self.sessions.values()
            ]
    
    def _cleanup_expired_sessions(self) -> None:
        """Remove expired sessions (internal method)."""
        now = datetime.now()
        expired_ids = [
            session_id
            for session_id, session in self.sessions.items()
            if now - session.last_accessed > self.session_timeout
        ]
        
        for session_id in expired_ids:
            del self.sessions[session_id]
            logger.info(f"Cleaned up expired session: {session_id}")
        
        if expired_ids:
            logger.info(f"Cleaned up {len(expired_ids)} expired sessions")
    
    def get_stats(self) -> dict:
        """
        Get session manager statistics.
        
        Returns:
            Dictionary with statistics
        """
        with self.lock:
            self._cleanup_expired_sessions()
            
            total_turns = sum(
                len(session.history)
                for session in self.sessions.values()
            )
            
            active_clarifications = sum(
                1 for session in self.sessions.values()
                if session.clarification_context is not None
            )
            
            return {
                "active_sessions": len(self.sessions),
                "total_turns": total_turns,
                "max_turns_per_session": self.max_turns,
                "session_timeout_minutes": self.session_timeout.total_seconds() / 60,
                "clarification_timeout_minutes": self.clarification_timeout_minutes,
                "active_clarifications": active_clarifications
            }
