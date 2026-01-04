"""
Error Handling Utilities
Provides retry logic and error handling for LLM API calls and vector store operations.
Requirement: 6.5
"""

import time
import logging
from typing import Callable, TypeVar, Any, Optional
from functools import wraps

logger = logging.getLogger(__name__)

T = TypeVar('T')


class RetryableError(Exception):
    """Base class for errors that should trigger a retry."""
    pass


class LLMAPIError(RetryableError):
    """Error from LLM API calls."""
    pass


class VectorStoreError(RetryableError):
    """Error from vector store operations."""
    pass


class ValidationError(Exception):
    """Error from input validation (should not retry)."""
    pass


def retry_with_exponential_backoff(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    exponential_base: float = 2.0,
    max_delay: float = 60.0,
    retryable_exceptions: tuple = (RetryableError, Exception)
):
    """
    Decorator that implements retry logic with exponential backoff.
    
    Implements Requirement 6.5: Add retry logic for LLM API calls (3 retries with exponential backoff)
    
    Args:
        max_retries: Maximum number of retry attempts (default: 3)
        initial_delay: Initial delay in seconds before first retry (default: 1.0)
        exponential_base: Base for exponential backoff calculation (default: 2.0)
        max_delay: Maximum delay between retries in seconds (default: 60.0)
        retryable_exceptions: Tuple of exception types that should trigger a retry
        
    Returns:
        Decorated function with retry logic
        
    Example:
        @retry_with_exponential_backoff(max_retries=3)
        def call_llm_api():
            # API call that might fail
            pass
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            
            for attempt in range(max_retries + 1):
                try:
                    # Try to execute the function
                    result = func(*args, **kwargs)
                    
                    # If successful and this was a retry, log success
                    if attempt > 0:
                        logger.info(
                            f"✓ {func.__name__} succeeded on attempt {attempt + 1}"
                        )
                    
                    return result
                    
                except retryable_exceptions as e:
                    last_exception = e
                    
                    # If this was the last attempt, raise the exception
                    if attempt == max_retries:
                        logger.error(
                            f"✗ {func.__name__} failed after {max_retries + 1} attempts: {str(e)}"
                        )
                        raise
                    
                    # Calculate delay with exponential backoff
                    delay = min(
                        initial_delay * (exponential_base ** attempt),
                        max_delay
                    )
                    
                    logger.warning(
                        f"⚠ {func.__name__} failed on attempt {attempt + 1}/{max_retries + 1}. "
                        f"Retrying in {delay:.1f}s... Error: {str(e)}"
                    )
                    
                    # Wait before retrying
                    time.sleep(delay)
                
                except Exception as e:
                    # Non-retryable exception, raise immediately
                    logger.error(
                        f"✗ {func.__name__} failed with non-retryable error: {str(e)}"
                    )
                    raise
            
            # This should never be reached, but just in case
            if last_exception:
                raise last_exception
            
        return wrapper
    return decorator


def handle_llm_error(error: Exception, operation: str) -> str:
    """
    Handle LLM API errors and return user-friendly message.
    
    Implements Requirement 6.5: Add LLM API error handling (HTTP 500)
    
    Args:
        error: The exception that occurred
        operation: Description of the operation that failed
        
    Returns:
        User-friendly error message
    """
    error_str = str(error).lower()
    
    # Check for common LLM API errors
    if "quota" in error_str or "rate limit" in error_str:
        logger.error(f"LLM API quota/rate limit exceeded during {operation}")
        return (
            "I apologize, but I'm currently experiencing high demand. "
            "Please try again in a few moments, or contact your local "
            "agricultural extension office for immediate assistance."
        )
    
    elif "api key" in error_str or "authentication" in error_str:
        logger.error(f"LLM API authentication failed during {operation}")
        return (
            "I apologize, but I'm having trouble connecting to my knowledge base. "
            "Please contact the system administrator or try again later."
        )
    
    elif "timeout" in error_str or "timed out" in error_str:
        logger.error(f"LLM API timeout during {operation}")
        return (
            "I apologize, but your request is taking longer than expected. "
            "Please try again with a simpler question, or contact your local "
            "agricultural extension office for assistance."
        )
    
    elif "connection" in error_str or "network" in error_str:
        logger.error(f"LLM API connection error during {operation}")
        return (
            "I apologize, but I'm having trouble connecting to my knowledge base. "
            "Please check your internet connection and try again."
        )
    
    else:
        logger.error(f"Unknown LLM API error during {operation}: {str(error)}")
        return (
            "I apologize, but I encountered an error processing your request. "
            "Please try rephrasing your question or contact your local "
            "agricultural extension office for assistance."
        )


def handle_vector_store_error(error: Exception, operation: str) -> str:
    """
    Handle vector store errors and return user-friendly message.
    
    Implements Requirement 6.5: Add vector store error handling (HTTP 500)
    
    Args:
        error: The exception that occurred
        operation: Description of the operation that failed
        
    Returns:
        User-friendly error message
    """
    error_str = str(error).lower()
    
    # Check for common vector store errors
    if "not found" in error_str or "does not exist" in error_str:
        logger.error(f"Vector store not found during {operation}")
        return (
            "I apologize, but my knowledge base is not available. "
            "Please contact the system administrator."
        )
    
    elif "permission" in error_str or "access denied" in error_str:
        logger.error(f"Vector store permission error during {operation}")
        return (
            "I apologize, but I don't have permission to access my knowledge base. "
            "Please contact the system administrator."
        )
    
    elif "corrupt" in error_str or "invalid" in error_str:
        logger.error(f"Vector store corruption during {operation}")
        return (
            "I apologize, but my knowledge base appears to be corrupted. "
            "Please contact the system administrator."
        )
    
    else:
        logger.error(f"Unknown vector store error during {operation}: {str(error)}")
        return (
            "I apologize, but I'm having trouble accessing my knowledge base. "
            "Please try again later or contact your local agricultural extension office."
        )


def graceful_degradation_message(
    intent: str,
    disease_success: bool,
    scheme_success: bool,
    partial_context: Optional[Any] = None
) -> Optional[str]:
    """
    Generate graceful degradation message for hybrid queries.
    
    Implements Requirement 6.5: Implement graceful degradation for hybrid queries
    
    When a hybrid query partially fails (one knowledge base succeeds, one fails),
    this function generates an appropriate message to inform the user.
    
    Args:
        intent: The query intent (should be "hybrid")
        disease_success: Whether disease retrieval succeeded
        scheme_success: Whether scheme retrieval succeeded
        partial_context: Any partial context that was retrieved
        
    Returns:
        Degradation message if applicable, None if both succeeded or both failed
    """
    if intent != "hybrid":
        return None
    
    # Both succeeded - no degradation needed
    if disease_success and scheme_success:
        return None
    
    # Both failed - will be handled as complete failure
    if not disease_success and not scheme_success:
        return None
    
    # Partial success - generate degradation message
    if disease_success and not scheme_success:
        logger.warning(
            "Hybrid query: Disease retrieval succeeded but scheme retrieval failed. "
            "Providing partial response."
        )
        return (
            "\n\n---\n"
            "**Note:** I was able to provide information about the disease, "
            "but I'm currently having trouble accessing government scheme information. "
            "For details about available subsidies and schemes, please contact your "
            "local agricultural extension office or visit your state's agriculture "
            "department website."
        )
    
    elif scheme_success and not disease_success:
        logger.warning(
            "Hybrid query: Scheme retrieval succeeded but disease retrieval failed. "
            "Providing partial response."
        )
        return (
            "\n\n---\n"
            "**Note:** I was able to provide information about government schemes, "
            "but I'm currently having trouble accessing disease information. "
            "For specific disease management advice, please contact your local "
            "agricultural extension office or a plant pathologist."
        )
    
    return None


class ErrorContext:
    """
    Context manager for tracking errors during operations.
    
    Useful for collecting multiple errors and deciding on appropriate response.
    """
    
    def __init__(self, operation_name: str):
        self.operation_name = operation_name
        self.errors = []
        self.warnings = []
    
    def add_error(self, error: Exception, component: str):
        """Add an error to the context."""
        self.errors.append({
            "component": component,
            "error": error,
            "message": str(error)
        })
        logger.error(f"Error in {component} during {self.operation_name}: {str(error)}")
    
    def add_warning(self, message: str, component: str):
        """Add a warning to the context."""
        self.warnings.append({
            "component": component,
            "message": message
        })
        logger.warning(f"Warning in {component} during {self.operation_name}: {message}")
    
    def has_errors(self) -> bool:
        """Check if any errors were recorded."""
        return len(self.errors) > 0
    
    def has_warnings(self) -> bool:
        """Check if any warnings were recorded."""
        return len(self.warnings) > 0
    
    def get_error_summary(self) -> str:
        """Get a summary of all errors."""
        if not self.has_errors():
            return "No errors"
        
        components = [e["component"] for e in self.errors]
        return f"Errors in: {', '.join(set(components))}"
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            self.add_error(exc_val, "unknown")
        return False  # Don't suppress exceptions
