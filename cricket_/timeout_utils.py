import signal
import functools
import asyncio
import time
from typing import Callable, Any, Optional
import logging

logger = logging.getLogger(__name__)

class TimeoutError(Exception):
    """Custom timeout exception"""
    pass

def timeout_handler(signum, frame):
    """Signal handler for timeout"""
    raise TimeoutError("Operation timed out")

def with_timeout(timeout_seconds: int = 30):
    """Decorator to add timeout protection to functions"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Set signal handler for timeout
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout_seconds)
            
            try:
                result = func(*args, **kwargs)
                signal.alarm(0)  # Cancel alarm
                return result
            except TimeoutError:
                logger.error(f"Function {func.__name__} timed out after {timeout_seconds} seconds")
                raise
            except Exception as e:
                signal.alarm(0)  # Cancel alarm
                raise
            finally:
                # Restore original signal handler
                signal.signal(signal.SIGALRM, old_handler)
        
        return wrapper
    return decorator

def async_with_timeout(timeout_seconds: int = 30):
    """Decorator to add timeout protection to async functions"""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                # Use asyncio.wait_for for async timeout
                result = await asyncio.wait_for(
                    func(*args, **kwargs), 
                    timeout=timeout_seconds
                )
                return result
            except asyncio.TimeoutError:
                logger.error(f"Async function {func.__name__} timed out after {timeout_seconds} seconds")
                raise TimeoutError(f"Operation timed out after {timeout_seconds} seconds")
        
        return wrapper
    return decorator

class CircuitBreaker:
    """Circuit breaker pattern to prevent repeated failures"""
    
    def __init__(self, failure_threshold: int = 3, recovery_timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failure_count = 0
        self.last_failure_time = 0
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    
    def call(self, func: Callable, *args, **kwargs) -> Any:
        """Execute function with circuit breaker protection"""
        if self.state == "OPEN":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "HALF_OPEN"
                logger.info("Circuit breaker transitioning to HALF_OPEN")
            else:
                raise Exception("Circuit breaker is OPEN - operation blocked")
        
        try:
            result = func(*args, **kwargs)
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
                self.failure_count = 0
                logger.info("Circuit breaker reset to CLOSED")
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.failure_count >= self.failure_threshold:
                self.state = "OPEN"
                logger.error(f"Circuit breaker opened after {self.failure_count} failures")
            
            raise e

def safe_execute(func: Callable, *args, max_retries: int = 2, timeout: int = 30, **kwargs) -> Any:
    """Safely execute function with timeout and retry logic"""
    circuit_breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=30)
    
    for attempt in range(max_retries + 1):
        try:
            # Apply timeout protection
            timed_func = with_timeout(timeout)(func)
            return circuit_breaker.call(timed_func, *args, **kwargs)
        except TimeoutError:
            logger.warning(f"Attempt {attempt + 1} timed out for {func.__name__}")
            if attempt == max_retries:
                raise TimeoutError(f"Function {func.__name__} failed after {max_retries + 1} attempts")
        except Exception as e:
            logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {e}")
            if attempt == max_retries:
                raise e
            time.sleep(1)  # Brief delay before retry
    
    raise Exception(f"Function {func.__name__} failed after {max_retries + 1} attempts")

# Global timeout settings
POSE_DETECTION_TIMEOUT = 60  # 1 minute per video
LLM_ANALYSIS_TIMEOUT = 300   # 5 minutes for LLM
S3_OPERATION_TIMEOUT = 120   # 2 minutes for S3
VIDEO_PROCESSING_TIMEOUT = 180  # 3 minutes for video processing
