import functools
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union

from src.utils.logger import get_logger

T = TypeVar('T')
logger = get_logger(__name__)


class LockStatus(Enum):
    FREE = "free"
    ACQUIRED = "acquired"
    WAITING = "waiting"
    TIMEOUT = "timeout"


@dataclass
class LockInfo:
    lock_id: str
    resource_name: str
    owner_thread_id: int
    owner_thread_name: str
    acquired_at: datetime
    status: LockStatus
    wait_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class NamedLock:
    def __init__(self, name: str, timeout: float = 30.0):
        self.name = name
        self.timeout = timeout
        self._lock = threading.RLock()
        self._info: Optional[LockInfo] = None
        self._condition = threading.Condition(self._lock)
    
    def acquire(
        self,
        blocking: bool = True,
        timeout: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        actual_timeout = timeout if timeout is not None else self.timeout
        
        start_time = time.time()
        acquired = self._lock.acquire(blocking=blocking, timeout=actual_timeout)
        
        if acquired:
            current_thread = threading.current_thread()
            self._info = LockInfo(
                lock_id=str(uuid.uuid4()),
                resource_name=self.name,
                owner_thread_id=current_thread.ident,
                owner_thread_name=current_thread.name,
                acquired_at=datetime.now(),
                status=LockStatus.ACQUIRED,
                metadata=metadata or {}
            )
            logger.debug(f"Acquired lock: {self.name} by thread {current_thread.name}")
        else:
            logger.warning(f"Timeout acquiring lock: {self.name} after {actual_timeout}s")
        
        return acquired
    
    def release(self):
        if self._info:
            logger.debug(f"Releasing lock: {self.name}")
            self._info = None
        self._lock.release()
    
    def __enter__(self):
        self.acquire()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False
    
    def get_info(self) -> Optional[LockInfo]:
        return self._info


class LockManager:
    _instance: Optional['LockManager'] = None
    _global_lock = threading.RLock()
    
    def __new__(cls):
        with cls._global_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._locks: Dict[str, NamedLock] = {}
                cls._instance._lock_for_locks = threading.RLock()
            return cls._instance
    
    def get_lock(self, resource_name: str, timeout: float = 30.0) -> NamedLock:
        with self._lock_for_locks:
            if resource_name not in self._locks:
                self._locks[resource_name] = NamedLock(resource_name, timeout)
            return self._locks[resource_name]
    
    def get_user_lock(self, user_id: str, timeout: float = 30.0) -> NamedLock:
        return self.get_lock(f"user:{user_id}", timeout)
    
    def get_session_lock(self, session_id: str, timeout: float = 30.0) -> NamedLock:
        return self.get_lock(f"session:{session_id}", timeout)
    
    def get_model_lock(self, model_name: str, timeout: float = 60.0) -> NamedLock:
        return self.get_lock(f"model:{model_name}", timeout)
    
    def get_database_lock(self, timeout: float = 10.0) -> NamedLock:
        return self.get_lock("database", timeout)
    
    def get_all_lock_info(self) -> Dict[str, Optional[LockInfo]]:
        with self._lock_for_locks:
            return {name: lock.get_info() for name, lock in self._locks.items()}


def thread_safe(
    lock_name: Optional[str] = None,
    timeout: float = 30.0,
    fallback_return: Any = None
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            actual_lock_name = lock_name or f"function:{func.__name__}"
            
            lock_manager = LockManager()
            lock = lock_manager.get_lock(actual_lock_name, timeout)
            
            try:
                if not lock.acquire(timeout=timeout):
                    logger.error(
                        f"Timeout acquiring lock '{actual_lock_name}' for function '{func.__name__}'"
                    )
                    if fallback_return is not None:
                        return fallback_return
                    raise RuntimeError(f"Lock timeout: {actual_lock_name}")
                
                return func(*args, **kwargs)
                
            except Exception as e:
                logger.error(
                    f"Error in thread-safe function '{func.__name__}': {e}",
                    exc_info=True
                )
                raise
                
            finally:
                try:
                    lock.release()
                except:
                    pass
        
        return wrapper
    return decorator


def user_synchronized(
    user_id_arg: str = "user_id",
    timeout: float = 30.0
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            import inspect
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            user_id = bound_args.arguments.get(user_id_arg)
            if user_id is None:
                logger.warning(
                    f"User ID not found in arguments for '{func.__name__}', using global lock"
                )
                user_id = "global"
            
            lock_manager = LockManager()
            lock = lock_manager.get_user_lock(str(user_id), timeout)
            
            try:
                if not lock.acquire(timeout=timeout):
                    raise RuntimeError(f"User lock timeout for user: {user_id}")
                
                return func(*args, **kwargs)
                
            finally:
                try:
                    lock.release()
                except:
                    pass
        
        return wrapper
    return decorator


class SafeCounter:
    def __init__(self, initial_value: int = 0):
        self._value = initial_value
        self._lock = threading.Lock()
    
    def increment(self, amount: int = 1) -> int:
        with self._lock:
            self._value += amount
            return self._value
    
    def decrement(self, amount: int = 1) -> int:
        with self._lock:
            self._value -= amount
            return self._value
    
    def get(self) -> int:
        with self._lock:
            return self._value
    
    def set(self, value: int) -> int:
        with self._lock:
            self._value = value
            return self._value


class SafeDict:
    def __init__(self):
        self._data: Dict[Any, Any] = {}
        self._lock = threading.Lock()
    
    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)
    
    def set(self, key: Any, value: Any) -> Any:
        with self._lock:
            self._data[key] = value
            return value
    
    def pop(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            return self._data.pop(key, default)
    
    def keys(self) -> List[Any]:
        with self._lock:
            return list(self._data.keys())
    
    def values(self) -> List[Any]:
        with self._lock:
            return list(self._data.values())
    
    def items(self) -> List[tuple]:
        with self._lock:
            return list(self._data.items())
    
    def __getitem__(self, key: Any) -> Any:
        return self.get(key)
    
    def __setitem__(self, key: Any, value: Any):
        self.set(key, value)
    
    def __contains__(self, key: Any) -> bool:
        with self._lock:
            return key in self._data
    
    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class SafeSessionManager:
    def __init__(self):
        self._sessions: SafeDict = SafeDict()
        self._lock_manager = LockManager()
    
    def create_session(self, session_id: str, data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        lock = self._lock_manager.get_session_lock(session_id)
        
        with lock:
            session_data = {
                "session_id": session_id,
                "created_at": datetime.now().isoformat(),
                "data": data or {},
                "interactions": []
            }
            self._sessions[session_id] = session_data
            logger.debug(f"Created session: {session_id}")
            return session_data
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        lock = self._lock_manager.get_session_lock(session_id)
        
        with lock:
            return self._sessions.get(session_id)
    
    def update_session(self, session_id: str, updates: Dict[str, Any]) -> bool:
        lock = self._lock_manager.get_session_lock(session_id)
        
        with lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            
            if "data" in updates:
                session["data"].update(updates["data"])
            
            if "interaction" in updates:
                session["interactions"].append(updates["interaction"])
            
            session["updated_at"] = datetime.now().isoformat()
            return True
    
    def remove_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        lock = self._lock_manager.get_session_lock(session_id)
        
        with lock:
            session = self._sessions.pop(session_id, None)
            if session:
                logger.debug(f"Removed session: {session_id}")
            return session
    
    def get_all_sessions(self) -> List[Dict[str, Any]]:
        return self._sessions.values()


@contextmanager
def exception_guard(
    fallback_return: Any = None,
    log_level: str = "error",
    reraise: bool = False
):
    try:
        yield
    except Exception as e:
        msg = f"Exception caught in exception guard: {e}"
        
        if log_level.lower() == "error":
            logger.error(msg, exc_info=True)
        elif log_level.lower() == "warning":
            logger.warning(msg, exc_info=True)
        elif log_level.lower() == "debug":
            logger.debug(msg, exc_info=True)
        
        if reraise:
            raise


def safe_execute(
    func: Callable[..., T],
    *args,
    fallback_return: Any = None,
    **kwargs
) -> tuple[bool, Union[T, Any], Optional[Exception]]:
    try:
        result = func(*args, **kwargs)
        return (True, result, None)
    except Exception as e:
        logger.error(f"Safe execution failed: {e}", exc_info=True)
        return (False, fallback_return, e)


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
        name: str = "default"
    ):
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        
        self._failure_count = SafeCounter(0)
        self._last_failure_time: Optional[float] = None
        self._state = "closed"
        self._lock = threading.Lock()
    
    def can_execute(self) -> bool:
        with self._lock:
            if self._state == "open":
                if (self._last_failure_time and 
                    time.time() - self._last_failure_time > self.recovery_timeout):
                    self._state = "half_open"
                    logger.info(f"Circuit breaker '{self.name}' entering half-open state")
                    return True
                return False
            
            return True
    
    def record_success(self):
        with self._lock:
            if self._state == "half_open":
                self._state = "closed"
                self._failure_count.set(0)
                logger.info(f"Circuit breaker '{self.name}' closed after success")
            self._failure_count.set(0)
    
    def record_failure(self):
        with self._lock:
            count = self._failure_count.increment()
            self._last_failure_time = time.time()
            
            if self._state == "half_open":
                self._state = "open"
                logger.warning(f"Circuit breaker '{self.name}' opened after half-open failure")
            elif count >= self.failure_threshold and self._state == "closed":
                self._state = "open"
                logger.warning(
                    f"Circuit breaker '{self.name}' opened after {count} failures"
                )
    
    @property
    def state(self) -> str:
        with self._lock:
            return self._state


def circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 60.0,
    fallback_return: Any = None,
    name: Optional[str] = None
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    breakers: Dict[str, CircuitBreaker] = {}
    breaker_lock = threading.Lock()
    
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        breaker_name = name or f"breaker:{func.__name__}"
        
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            with breaker_lock:
                if breaker_name not in breakers:
                    breakers[breaker_name] = CircuitBreaker(
                        failure_threshold=failure_threshold,
                        recovery_timeout=recovery_timeout,
                        name=breaker_name
                    )
                breaker = breakers[breaker_name]
            
            if not breaker.can_execute():
                logger.warning(
                    f"Circuit breaker '{breaker_name}' is open, returning fallback"
                )
                return fallback_return
            
            try:
                result = func(*args, **kwargs)
                breaker.record_success()
                return result
                
            except Exception as e:
                breaker.record_failure()
                logger.error(
                    f"Function '{func.__name__}' failed (breaker state: {breaker.state}): {e}",
                    exc_info=True
                )
                raise
        
        return wrapper
    return decorator


SessionLockManager = LockManager


class GracefulDegradation:
    def __init__(self):
        self._fallback_functions: Dict[str, Callable] = {}
        self._degradation_state: Dict[str, bool] = {}
        self._lock = threading.Lock()
    
    def register_fallback(self, operation_name: str, fallback_func: Callable):
        with self._lock:
            self._fallback_functions[operation_name] = fallback_func
            self._degradation_state[operation_name] = False
    
    def is_degraded(self, operation_name: str) -> bool:
        with self._lock:
            return self._degradation_state.get(operation_name, False)
    
    def set_degraded(self, operation_name: str, degraded: bool = True):
        with self._lock:
            self._degradation_state[operation_name] = degraded
            if degraded:
                logger.warning(f"Operation '{operation_name}' is now in degraded mode")
            else:
                logger.info(f"Operation '{operation_name}' is now in normal mode")
    
    def execute(
        self,
        operation_name: str,
        primary_func: Callable[..., T],
        *args,
        **kwargs
    ) -> Tuple[bool, Union[T, Any]]:
        with self._lock:
            is_degraded = self._degradation_state.get(operation_name, False)
            fallback_func = self._fallback_functions.get(operation_name)
        
        if is_degraded and fallback_func:
            logger.warning(f"Using fallback for '{operation_name}' due to degradation")
            try:
                result = fallback_func(*args, **kwargs)
                return (True, result)
            except Exception as e:
                logger.error(f"Fallback for '{operation_name}' failed: {e}")
                return (False, None)
        
        try:
            result = primary_func(*args, **kwargs)
            return (True, result)
        except Exception as e:
            logger.error(f"Primary operation '{operation_name}' failed: {e}")
            if fallback_func:
                logger.warning(f"Falling back to alternative for '{operation_name}'")
                try:
                    result = fallback_func(*args, **kwargs)
                    return (True, result)
                except Exception as e2:
                    logger.error(f"Fallback also failed: {e2}")
            return (False, None)


def with_exception_handler(
    default_return: Any = None,
    log_level: str = "error",
    reraise: bool = False
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                msg = f"Exception in '{func.__name__}': {e}"
                
                if log_level.lower() == "error":
                    logger.error(msg, exc_info=True)
                elif log_level.lower() == "warning":
                    logger.warning(msg, exc_info=True)
                elif log_level.lower() == "debug":
                    logger.debug(msg, exc_info=True)
                
                if reraise:
                    raise
                
                return default_return
        
        return wrapper
    return decorator
