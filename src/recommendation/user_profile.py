import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np

from src.utils.config_loader import get_config
from src.utils.database import DatabaseManager
from src.utils.logger import get_logger
from src.utils.thread_safe import (
    CircuitBreaker,
    GracefulDegradation,
    SessionLockManager,
    with_exception_handler,
)


@dataclass
class UserProfile:
    user_id: str
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    total_interactions: int = 0
    emotion_preference: Dict[str, Any] = field(default_factory=dict)
    need_preference: Dict[str, Any] = field(default_factory=dict)
    content_type_preference: Dict[str, Any] = field(default_factory=dict)
    latent_factors: Optional[List[float]] = None
    long_term_memory: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'UserProfile':
        return cls(
            user_id=data.get('user_id', ''),
            created_at=datetime.fromisoformat(data['created_at']) if data.get('created_at') else None,
            updated_at=datetime.fromisoformat(data['updated_at']) if data.get('updated_at') else None,
            total_interactions=data.get('total_interactions', 0),
            emotion_preference=data.get('emotion_preference', {}),
            need_preference=data.get('need_preference', {}),
            content_type_preference=data.get('content_type_preference', {}),
            latent_factors=data.get('latent_factors'),
            long_term_memory=data.get('long_term_memory', {}),
            metadata=data.get('metadata', {})
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'user_id': self.user_id,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'total_interactions': self.total_interactions,
            'emotion_preference': self.emotion_preference,
            'need_preference': self.need_preference,
            'content_type_preference': self.content_type_preference,
            'latent_factors': self.latent_factors,
            'long_term_memory': self.long_term_memory,
            'metadata': self.metadata
        }


class UserProfileManager:
    def __init__(
        self,
        profiles_path: Optional[str] = None,
        latent_factors: int = 50,
        db_manager: Optional[DatabaseManager] = None
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.latent_factors = latent_factors or self.config.recommendation.latent_factors
        
        self.db = db_manager or DatabaseManager()
        self.lock_manager = SessionLockManager()
        self.degradation = GracefulDegradation()
        
        self._memory_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_lock = threading.Lock()
        self._cache_ttl = 300
        
        self._initialized = False
        self._initialize()
    
    def _initialize(self):
        self._initialized = True
        self.logger.info("Database-backed UserProfileManager initialized")
    
    def _get_cached_profile(self, user_id: str) -> Optional[Dict]:
        with self._cache_lock:
            if user_id in self._memory_cache:
                cached = self._memory_cache[user_id]
                now = datetime.now().timestamp()
                if now - cached.get("cached_at", 0) < self._cache_ttl:
                    return cached.get("data")
                else:
                    del self._memory_cache[user_id]
        return None
    
    def _cache_profile(self, user_id: str, data: Dict):
        with self._cache_lock:
            self._memory_cache[user_id] = {
                "data": data,
                "cached_at": datetime.now().timestamp()
            }
    
    def _invalidate_cache(self, user_id: str):
        with self._cache_lock:
            if user_id in self._memory_cache:
                del self._memory_cache[user_id]
    
    @with_exception_handler(default_return=None)
    def get_or_create_profile(self, user_id: str) -> Dict[str, Any]:
        with self.lock_manager.user_lock(user_id):
            cached = self._get_cached_profile(user_id)
            if cached:
                return cached
            
            try:
                self.db.get_or_create_user(user_id)
                
                latent_data = self.db.load_latent_factors("user", user_id)
                if latent_data is None:
                    factors = np.random.randn(self.latent_factors).tolist()
                    self.db.save_latent_factors("user", user_id, factors)
                else:
                    factors = latent_data["factors"]
                
                profile_summary = self.db.get_user_profile_summary(user_id)
                
                result = {
                    "user_id": user_id,
                    "latent_factors": factors,
                    **profile_summary
                }
                
                self._cache_profile(user_id, result)
                return result
                
            except Exception as e:
                self.logger.error(f"Failed to get or create profile: {e}")
                raise
    
    @with_exception_handler(default_return=None)
    def update_emotion_history(self, user_id: str, emotion_data: Dict[str, Any], session_id: Optional[str] = None):
        with self.lock_manager.user_lock(user_id):
            try:
                self.db.record_emotion(user_id, session_id or "", emotion_data)
                self.db.update_user_activity(user_id)
                self._invalidate_cache(user_id)
                
                self.logger.debug(f"Updated emotion history for user {user_id}: {emotion_data.get('emotion', 'unknown')}")
                
            except Exception as e:
                self.logger.error(f"Failed to update emotion history: {e}")
                raise
    
    @with_exception_handler(default_return=None)
    def update_need_history(self, user_id: str, need_data: Dict[str, Any], session_id: Optional[str] = None):
        with self.lock_manager.user_lock(user_id):
            try:
                self.db.record_need(user_id, session_id or "", need_data)
                self.db.update_user_activity(user_id)
                self._invalidate_cache(user_id)
                
                self.logger.debug(f"Updated need history for user {user_id}: {need_data.get('dominant_need', 'unknown')}")
                
            except Exception as e:
                self.logger.error(f"Failed to update need history: {e}")
                raise
    
    @with_exception_handler(default_return=None)
    def update_state_history(self, user_id: str, state_data: Dict[str, Any], session_id: Optional[str] = None):
        with self.lock_manager.user_lock(user_id):
            try:
                self.db.update_user_activity(user_id)
                self.logger.debug(f"Updated state history for user {user_id}")
                
            except Exception as e:
                self.logger.error(f"Failed to update state history: {e}")
                raise
    
    @with_exception_handler(default_return=None)
    def record_content_interaction(
        self,
        user_id: str,
        content_id: str,
        content_type: str,
        interaction_type: str,
        duration_seconds: Optional[int] = None,
        rating: Optional[float] = None,
        session_id: Optional[str] = None
    ):
        with self.lock_manager.user_lock(user_id):
            try:
                self.db.record_content_interaction(
                    user_id=user_id,
                    content_id=content_id,
                    content_type=content_type,
                    interaction_type=interaction_type,
                    session_id=session_id,
                    duration_seconds=duration_seconds,
                    rating=rating
                )
                
                self.db.update_user_activity(user_id)
                self._invalidate_cache(user_id)
                
                self.logger.debug(
                    f"Recorded {interaction_type} interaction for user {user_id} with content {content_id}"
                )
                
            except Exception as e:
                self.logger.error(f"Failed to record content interaction: {e}")
                raise
    
    @with_exception_handler(default_return=None)
    def update_latent_factors(self, user_id: str, new_factors: List[float]):
        with self.lock_manager.user_lock(user_id):
            try:
                self.db.save_latent_factors("user", user_id, new_factors)
                self._invalidate_cache(user_id)
                
            except Exception as e:
                self.logger.error(f"Failed to update latent factors: {e}")
                raise
    
    @with_exception_handler(default_return={})
    def get_preference_summary(self, user_id: str) -> Dict[str, Any]:
        try:
            profile = self.get_or_create_profile(user_id)
            if not profile:
                return self._get_default_preference_summary(user_id)
            
            emotion_prefs = self.db.get_user_preferences(user_id, "emotion")
            need_prefs = self.db.get_user_preferences(user_id, "need")
            content_prefs = self.db.get_user_preferences(user_id, "content_type")
            
            recent_emotions = self.db.get_emotion_history(user_id, days=7, limit=20)
            
            dominant_emotion = max(emotion_prefs, key=emotion_prefs.get) if emotion_prefs else "neutral"
            dominant_need = max(need_prefs, key=need_prefs.get) if need_prefs else "understanding"
            preferred_content = max(content_prefs, key=content_prefs.get) if content_prefs else "psychological_guidance"
            
            return {
                "user_id": user_id,
                "total_interactions": profile.get("total_interactions", 0),
                "dominant_emotion": dominant_emotion,
                "emotion_confidence": emotion_prefs.get(dominant_emotion, 0.5),
                "emotion_preferences": emotion_prefs,
                "dominant_need": dominant_need,
                "need_confidence": need_prefs.get(dominant_need, 0.5),
                "need_preferences": need_prefs,
                "preferred_content_type": preferred_content,
                "content_type_confidence": content_prefs.get(preferred_content, 0.5),
                "content_preferences": content_prefs,
                "recent_interactions_count": len(recent_emotions),
                "last_active": profile.get("last_active"),
                "long_term_memory": self._calculate_long_term_memory(user_id)
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get preference summary: {e}")
            return self._get_default_preference_summary(user_id)
    
    def _get_default_preference_summary(self, user_id: str) -> Dict[str, Any]:
        return {
            "user_id": user_id,
            "total_interactions": 0,
            "dominant_emotion": "neutral",
            "emotion_confidence": 0.5,
            "emotion_preferences": {},
            "dominant_need": "understanding",
            "need_confidence": 0.5,
            "need_preferences": {},
            "preferred_content_type": "psychological_guidance",
            "content_type_confidence": 0.5,
            "content_preferences": {},
            "recent_interactions_count": 0,
            "last_active": None,
            "long_term_memory": {}
        }
    
    def _calculate_long_term_memory(self, user_id: str) -> Dict[str, Any]:
        try:
            all_emotions = self.db.get_emotion_history(user_id, days=365, limit=1000)
            
            if not all_emotions:
                return {}
            
            emotion_counts: Dict[str, int] = {}
            emotion_intensity: Dict[str, float] = {}
            
            now = datetime.now()
            
            for emotion_record in all_emotions:
                emotion = emotion_record.get("emotion", "neutral")
                confidence = emotion_record.get("confidence", 0.5)
                
                created_at_str = emotion_record.get("created_at", "")
                try:
                    created_at = datetime.fromisoformat(created_at_str.replace('Z', '+00:00'))
                    days_ago = (now - created_at).days
                    time_decay = max(0.1, 1.0 - (days_ago / 90.0))
                except:
                    time_decay = 0.5
                
                if emotion not in emotion_counts:
                    emotion_counts[emotion] = 0
                    emotion_intensity[emotion] = 0.0
                
                emotion_counts[emotion] += 1
                emotion_intensity[emotion] += confidence * time_decay
            
            total_count = sum(emotion_counts.values())
            if total_count > 0:
                for emotion in emotion_intensity:
                    emotion_intensity[emotion] /= emotion_counts[emotion]
            
            return {
                "emotion_frequency": emotion_counts,
                "emotion_intensity": emotion_intensity,
                "total_historical_interactions": total_count,
                "dominant_historical_emotion": (
                    max(emotion_intensity, key=emotion_intensity.get) if emotion_intensity else "neutral"
                )
            }
            
        except Exception as e:
            self.logger.error(f"Failed to calculate long term memory: {e}")
            return {}
    
    @with_exception_handler(default_return=np.array([]))
    def get_user_latent_vector(self, user_id: str) -> np.ndarray:
        try:
            profile = self.get_or_create_profile(user_id)
            if profile and "latent_factors" in profile:
                return np.array(profile["latent_factors"])
            
            latent_data = self.db.load_latent_factors("user", user_id)
            if latent_data:
                factors = latent_data["factors"]
                return np.array(factors)
            
            factors = np.random.randn(self.latent_factors).tolist()
            self.db.save_latent_factors("user", user_id, factors)
            return np.array(factors)
            
        except Exception as e:
            self.logger.error(f"Failed to get user latent vector: {e}")
            return np.random.randn(self.latent_factors)
    
    @with_exception_handler(default_return=None)
    def clear_old_history(self, user_id: str, keep_days: int = 30):
        with self.lock_manager.user_lock(user_id):
            try:
                self.db.cleanup_old_data(keep_days)
                self._invalidate_cache(user_id)
                
                self.logger.info(f"Cleared old history for user {user_id}, keeping last {keep_days} days")
                
            except Exception as e:
                self.logger.error(f"Failed to clear old history: {e}")
    
    @with_exception_handler(default_return=False)
    def secure_delete_user(self, user_id: str) -> bool:
        with self.lock_manager.user_lock(user_id):
            try:
                self._invalidate_cache(user_id)
                return self.db.secure_delete_user(user_id)
                
            except Exception as e:
                self.logger.error(f"Failed to secure delete user: {e}")
                return False
    
    def get_emotion_trend(self, user_id: str, days: int = 30) -> Dict[str, Any]:
        try:
            emotions = self.db.get_emotion_history(user_id, days=days, limit=500)
            
            if not emotions:
                return {"trend": "stable", "changes": []}
            
            daily_emotions: Dict[str, Dict[str, float]] = {}
            
            for emotion_record in emotions:
                created_at_str = emotion_record.get("created_at", "")
                try:
                    date_key = created_at_str[:10]
                except:
                    continue
                
                emotion = emotion_record.get("emotion", "neutral")
                confidence = emotion_record.get("confidence", 0.5)
                
                if date_key not in daily_emotions:
                    daily_emotions[date_key] = {}
                
                if emotion not in daily_emotions[date_key]:
                    daily_emotions[date_key][emotion] = 0.0
                
                daily_emotions[date_key][emotion] += confidence
            
            sorted_dates = sorted(daily_emotions.keys())
            
            if len(sorted_dates) < 2:
                return {"trend": "insufficient_data", "daily_emotions": daily_emotions}
            
            first_day = daily_emotions[sorted_dates[0]]
            last_day = daily_emotions[sorted_dates[-1]]
            
            changes = []
            for emotion in set(list(first_day.keys()) + list(last_day.keys())):
                first_val = first_day.get(emotion, 0)
                last_val = last_day.get(emotion, 0)
                if first_val > 0:
                    change_pct = (last_val - first_val) / first_val * 100
                else:
                    change_pct = 100 if last_val > 0 else 0
                
                changes.append({
                    "emotion": emotion,
                    "change_percent": round(change_pct, 2),
                    "start_value": round(first_val, 4),
                    "end_value": round(last_val, 4)
                })
            
            negative_emotions = ["sadness", "anger", "fear", "anxious", "depressed", "frustrated"]
            positive_emotions = ["joy", "hopeful", "calm", "neutral"]
            
            neg_start = sum(first_day.get(e, 0) for e in negative_emotions)
            neg_end = sum(last_day.get(e, 0) for e in negative_emotions)
            pos_start = sum(first_day.get(e, 0) for e in positive_emotions)
            pos_end = sum(last_day.get(e, 0) for e in positive_emotions)
            
            if neg_end < neg_start and pos_end > pos_start:
                trend = "improving"
            elif neg_end > neg_start and pos_end < pos_start:
                trend = "declining"
            else:
                trend = "stable"
            
            return {
                "trend": trend,
                "daily_emotions": daily_emotions,
                "emotion_changes": changes,
                "period_days": days,
                "negative_trend": "decreasing" if neg_end < neg_start else "increasing" if neg_end > neg_start else "stable",
                "positive_trend": "increasing" if pos_end > pos_start else "decreasing" if pos_end < pos_start else "stable"
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get emotion trend: {e}")
            return {"trend": "error", "error": str(e)}


class SessionManager:
    def __init__(self, db_manager: Optional[DatabaseManager] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.db = db_manager or DatabaseManager()
        self.lock_manager = SessionLockManager()
        
        self._active_sessions: Dict[str, Dict[str, Any]] = {}
        self._session_lock = threading.Lock()
    
    @with_exception_handler(default_return="")
    def create_session(self, user_id: str, context_data: Optional[Dict] = None) -> str:
        import uuid
        
        session_id = str(uuid.uuid4())
        
        with self.lock_manager.session_lock(session_id):
            try:
                self.db.create_session(session_id, user_id, context_data)
                
                with self._session_lock:
                    self._active_sessions[session_id] = {
                        "user_id": user_id,
                        "created_at": datetime.now().isoformat(),
                        "context_data": context_data or {},
                        "interaction_count": 0
                    }
                
                self.logger.info(f"Created session {session_id} for user {user_id}")
                return session_id
                
            except Exception as e:
                self.logger.error(f"Failed to create session: {e}")
                raise
    
    @with_exception_handler(default_return=None)
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._session_lock:
            if session_id in self._active_sessions:
                return self._active_sessions[session_id]
        
        try:
            session_row = self.db.get_session(session_id)
            if session_row:
                session_data = dict(session_row)
                return session_data
        except Exception as e:
            self.logger.error(f"Failed to get session from database: {e}")
        
        return None
    
    @with_exception_handler(default_return=None)
    def update_session_activity(self, session_id: str):
        with self.lock_manager.session_lock(session_id):
            try:
                self.db.update_session_activity(session_id)
                
                with self._session_lock:
                    if session_id in self._active_sessions:
                        self._active_sessions[session_id]["interaction_count"] += 1
                    
            except Exception as e:
                self.logger.error(f"Failed to update session activity: {e}")
    
    @with_exception_handler(default_return=None)
    def end_session(self, session_id: str):
        with self.lock_manager.session_lock(session_id):
            try:
                self.db.end_session(session_id)
                
                with self._session_lock:
                    if session_id in self._active_sessions:
                        del self._active_sessions[session_id]
                
                self.logger.info(f"Ended session {session_id}")
                
            except Exception as e:
                self.logger.error(f"Failed to end session: {e}")
    
    @with_exception_handler(default_return=0)
    def cleanup_inactive_sessions(self, inactive_hours: int = 24) -> int:
        try:
            import time
            
            cutoff = time.time() - (inactive_hours * 3600)
            cleaned_count = 0
            
            with self._session_lock:
                sessions_to_clean = []
                for session_id, session_data in self._active_sessions.items():
                    try:
                        created_at = datetime.fromisoformat(session_data.get("created_at", ""))
                        if created_at.timestamp() < cutoff:
                            sessions_to_clean.append(session_id)
                    except:
                        continue
                
                for session_id in sessions_to_clean:
                    del self._active_sessions[session_id]
                    self.db.end_session(session_id)
                    cleaned_count += 1
            
            self.logger.info(f"Cleaned up {cleaned_count} inactive sessions")
            return cleaned_count
            
        except Exception as e:
            self.logger.error(f"Failed to cleanup inactive sessions: {e}")
            return 0
    
    def get_active_sessions_count(self) -> int:
        with self._session_lock:
            return len(self._active_sessions)
