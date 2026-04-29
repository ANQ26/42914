import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, Field

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class UserProfile(BaseModel):
    user_id: str
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    
    emotion_history: List[Dict[str, Any]] = Field(default_factory=list)
    need_history: List[Dict[str, Any]] = Field(default_factory=list)
    state_history: List[Dict[str, Any]] = Field(default_factory=list)
    
    content_interactions: List[Dict[str, Any]] = Field(default_factory=list)
    
    preference_embedding: Optional[List[float]] = None
    emotion_preference: Dict[str, float] = Field(default_factory=dict)
    need_preference: Dict[str, float] = Field(default_factory=dict)
    content_type_preference: Dict[str, float] = Field(default_factory=dict)
    
    latent_factors: Optional[List[float]] = None
    
    total_interactions: int = 0
    average_session_duration: float = 0.0
    
    class Config:
        arbitrary_types_allowed = True


class UserProfileManager:
    def __init__(self, profiles_path: Optional[str] = None, latent_factors: int = 50):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.profiles_path = profiles_path or "data/user_profiles.json"
        self.latent_factors = latent_factors or self.config.recommendation.latent_factors
        
        self.profiles: Dict[str, UserProfile] = {}
        self._initialized = False
        
        self.load_profiles()
    
    def load_profiles(self) -> bool:
        try:
            if os.path.exists(self.profiles_path):
                self.logger.info(f"Loading user profiles from {self.profiles_path}")
                with open(self.profiles_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for profile_data in data.get("profiles", []):
                    profile = UserProfile(**profile_data)
                    self.profiles[profile.user_id] = profile
                
                self._initialized = True
                self.logger.info(f"Loaded {len(self.profiles)} user profiles")
            else:
                self.logger.warning(f"User profiles file not found at {self.profiles_path}, initializing empty")
                self._initialized = True
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load user profiles: {e}")
            self._initialized = True
            return False
    
    def save_profiles(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self.profiles_path), exist_ok=True)
            
            data = {
                "last_updated": datetime.now().isoformat(),
                "profiles": [p.dict() for p in self.profiles.values()]
            }
            
            with open(self.profiles_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            
            self.logger.info(f"User profiles saved to {self.profiles_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save user profiles: {e}")
            return False
    
    def get_or_create_profile(self, user_id: str) -> UserProfile:
        if user_id in self.profiles:
            return self.profiles[user_id]
        
        profile = UserProfile(
            user_id=user_id,
            latent_factors=np.random.randn(self.latent_factors).tolist()
        )
        
        self.profiles[user_id] = profile
        self.save_profiles()
        
        self.logger.info(f"Created new user profile for user_id: {user_id}")
        return profile
    
    def update_emotion_history(self, user_id: str, emotion_data: Dict[str, Any]):
        profile = self.get_or_create_profile(user_id)
        
        history_entry = {
            "timestamp": datetime.now().isoformat(),
            **emotion_data
        }
        
        profile.emotion_history.append(history_entry)
        
        emotion = emotion_data.get("emotion", "neutral")
        confidence = emotion_data.get("confidence", 0.5)
        
        if emotion not in profile.emotion_preference:
            profile.emotion_preference[emotion] = 0.0
        
        profile.emotion_preference[emotion] = (
            profile.emotion_preference[emotion] * 0.8 + confidence * 0.2
        )
        
        profile.updated_at = datetime.now()
        self.save_profiles()
        
        self.logger.debug(f"Updated emotion history for user {user_id}: {emotion}")
    
    def update_need_history(self, user_id: str, need_data: Dict[str, Any]):
        profile = self.get_or_create_profile(user_id)
        
        history_entry = {
            "timestamp": datetime.now().isoformat(),
            **need_data
        }
        
        profile.need_history.append(history_entry)
        
        need = need_data.get("dominant_need", "understanding")
        confidence = need_data.get("confidence", 0.5)
        
        if need not in profile.need_preference:
            profile.need_preference[need] = 0.0
        
        profile.need_preference[need] = (
            profile.need_preference[need] * 0.8 + confidence * 0.2
        )
        
        profile.updated_at = datetime.now()
        self.save_profiles()
        
        self.logger.debug(f"Updated need history for user {user_id}: {need}")
    
    def update_state_history(self, user_id: str, state_data: Dict[str, Any]):
        profile = self.get_or_create_profile(user_id)
        
        history_entry = {
            "timestamp": datetime.now().isoformat(),
            **state_data
        }
        
        profile.state_history.append(history_entry)
        profile.updated_at = datetime.now()
        self.save_profiles()
        
        self.logger.debug(f"Updated state history for user {user_id}")
    
    def record_content_interaction(
        self,
        user_id: str,
        content_id: str,
        content_type: str,
        interaction_type: str,
        duration_seconds: Optional[int] = None,
        rating: Optional[float] = None
    ):
        profile = self.get_or_create_profile(user_id)
        
        interaction = {
            "timestamp": datetime.now().isoformat(),
            "content_id": content_id,
            "content_type": content_type,
            "interaction_type": interaction_type,
            "duration_seconds": duration_seconds,
            "rating": rating
        }
        
        profile.content_interactions.append(interaction)
        profile.total_interactions += 1
        
        if content_type not in profile.content_type_preference:
            profile.content_type_preference[content_type] = 0.0
        
        weight = 1.0
        if interaction_type == "view":
            weight = 0.5
        elif interaction_type == "like":
            weight = 1.0
        elif interaction_type == "complete":
            weight = 1.5
        elif rating and rating >= 4.0:
            weight = 2.0
        
        profile.content_type_preference[content_type] = (
            profile.content_type_preference[content_type] * 0.9 + weight * 0.1
        )
        
        profile.updated_at = datetime.now()
        self.save_profiles()
        
        self.logger.debug(f"Recorded {interaction_type} interaction for user {user_id} with content {content_id}")
    
    def update_latent_factors(self, user_id: str, new_factors: List[float]):
        profile = self.get_or_create_profile(user_id)
        profile.latent_factors = new_factors
        profile.updated_at = datetime.now()
        self.save_profiles()
    
    def get_preference_summary(self, user_id: str) -> Dict[str, Any]:
        profile = self.get_or_create_profile(user_id)
        
        recent_emotions = profile.emotion_history[-10:] if len(profile.emotion_history) > 0 else []
        recent_needs = profile.need_history[-10:] if len(profile.need_history) > 0 else []
        
        dominant_emotion = max(
            profile.emotion_preference.items(),
            key=lambda x: x[1],
            default=("neutral", 0.5)
        )
        
        dominant_need = max(
            profile.need_preference.items(),
            key=lambda x: x[1],
            default=("understanding", 0.5)
        )
        
        preferred_content_type = max(
            profile.content_type_preference.items(),
            key=lambda x: x[1],
            default=("psychological_guidance", 0.5)
        )
        
        return {
            "user_id": user_id,
            "total_interactions": profile.total_interactions,
            "dominant_emotion": dominant_emotion[0],
            "emotion_confidence": dominant_emotion[1],
            "dominant_need": dominant_need[0],
            "need_confidence": dominant_need[1],
            "preferred_content_type": preferred_content_type[0],
            "content_type_confidence": preferred_content_type[1],
            "recent_interactions_count": len(recent_emotions),
            "last_active": profile.updated_at.isoformat() if profile.updated_at else None
        }
    
    def get_user_latent_vector(self, user_id: str) -> np.ndarray:
        profile = self.get_or_create_profile(user_id)
        
        if profile.latent_factors is None:
            profile.latent_factors = np.random.randn(self.latent_factors).tolist()
            self.save_profiles()
        
        return np.array(profile.latent_factors)
    
    def clear_old_history(self, user_id: str, keep_days: int = 30):
        profile = self.get_or_create_profile(user_id)
        
        cutoff_time = datetime.now().timestamp() - (keep_days * 24 * 60 * 60)
        
        def is_recent(entry):
            try:
                ts = datetime.fromisoformat(entry.get("timestamp", "")).timestamp()
                return ts > cutoff_time
            except:
                return True
        
        profile.emotion_history = [h for h in profile.emotion_history if is_recent(h)]
        profile.need_history = [h for h in profile.need_history if is_recent(h)]
        profile.state_history = [h for h in profile.state_history if is_recent(h)]
        profile.content_interactions = [h for h in profile.content_interactions if is_recent(h)]
        
        profile.updated_at = datetime.now()
        self.save_profiles()
        
        self.logger.info(f"Cleared old history for user {user_id}, keeping last {keep_days} days")
