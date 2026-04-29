from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.config_loader import get_config
from src.utils.logger import get_logger

from .content_library import ContentItem, ContentLibrary, ContentType, EmotionTag
from .latent_factor_model import LatentFactorModel
from .user_profile import UserProfile, UserProfileManager


class RecommendationEngine:
    def __init__(
        self,
        content_library: Optional[ContentLibrary] = None,
        user_profile_manager: Optional[UserProfileManager] = None,
        latent_model: Optional[LatentFactorModel] = None
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.content_library = content_library or ContentLibrary()
        self.user_profile_manager = user_profile_manager or UserProfileManager()
        self.latent_model = latent_model or LatentFactorModel(
            n_factors=self.config.recommendation.latent_factors
        )
        
        self.top_k = self.config.recommendation.top_k
        self.personalization_weight = self.config.recommendation.personalization_weight
        self.diversity_weight = self.config.recommendation.diversity_weight
        
        self._initialized = False
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        try:
            self.logger.info("Initializing recommendation engine...")
            
            all_contents = self.content_library.get_all_contents()
            for content in all_contents:
                if content.id not in self.latent_model.item_factors:
                    self.latent_model._get_or_create_item_factor(content.id)
            
            self._initialized = True
            self.logger.info("Recommendation engine initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize recommendation engine: {e}")
            return False
    
    def _calculate_emotion_match_score(
        self,
        content: ContentItem,
        user_emotion: str,
        emotion_confidence: float
    ) -> float:
        if not content.emotion_tags:
            return 0.5
        
        emotion_tag_map = {
            "joy": EmotionTag.JOY,
            "sadness": EmotionTag.SADNESS,
            "anger": EmotionTag.ANGER,
            "fear": EmotionTag.FEAR,
            "surprise": EmotionTag.SURPRISE,
            "disgust": EmotionTag.DISGUST,
            "neutral": EmotionTag.NEUTRAL,
            "anxious": EmotionTag.ANXIOUS,
            "depressed": EmotionTag.DEPRESSED,
            "calm": EmotionTag.CALM,
            "confused": EmotionTag.CONFUSED,
            "hopeful": EmotionTag.HOPEFUL,
            "frustrated": EmotionTag.FRUSTRATED
        }
        
        target_emotion = emotion_tag_map.get(user_emotion, EmotionTag.NEUTRAL)
        
        complementary_emotions = {
            EmotionTag.SADNESS: [EmotionTag.HOPEFUL, EmotionTag.CALM],
            EmotionTag.ANGER: [EmotionTag.CALM, EmotionTag.NEUTRAL],
            EmotionTag.FEAR: [EmotionTag.CALM, EmotionTag.COMFORT],
            EmotionTag.ANXIOUS: [EmotionTag.CALM, EmotionTag.RELAXED],
            EmotionTag.DEPRESSED: [EmotionTag.HOPEFUL, EmotionTag.ENCOURAGING],
            EmotionTag.FRUSTRATED: [EmotionTag.CALM, EmotionTag.SUPPORTIVE]
        }
        
        if target_emotion in complementary_emotions:
            for comp_emotion in complementary_emotions[target_emotion]:
                if comp_emotion in content.emotion_tags:
                    return 0.8 * emotion_confidence + 0.2
        
        if target_emotion in content.emotion_tags:
            return 0.6 * emotion_confidence + 0.3
        
        return 0.3
    
    def _calculate_need_match_score(
        self,
        content: ContentItem,
        user_need: str,
        need_confidence: float
    ) -> float:
        if not content.need_tags:
            return 0.5
        
        if user_need in content.need_tags:
            return 0.8 * need_confidence + 0.2
        
        need_similarity = {
            "validation": ["comfort", "support"],
            "support": ["validation", "comfort"],
            "understanding": ["guidance", "validation"],
            "guidance": ["understanding", "support"],
            "comfort": ["validation", "encouragement"],
            "encouragement": ["comfort", "support"]
        }
        
        similar_needs = need_similarity.get(user_need, [])
        for similar_need in similar_needs:
            if similar_need in content.need_tags:
                return 0.5 * need_confidence + 0.3
        
        return 0.3
    
    def _calculate_content_type_preference_score(
        self,
        content: ContentItem,
        content_type_preference: Dict[str, float]
    ) -> float:
        content_type = content.content_type
        
        if not content_type_preference:
            return 0.5
        
        max_preference = max(content_type_preference.values()) if content_type_preference else 0.5
        
        if content_type in content_type_preference:
            return content_type_preference[content_type] / max_preference if max_preference > 0 else 0.5
        
        return 0.3
    
    def _calculate_popularity_score(self, content: ContentItem) -> float:
        all_contents = self.content_library.get_all_contents()
        if not all_contents:
            return 0.5
        
        max_views = max(c.view_count for c in all_contents) if all_contents else 1
        max_likes = max(c.like_count for c in all_contents) if all_contents else 1
        
        view_score = content.view_count / max_views if max_views > 0 else 0.5
        like_score = content.like_count / max_likes if max_likes > 0 else 0.5
        rating_score = content.average_rating / 5.0
        
        return (view_score * 0.3 + like_score * 0.3 + rating_score * 0.4)
    
    def _calculate_diversity_penalty(
        self,
        content: ContentItem,
        selected_contents: List[ContentItem]
    ) -> float:
        if not selected_contents:
            return 0.0
        
        same_type_count = sum(
            1 for c in selected_contents if c.content_type == content.content_type
        )
        
        same_emotion_count = 0
        for c in selected_contents:
            common_emotions = set(c.emotion_tags) & set(content.emotion_tags)
            if common_emotions:
                same_emotion_count += 1
        
        type_penalty = same_type_count / len(selected_contents) * 0.3
        emotion_penalty = same_emotion_count / len(selected_contents) * 0.2
        
        return type_penalty + emotion_penalty
    
    def recommend_for_user(
        self,
        user_id: str,
        semantic_analysis: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        include_scores: bool = False
    ) -> List[Dict[str, Any]]:
        if not self._initialized:
            self.initialize()
        
        top_k = top_k or self.top_k
        profile = self.user_profile_manager.get_or_create_profile(user_id)
        
        preference_summary = self.user_profile_manager.get_preference_summary(user_id)
        
        user_emotion = preference_summary.get("dominant_emotion", "neutral")
        emotion_confidence = preference_summary.get("emotion_confidence", 0.5)
        user_need = preference_summary.get("dominant_need", "understanding")
        need_confidence = preference_summary.get("need_confidence", 0.5)
        
        if semantic_analysis:
            summary = semantic_analysis.get("comprehensive_summary", {})
            user_emotion = summary.get("dominant_emotion", user_emotion)
            emotion_confidence = summary.get("emotion_confidence", emotion_confidence)
            user_need = summary.get("dominant_need", user_need)
            need_confidence = summary.get("need_confidence", need_confidence)
            
            if summary.get("requires_urgent_attention"):
                self.logger.warning(f"User {user_id} shows signs requiring urgent attention")
        
        all_contents = self.content_library.get_all_contents()
        
        seen_content_ids = [
            interaction.get("content_id")
            for interaction in profile.content_interactions
        ]
        
        candidates = [c for c in all_contents if c.id not in seen_content_ids[-20:]]
        
        if not candidates:
            candidates = all_contents
        
        scored_candidates = []
        for content in candidates:
            emotion_score = self._calculate_emotion_match_score(
                content, user_emotion, emotion_confidence
            )
            
            need_score = self._calculate_need_match_score(
                content, user_need, need_confidence
            )
            
            type_score = self._calculate_content_type_preference_score(
                content, profile.content_type_preference
            )
            
            try:
                latent_score = self.latent_model.predict(user_id, content.id)
                latent_score = max(0.0, min(1.0, (latent_score + 2) / 4))
            except:
                latent_score = 0.5
            
            popularity_score = self._calculate_popularity_score(content)
            
            final_score = (
                emotion_score * 0.25 +
                need_score * 0.30 +
                type_score * 0.15 +
                latent_score * 0.20 +
                popularity_score * 0.10
            )
            
            scored_candidates.append({
                "content": content,
                "scores": {
                    "emotion": emotion_score,
                    "need": need_score,
                    "type": type_score,
                    "latent": latent_score,
                    "popularity": popularity_score,
                    "final": final_score
                }
            })
        
        scored_candidates.sort(key=lambda x: x["scores"]["final"], reverse=True)
        
        selected = []
        final_recommendations = []
        
        for candidate in scored_candidates:
            if len(selected) >= top_k:
                break
            
            content = candidate["content"]
            scores = candidate["scores"]
            
            diversity_penalty = self._calculate_diversity_penalty(content, selected)
            adjusted_score = scores["final"] * (1 - diversity_penalty * self.diversity_weight)
            
            if adjusted_score > 0.3:
                selected.append(content)
                
                recommendation = {
                    "content_id": content.id,
                    "title": content.title,
                    "content_type": content.content_type,
                    "description": content.description,
                    "tags": content.tags,
                    "difficulty_level": content.difficulty_level,
                    "duration_seconds": content.duration_seconds,
                    "author": content.author,
                }
                
                if include_scores:
                    recommendation["scores"] = {
                        **scores,
                        "diversity_penalty": diversity_penalty,
                        "adjusted_score": adjusted_score
                    }
                
                final_recommendations.append(recommendation)
        
        self.logger.info(f"Generated {len(final_recommendations)} recommendations for user {user_id}")
        
        return final_recommendations
    
    def recommend_by_emotion(
        self,
        emotion: str,
        emotion_confidence: float = 0.5,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if not self._initialized:
            self.initialize()
        
        top_k = top_k or self.top_k
        
        emotion_tag_map = {
            "joy": EmotionTag.JOY,
            "sadness": EmotionTag.SADNESS,
            "anger": EmotionTag.ANGER,
            "fear": EmotionTag.FEAR,
            "anxious": EmotionTag.ANXIOUS,
            "depressed": EmotionTag.DEPRESSED,
            "frustrated": EmotionTag.FRUSTRATED
        }
        
        target_emotion = emotion_tag_map.get(emotion)
        
        if target_emotion:
            matched_contents = self.content_library.search_by_emotion(target_emotion)
        else:
            matched_contents = self.content_library.get_all_contents()
        
        scored = []
        for content in matched_contents:
            emotion_score = self._calculate_emotion_match_score(
                content, emotion, emotion_confidence
            )
            scored.append((content, emotion_score))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for content, score in scored[:top_k]:
            recommendations.append({
                "content_id": content.id,
                "title": content.title,
                "content_type": content.content_type,
                "description": content.description,
                "tags": content.tags,
                "match_score": score
            })
        
        return recommendations
    
    def recommend_by_need(
        self,
        need: str,
        need_confidence: float = 0.5,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if not self._initialized:
            self.initialize()
        
        top_k = top_k or self.top_k
        
        matched_contents = self.content_library.search_by_need(need)
        
        if not matched_contents:
            matched_contents = self.content_library.get_all_contents()
        
        scored = []
        for content in matched_contents:
            need_score = self._calculate_need_match_score(content, need, need_confidence)
            scored.append((content, need_score))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        
        recommendations = []
        for content, score in scored[:top_k]:
            recommendations.append({
                "content_id": content.id,
                "title": content.title,
                "content_type": content.content_type,
                "description": content.description,
                "tags": content.tags,
                "match_score": score
            })
        
        return recommendations
    
    def get_similar_contents(
        self,
        content_id: str,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if not self._initialized:
            self.initialize()
        
        top_k = top_k or self.top_k
        
        similar_items = self.latent_model.get_similar_items(content_id, top_k)
        
        recommendations = []
        for item_id, similarity in similar_items:
            content = self.content_library.get_content(item_id)
            if content:
                recommendations.append({
                    "content_id": content.id,
                    "title": content.title,
                    "content_type": content.content_type,
                    "description": content.description,
                    "tags": content.tags,
                    "similarity": similarity
                })
        
        return recommendations
    
    def record_interaction(
        self,
        user_id: str,
        content_id: str,
        interaction_type: str,
        duration_seconds: Optional[int] = None,
        rating: Optional[float] = None
    ):
        content = self.content_library.get_content(content_id)
        if not content:
            self.logger.warning(f"Content {content_id} not found for interaction recording")
            return
        
        self.user_profile_manager.record_content_interaction(
            user_id=user_id,
            content_id=content_id,
            content_type=content.content_type,
            interaction_type=interaction_type,
            duration_seconds=duration_seconds,
            rating=rating
        )
        
        view_update = interaction_type == "view"
        like_update = interaction_type == "like"
        self.content_library.update_stats(
            content_id=content_id,
            view=view_update,
            like=like_update,
            rating=rating
        )
        
        if rating is not None:
            try:
                interactions = [
                    (user_id, content_id, rating)
                ]
                self.latent_model.fit(interactions, verbose=False)
            except Exception as e:
                self.logger.warning(f"Failed to update latent model: {e}")
        
        self.logger.info(
            f"Recorded {interaction_type} interaction: user {user_id} - content {content_id}"
        )
