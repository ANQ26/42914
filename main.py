import uuid
from typing import Any, Dict, List, Optional

from src.semantic_understanding import SemanticUnderstandingManager
from src.recommendation import RecommendationEngine, UserProfileManager
from src.model_management import LocalDeploymentManager
from src.privacy import PrivacyManager
from src.utils.config_loader import get_config
from src.utils.logger import setup_logger


class EmotionalCompanionAI:
    def __init__(
        self,
        config_path: Optional[str] = None,
        model_path: Optional[str] = None
    ):
        self.config = get_config(config_path)
        self.logger = setup_logger(
            name="EmotionalCompanionAI",
            log_level=self.config.logging.level,
            log_file=self.config.logging.file_path
        )
        
        self.logger.info("=" * 60)
        self.logger.info("  Emotional Companion AI - Initializing")
        self.logger.info("=" * 60)
        
        self.model_path = model_path
        self.semantic_manager: Optional[SemanticUnderstandingManager] = None
        self.recommendation_engine: Optional[RecommendationEngine] = None
        self.deployment_manager: Optional[LocalDeploymentManager] = None
        self.privacy_manager: Optional[PrivacyManager] = None
        self.user_profile_manager: Optional[UserProfileManager] = None
        
        self._initialized = False
        self._active_sessions: Dict[str, Dict[str, Any]] = {}
    
    def initialize(self) -> bool:
        if self._initialized:
            self.logger.info("System already initialized")
            return True
        
        try:
            self.logger.info("Step 1/5: Initializing privacy manager...")
            self.privacy_manager = PrivacyManager()
            
            self.logger.info("Step 2/5: Initializing semantic understanding manager...")
            self.semantic_manager = SemanticUnderstandingManager(
                model_path=self.model_path
            )
            self.semantic_manager.initialize()
            
            self.logger.info("Step 3/5: Initializing user profile manager...")
            self.user_profile_manager = UserProfileManager()
            
            self.logger.info("Step 4/5: Initializing recommendation engine...")
            self.recommendation_engine = RecommendationEngine()
            self.recommendation_engine.initialize()
            
            self.logger.info("Step 5/5: Initializing local deployment manager...")
            self.deployment_manager = LocalDeploymentManager()
            
            self._initialized = True
            self.logger.info("=" * 60)
            self.logger.info("  Emotional Companion AI - Ready")
            self.logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Initialization failed: {e}", exc_info=True)
            raise
    
    def create_session(self, user_id: Optional[str] = None) -> str:
        if not self._initialized:
            self.initialize()
        
        if user_id is None:
            user_id = str(uuid.uuid4())
        
        session_id = str(uuid.uuid4())
        
        self._active_sessions[session_id] = {
            "user_id": user_id,
            "created_at": self._get_timestamp(),
            "interaction_history": [],
            "emotion_history": [],
            "recommendation_history": []
        }
        
        self.logger.info(f"Created session {session_id} for user {user_id}")
        return session_id
    
    def _get_timestamp(self) -> str:
        from datetime import datetime
        return datetime.now().isoformat()
    
    def process_text(
        self,
        text: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        
        if session_id is None:
            session_id = self.create_session(user_id)
        
        session = self._active_sessions.get(session_id)
        if session is None:
            session_id = self.create_session(user_id)
            session = self._active_sessions[session_id]
        
        user_id = session["user_id"]
        
        self.logger.info(f"Processing text from user {user_id}: {text[:50]}...")
        
        protected_text = text
        if self.privacy_manager and self.privacy_manager.anonymization_enabled:
            protection_result = self.privacy_manager.protect_sensitive_data(
                text,
                user_id=user_id,
                encrypt=False,
                anonymize=True
            )
            protected_text = protection_result["protected_data"]
        
        semantic_analysis = self.semantic_manager.analyze_text(protected_text)
        
        if self.user_profile_manager:
            self.user_profile_manager.update_emotion_history(
                user_id=user_id,
                emotion_data=semantic_analysis["emotion_analysis"]
            )
            self.user_profile_manager.update_need_history(
                user_id=user_id,
                need_data=semantic_analysis["psychological_analysis"]["psychological_needs"]
            )
            self.user_profile_manager.update_state_history(
                user_id=user_id,
                state_data=semantic_analysis["psychological_analysis"]["inner_state"]
            )
        
        recommendations = self.recommendation_engine.recommend_for_user(
            user_id=user_id,
            semantic_analysis=semantic_analysis,
            include_scores=True
        )
        
        session["interaction_history"].append({
            "timestamp": self._get_timestamp(),
            "text": text,
            "protected_text": protected_text if protected_text != text else None
        })
        session["emotion_history"].append({
            "timestamp": self._get_timestamp(),
            "emotion": semantic_analysis["emotion_analysis"]["emotion"],
            "confidence": semantic_analysis["emotion_analysis"]["confidence"]
        })
        session["recommendation_history"].append({
            "timestamp": self._get_timestamp(),
            "count": len(recommendations)
        })
        
        response = {
            "session_id": session_id,
            "user_id": user_id,
            "original_text": text,
            "semantic_analysis": {
                "emotion": semantic_analysis["emotion_analysis"],
                "psychological_needs": semantic_analysis["psychological_analysis"],
                "comprehensive_summary": semantic_analysis["comprehensive_summary"]
            },
            "recommendations": recommendations,
            "response_suggestion": self._generate_response_suggestion(
                semantic_analysis, recommendations
            )
        }
        
        summary = semantic_analysis["comprehensive_summary"]
        if summary.get("requires_urgent_attention"):
            response["urgent_attention"] = True
            self.logger.warning(f"URGENT: User {user_id} shows signs requiring urgent attention")
        
        self.logger.info(f"Processed text for user {user_id}, generated {len(recommendations)} recommendations")
        return response
    
    def _generate_response_suggestion(
        self,
        semantic_analysis: Dict[str, Any],
        recommendations: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        summary = semantic_analysis.get("comprehensive_summary", {})
        emotion = summary.get("dominant_emotion", "neutral")
        need = summary.get("dominant_need", "understanding")
        state = summary.get("dominant_state", "calm")
        
        response_templates = {
            ("sadness", "comfort", "depressed"): {
                "tone": "gentle",
                "opening": "我理解你现在可能感到很难过。这种感受是完全正常的，不需要为此感到羞耻。",
                "suggestion": "也许以下内容能给你带来一些慰藉："
            },
            ("anxious", "comfort", "anxious"): {
                "tone": "calming",
                "opening": "我注意到你可能感到有些焦虑。让我们一起深呼吸，慢慢放松下来。",
                "suggestion": "这里有一些可能帮助你平静下来的方法："
            },
            ("anger", "validation", "frustrated"): {
                "tone": "understanding",
                "opening": "我能感受到你的愤怒。这种情绪告诉我们有些事情需要被关注和处理。",
                "suggestion": "也许这些内容能帮助你更好地理解和管理这种情绪："
            },
            ("neutral", "understanding", "calm"): {
                "tone": "friendly",
                "opening": "很高兴和你交流。今天有什么想分享的吗？",
                "suggestion": "这里有一些可能感兴趣的内容："
            }
        }
        
        key = (emotion, need, state)
        default_response = {
            "tone": "empathetic",
            "opening": f"我注意到你现在可能处于{state}的状态。我在这里陪伴你。",
            "suggestion": "以下是一些可能帮助你的建议："
        }
        
        response_template = response_templates.get(key, default_response)
        
        return {
            **response_template,
            "emotion": emotion,
            "need": need,
            "state": state,
            "recommendations_preview": [
                {"title": rec.get("title"), "type": rec.get("content_type")}
                for rec in recommendations[:3]
            ]
        }
    
    def record_interaction(
        self,
        user_id: str,
        content_id: str,
        interaction_type: str,
        duration_seconds: Optional[int] = None,
        rating: Optional[float] = None
    ):
        if not self._initialized:
            self.initialize()
        
        if self.recommendation_engine:
            self.recommendation_engine.record_interaction(
                user_id=user_id,
                content_id=content_id,
                interaction_type=interaction_type,
                duration_seconds=duration_seconds,
                rating=rating
            )
        
        self.logger.info(
            f"Recorded {interaction_type} interaction: user {user_id} - content {content_id}"
        )
    
    def get_user_profile(self, user_id: str) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        
        if not self.user_profile_manager:
            return {"error": "User profile manager not available"}
        
        return self.user_profile_manager.get_preference_summary(user_id)
    
    def get_recommendations(
        self,
        user_id: str,
        top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        if not self._initialized:
            self.initialize()
        
        if not self.recommendation_engine:
            return []
        
        return self.recommendation_engine.recommend_for_user(
            user_id=user_id,
            top_k=top_k,
            include_scores=True
        )
    
    def get_session_history(self, session_id: str) -> Optional[Dict[str, Any]]:
        return self._active_sessions.get(session_id)
    
    def end_session(self, session_id: str):
        if session_id in self._active_sessions:
            session = self._active_sessions[session_id]
            self.logger.info(
                f"Ending session {session_id} for user {session.get('user_id')}. "
                f"Total interactions: {len(session.get('interaction_history', []))}"
            )
            del self._active_sessions[session_id]
    
    def get_system_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "active_sessions": len(self._active_sessions),
            "components": {
                "semantic_understanding": self.semantic_manager is not None,
                "recommendation_engine": self.recommendation_engine is not None,
                "privacy_manager": self.privacy_manager is not None,
                "user_profile_manager": self.user_profile_manager is not None,
                "deployment_manager": self.deployment_manager is not None
            },
            "config": {
                "app_name": self.config.app.name,
                "version": self.config.app.version,
                "device": self.config.model.device,
                "quantization_bits": self.config.model.quantization_bits
            }
        }
    
    def shutdown(self):
        self.logger.info("Shutting down Emotional Companion AI...")
        
        if self.privacy_manager:
            self.privacy_manager.shutdown()
        
        if self.deployment_manager:
            self.deployment_manager.shutdown()
        
        self._active_sessions.clear()
        self._initialized = False
        
        self.logger.info("Emotional Companion AI shutdown complete")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Emotional Companion AI")
    parser.add_argument(
        "--config", 
        type=str, 
        default="configs/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to custom model directory"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in demo mode with example interactions"
    )
    
    args = parser.parse_args()
    
    app = EmotionalCompanionAI(
        config_path=args.config,
        model_path=args.model_path
    )
    app.initialize()
    
    if args.demo:
        print("\n" + "=" * 60)
        print("  Emotional Companion AI - Demo Mode")
        print("=" * 60 + "\n")
        
        demo_texts = [
            "我最近感到很焦虑，总是担心未来的事情。",
            "今天工作上遇到了很多挫折，心情很低落。",
            "我感觉生活很迷茫，不知道该往哪个方向走。",
            "和朋友吵架了，现在心里很不舒服。"
        ]
        
        session_id = app.create_session(user_id="demo_user_001")
        
        for i, text in enumerate(demo_texts, 1):
            print(f"\n--- Example {i} ---")
            print(f"User: {text}")
            
            result = app.process_text(text, session_id=session_id)
            
            print(f"\nEmotion: {result['semantic_analysis']['emotion']['emotion']} "
                  f"(confidence: {result['semantic_analysis']['emotion']['confidence']:.2f})")
            print(f"Dominant Need: {result['semantic_analysis']['comprehensive_summary']['dominant_need']}")
            print(f"Inner State: {result['semantic_analysis']['comprehensive_summary']['dominant_state']}")
            
            print(f"\nSuggested Response: {result['response_suggestion']['opening']}")
            
            print(f"\nRecommendations:")
            for j, rec in enumerate(result['recommendations'], 1):
                print(f"  {j}. [{rec['content_type']}] {rec['title']}")
            
            print()
        
        print("\n" + "=" * 60)
        print("  Demo Complete")
        print("=" * 60)
        
        app.end_session(session_id)
    
    status = app.get_system_status()
    print(f"\nSystem Status: {status}")
    
    return app


if __name__ == "__main__":
    main()
