import json
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional, Tuple

from src.semantic_understanding import (
    DialogueContext,
    DialogueManager,
    EmotionRecognizer,
    GenerationConfig,
    PsychologicalAnalyzer,
    SemanticUnderstandingManager,
)
from src.utils.config_loader import get_config
from src.utils.database import DatabaseManager
from src.utils.logger import get_logger, setup_logger
from src.utils.thread_safe import (
    LockManager,
    SafeDict,
    SafeSessionManager,
    circuit_breaker,
    exception_guard,
    safe_execute,
    thread_safe,
    user_synchronized,
)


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
        self.logger.info("  Emotional Companion AI - Initializing (Enhanced)")
        self.logger.info("=" * 60)
        
        self.model_path = model_path
        
        self.db = DatabaseManager()
        self.lock_manager = LockManager()
        
        self.semantic_manager: Optional[SemanticUnderstandingManager] = None
        self.emotion_recognizer: Optional[EmotionRecognizer] = None
        self.psychological_analyzer: Optional[PsychologicalAnalyzer] = None
        self.dialogue_manager: Optional[DialogueManager] = None
        
        self.recommendation_engine: Optional[Any] = None
        self.privacy_manager: Optional[Any] = None
        
        self._initialized = False
        self._use_fallback_mode = False
        
        self._user_long_term_memory: Dict[str, Dict[str, Any]] = {}
        self._memory_lock = threading.Lock()
        
        self._active_sessions: SafeDict = SafeDict()
        self._session_histories: Dict[str, deque] = {}
        self._history_max_length = 50
    
    def initialize(self) -> bool:
        if self._initialized:
            self.logger.info("System already initialized")
            return True
        
        try:
            self.logger.info("Step 1/6: Initializing privacy manager...")
            with exception_guard(log_level="warning"):
                from src.privacy import PrivacyManager
                self.privacy_manager = PrivacyManager()
            
            self.logger.info("Step 2/6: Initializing emotion recognizer...")
            with exception_guard(log_level="warning"):
                self.emotion_recognizer = EmotionRecognizer(model_path=self.model_path)
                self.emotion_recognizer.initialize()
            
            self.logger.info("Step 3/6: Initializing psychological analyzer...")
            with exception_guard(log_level="warning"):
                self.psychological_analyzer = PsychologicalAnalyzer(model_path=self.model_path)
                self.psychological_analyzer.initialize()
            
            self.logger.info("Step 4/6: Initializing dialogue manager...")
            with exception_guard(log_level="warning"):
                self.dialogue_manager = DialogueManager(
                    model_path=self.model_path
                )
                self.dialogue_manager.initialize()
            
            self.logger.info("Step 5/6: Initializing recommendation engine...")
            with exception_guard(log_level="warning"):
                from src.recommendation import RecommendationEngine
                self.recommendation_engine = RecommendationEngine()
                self.recommendation_engine.initialize()
            
            self.logger.info("Step 6/6: Loading long-term memory...")
            self._load_long_term_memory()
            
            self._initialized = True
            self._use_fallback_mode = self._check_fallback_mode()
            
            self.logger.info("=" * 60)
            self.logger.info("  Emotional Companion AI - Ready")
            self.logger.info(f"  - Database: SQLite ({self.db.db_path})")
            self.logger.info(f"  - Fallback Mode: {self._use_fallback_mode}")
            self.logger.info(f"  - Privacy Encryption: {self.config.privacy.encryption_enabled}")
            self.logger.info("=" * 60)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Initialization error: {e}", exc_info=True)
            self._initialized = True
            self._use_fallback_mode = True
            self.logger.warning("Running in fallback mode due to initialization errors")
            return True
    
    def _check_fallback_mode(self) -> bool:
        checks = [
            (self.emotion_recognizer, "emotion_recognizer"),
            (self.dialogue_manager, "dialogue_manager"),
        ]
        
        for component, name in checks:
            if component is None:
                self.logger.warning(f"Component {name} not available")
                return True
            
            if hasattr(component, 'is_using_fallback') and component.is_using_fallback:
                self.logger.warning(f"Component {name} is using fallback")
        
        return False
    
    def _load_long_term_memory(self):
        try:
            with exception_guard(log_level="warning"):
                memory_path = "data/long_term_memory.json"
                import os
                if os.path.exists(memory_path):
                    with open(memory_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        with self._memory_lock:
                            self._user_long_term_memory = data
                    self.logger.info(f"Loaded long-term memory for {len(self._user_long_term_memory)} users")
        except Exception as e:
            self.logger.warning(f"Failed to load long-term memory: {e}")
    
    def _save_long_term_memory(self):
        try:
            with self._memory_lock:
                if not self._user_long_term_memory:
                    return
                
                import os
                os.makedirs("data", exist_ok=True)
                memory_path = "data/long_term_memory.json"
                
                with open(memory_path, 'w', encoding='utf-8') as f:
                    json.dump(self._user_long_term_memory, f, ensure_ascii=False, indent=2)
                
                self.logger.debug(f"Saved long-term memory for {len(self._user_long_term_memory)} users")
        except Exception as e:
            self.logger.warning(f"Failed to save long-term memory: {e}")
    
    def _update_long_term_memory(
        self,
        user_id: str,
        emotion: str,
        need: str,
        state: str,
        interaction_text: Optional[str] = None
    ):
        with self._memory_lock:
            if user_id not in self._user_long_term_memory:
                self._user_long_term_memory[user_id] = {
                    "user_id": user_id,
                    "first_interaction": datetime.now().isoformat(),
                    "last_interaction": datetime.now().isoformat(),
                    "total_interactions": 0,
                    "emotion_history": {},
                    "need_history": {},
                    "state_history": {},
                    "emotion_sequence": [],
                    "dominant_patterns": {
                        "emotions": [],
                        "needs": [],
                        "states": []
                    },
                    "recent_topics": [],
                    "insights": []
                }
            
            memory = self._user_long_term_memory[user_id]
            memory["last_interaction"] = datetime.now().isoformat()
            memory["total_interactions"] += 1
            
            if emotion not in memory["emotion_history"]:
                memory["emotion_history"][emotion] = {"count": 0, "last_seen": None}
            memory["emotion_history"][emotion]["count"] += 1
            memory["emotion_history"][emotion]["last_seen"] = datetime.now().isoformat()
            
            if need not in memory["need_history"]:
                memory["need_history"][need] = {"count": 0, "last_seen": None}
            memory["need_history"][need]["count"] += 1
            memory["need_history"][need]["last_seen"] = datetime.now().isoformat()
            
            if state not in memory["state_history"]:
                memory["state_history"][state] = {"count": 0, "last_seen": None}
            memory["state_history"][state]["count"] += 1
            memory["state_history"][state]["last_seen"] = datetime.now().isoformat()
            
            memory["emotion_sequence"].append({
                "emotion": emotion,
                "need": need,
                "state": state,
                "timestamp": datetime.now().isoformat(),
                "text_snippet": interaction_text[:50] if interaction_text else None
            })
            
            if len(memory["emotion_sequence"]) > 100:
                memory["emotion_sequence"] = memory["emotion_sequence"][-100:]
            
            memory["dominant_patterns"]["emotions"] = sorted(
                memory["emotion_history"].items(),
                key=lambda x: x[1]["count"],
                reverse=True
            )[:5]
            
            memory["dominant_patterns"]["needs"] = sorted(
                memory["need_history"].items(),
                key=lambda x: x[1]["count"],
                reverse=True
            )[:5]
            
            memory["dominant_patterns"]["states"] = sorted(
                memory["state_history"].items(),
                key=lambda x: x[1]["count"],
                reverse=True
            )[:5]
            
            if len(memory["emotion_sequence"]) % 10 == 0:
                self._save_long_term_memory()
    
    def _get_user_insights(self, user_id: str) -> Dict[str, Any]:
        with self._memory_lock:
            if user_id not in self._user_long_term_memory:
                return {}
            
            memory = self._user_long_term_memory[user_id]
            
            recent_sequence = memory["emotion_sequence"][-10:] if len(memory["emotion_sequence"]) > 10 else memory["emotion_sequence"]
            
            recent_emotions = [item["emotion"] for item in recent_sequence]
            recent_needs = [item["need"] for item in recent_sequence]
            recent_states = [item["state"] for item in recent_sequence]
            
            emotion_trend = "stable"
            if len(recent_emotions) >= 5:
                negative_emotions = ["sadness", "anger", "fear", "anxious", "depressed", "frustrated"]
                recent_neg_count = sum(1 for e in recent_emotions[-5:] if e in negative_emotions)
                earlier_neg_count = sum(1 for e in recent_emotions[:-5] if e in negative_emotions) if len(recent_emotions) > 5 else 0
                
                if recent_neg_count > earlier_neg_count:
                    emotion_trend = "declining"
                elif recent_neg_count < earlier_neg_count:
                    emotion_trend = "improving"
            
            dominant_emotion = memory["dominant_patterns"]["emotions"][0][0] if memory["dominant_patterns"]["emotions"] else "neutral"
            dominant_need = memory["dominant_patterns"]["needs"][0][0] if memory["dominant_patterns"]["needs"] else "understanding"
            
            return {
                "user_id": user_id,
                "total_interactions": memory["total_interactions"],
                "first_interaction": memory["first_interaction"],
                "last_interaction": memory["last_interaction"],
                "dominant_emotion": dominant_emotion,
                "dominant_need": dominant_need,
                "recent_trend": emotion_trend,
                "recent_emotions": recent_emotions[-5:] if recent_emotions else [],
                "recent_needs": recent_needs[-5:] if recent_needs else [],
                "recent_states": recent_states[-5:] if recent_states else [],
                "interaction_frequency": self._calculate_interaction_frequency(memory)
            }
    
    def _calculate_interaction_frequency(self, memory: Dict[str, Any]) -> str:
        try:
            first = datetime.fromisoformat(memory["first_interaction"])
            last = datetime.fromisoformat(memory["last_interaction"])
            total_days = (last - first).total_seconds() / (24 * 60 * 60)
            
            if total_days < 1:
                return "very_active"
            
            frequency = memory["total_interactions"] / total_days
            
            if frequency >= 5:
                return "very_active"
            elif frequency >= 2:
                return "active"
            elif frequency >= 0.5:
                return "moderate"
            else:
                return "occasional"
        except:
            return "unknown"
    
    @thread_safe(lock_name="session_creation", timeout=10.0)
    def create_session(self, user_id: Optional[str] = None) -> str:
        if not self._initialized:
            self.initialize()
        
        if user_id is None:
            user_id = str(uuid.uuid4())
        
        session_id = str(uuid.uuid4())
        
        self.db.create_session(session_id, user_id)
        self.db.create_user(user_id)
        
        self._active_sessions[session_id] = {
            "user_id": user_id,
            "created_at": datetime.now().isoformat(),
            "status": "active"
        }
        
        self._session_histories[session_id] = deque(maxlen=self._history_max_length)
        
        self.logger.info(f"Created session {session_id} for user {user_id}")
        return session_id
    
    @user_synchronized(user_id_arg="user_id", timeout=30.0)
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
        
        session_lock = self.lock_manager.get_session_lock(session_id)
        
        with session_lock:
            session = self._active_sessions.get(session_id)
            if session is None:
                session_id = self.create_session(user_id)
                session = self._active_sessions.get(session_id)
            
            actual_user_id = session["user_id"] if session else (user_id or str(uuid.uuid4()))
            
            self.logger.info(f"Processing text from user {actual_user_id}: {text[:50]}...")
            
            protected_text = self._apply_privacy_protection(text, actual_user_id)
            
            semantic_result = self._analyze_text_safely(protected_text, actual_user_id)
            
            emotion = semantic_result.get("emotion", "neutral")
            need = semantic_result.get("need", "understanding")
            state = semantic_result.get("state", "calm")
            
            self._update_long_term_memory(
                user_id=actual_user_id,
                emotion=emotion,
                need=need,
                state=state,
                interaction_text=text
            )
            
            user_insights = self._get_user_insights(actual_user_id)
            
            recommendations = self._get_recommendations_safely(
                user_id=actual_user_id,
                emotion=emotion,
                need=need,
                user_insights=user_insights
            )
            
            response = self._generate_response_safely(
                user_input=text,
                session_id=session_id,
                user_id=actual_user_id,
                emotion=emotion,
                need=need,
                state=state,
                user_insights=user_insights
            )
            
            self._record_interaction(
                session_id=session_id,
                user_id=actual_user_id,
                input_text=text,
                output_text=response,
                emotion=emotion,
                need=need,
                state=state,
                recommendations=recommendations
            )
            
            result = {
                "session_id": session_id,
                "user_id": actual_user_id,
                "original_text": text,
                "response": response,
                "semantic_analysis": {
                    "emotion": emotion,
                    "emotion_scores": semantic_result.get("emotion_scores", {}),
                    "need": need,
                    "state": state,
                    "using_fallback": semantic_result.get("is_fallback", False)
                },
                "recommendations": recommendations,
                "user_insights": user_insights,
                "system_status": {
                    "initialized": self._initialized,
                    "fallback_mode": self._use_fallback_mode,
                    "dialogue_using_fallback": self.dialogue_manager.using_fallback if self.dialogue_manager else True
                }
            }
            
            if semantic_result.get("requires_urgent_attention"):
                result["urgent_attention"] = True
                self.logger.warning(f"URGENT: User {actual_user_id} may need immediate attention")
            
            self.logger.info(f"Processed text for user {actual_user_id}")
            return result
    
    def _apply_privacy_protection(self, text: str, user_id: str) -> str:
        if self.privacy_manager is None:
            return text
        
        try:
            with exception_guard(log_level="warning"):
                result = self.privacy_manager.protect_sensitive_data(
                    text,
                    user_id=user_id,
                    encrypt=False,
                    anonymize=True
                )
                
                protected = result.get("protected_data", text)
                if protected != text:
                    self.logger.debug(f"Applied privacy protection to user input")
                
                return protected
        except:
            return text
    
    def _analyze_text_safely(self, text: str, user_id: str) -> Dict[str, Any]:
        emotion = "neutral"
        emotion_scores = {}
        need = "understanding"
        state = "calm"
        is_fallback = False
        requires_urgent_attention = False
        
        try:
            if self.emotion_recognizer:
                emotion_result = self.emotion_recognizer.recognize_emotion(text)
                emotion = emotion_result.get("emotion", "neutral")
                emotion_scores = emotion_result.get("emotion_scores", {})
                is_fallback = emotion_result.get("using_fallback", False)
                
                urgent_keywords = ["suicide", "kill myself", "end my life", "no reason to live"]
                text_lower = text.lower()
                for keyword in urgent_keywords:
                    if keyword in text_lower:
                        requires_urgent_attention = True
                        break
        except Exception as e:
            self.logger.warning(f"Emotion recognition failed: {e}")
            is_fallback = True
        
        try:
            if self.psychological_analyzer:
                need_result = self.psychological_analyzer.analyze_psychological_needs(text)
                need = need_result.get("dominant_need", "understanding")
                
                state_result = self.psychological_analyzer.analyze_inner_state(text)
                state = state_result.get("dominant_state", "calm")
        except Exception as e:
            self.logger.warning(f"Psychological analysis failed: {e}")
        
        return {
            "emotion": emotion,
            "emotion_scores": emotion_scores,
            "need": need,
            "state": state,
            "is_fallback": is_fallback,
            "requires_urgent_attention": requires_urgent_attention
        }
    
    def _get_recommendations_safely(
        self,
        user_id: str,
        emotion: str,
        need: str,
        user_insights: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        if self.recommendation_engine is None:
            return self._get_fallback_recommendations(emotion, need)
        
        try:
            with exception_guard(log_level="warning"):
                semantic_analysis = {
                    "comprehensive_summary": {
                        "dominant_emotion": emotion,
                        "dominant_need": need,
                        "emotion_confidence": 0.7,
                        "need_confidence": 0.7
                    }
                }
                
                recommendations = self.recommendation_engine.recommend_for_user(
                    user_id=user_id,
                    semantic_analysis=semantic_analysis,
                    include_scores=True
                )
                
                if recommendations:
                    return recommendations
        except Exception as e:
            self.logger.warning(f"Recommendation failed: {e}")
        
        return self._get_fallback_recommendations(emotion, need)
    
    def _get_fallback_recommendations(self, emotion: str, need: str) -> List[Dict[str, Any]]:
        recommendations = []
        
        emotion_based = {
            "sadness": {
                "title": "自我关怀练习",
                "type": "psychological_guidance",
                "description": "学习培养对自己的 compassion"
            },
            "anxious": {
                "title": "深呼吸放松法",
                "type": "psychological_guidance",
                "description": "一种简单有效的呼吸放松技巧"
            },
            "anger": {
                "title": "情绪觉察练习",
                "type": "psychological_guidance",
                "description": "学习觉察和接纳自己的情绪"
            },
            "fear": {
                "title": "渐进式身体放松",
                "type": "relaxation_audio",
                "description": "系统的身体放松练习"
            },
            "depressed": {
                "title": "建立积极思维模式",
                "type": "emotion_adjustment",
                "description": "培养感恩心态，重塑思维模式"
            }
        }
        
        need_based = {
            "comfort": {
                "title": "《当下的力量》精选段落",
                "type": "healing_reading",
                "description": "埃克哈特·托利关于活在当下的智慧"
            },
            "support": {
                "title": "海洋波浪冥想",
                "type": "relaxation_audio",
                "description": "基于自然声音的冥想引导"
            },
            "validation": {
                "title": "自我同情的重要性",
                "type": "healing_reading",
                "description": "学习培养对自己的 compassion"
            },
            "guidance": {
                "title": "负面情绪转化三步法",
                "type": "emotion_adjustment",
                "description": "将负面情绪转化为成长机会"
            },
            "encouragement": {
                "title": "建立积极思维模式",
                "type": "emotion_adjustment",
                "description": "培养感恩心态，重塑思维模式"
            }
        }
        
        if emotion in emotion_based:
            recommendations.append({
                "content_id": f"fallback_{emotion}_001",
                **emotion_based[emotion],
                "match_reason": "基于当前情绪"
            })
        
        if need in need_based:
            recommendations.append({
                "content_id": f"fallback_{need}_001",
                **need_based[need],
                "match_reason": "基于心理需求"
            })
        
        if not recommendations:
            recommendations.append({
                "content_id": "fallback_general_001",
                "title": "情绪觉察练习",
                "type": "psychological_guidance",
                "description": "学习觉察和接纳自己的情绪",
                "match_reason": "通用建议"
            })
        
        return recommendations
    
    def _generate_response_safely(
        self,
        user_input: str,
        session_id: str,
        user_id: str,
        emotion: str,
        need: str,
        state: str,
        user_insights: Dict[str, Any]
    ) -> str:
        if self.dialogue_manager:
            try:
                self.dialogue_manager.update_emotion_context(
                    session_id=session_id,
                    emotion=emotion,
                    need=need
                )
                
                response = self.dialogue_manager.generate(
                    user_input=user_input,
                    session_id=session_id,
                    user_id=user_id
                )
                
                if response and len(response.strip()) > 0:
                    return response
            except Exception as e:
                self.logger.warning(f"Dialogue generation failed: {e}")
        
        return self._get_fallback_response(emotion, need, state)
    
    def _get_fallback_response(self, emotion: str, need: str, state: str) -> str:
        import random
        
        emotion_responses = {
            "sadness": [
                "我理解你现在可能感到很难过。这种感受是完全正常的，不需要为此感到羞耻。请记住，你不是一个人，我在这里陪伴你。你想告诉我更多吗？",
                "听起来你的心情很低落。请记住，这些感受终会过去的，就像暴风雨过后总会有阳光。想聊聊是什么让你感到难过吗？",
                "我听到了你的悲伤。有时候允许自己感受这些情绪本身就是一种疗愈。你现在最需要的是什么呢？"
            ],
            "anxious": [
                "我注意到你可能感到有些焦虑。让我们一起深呼吸：慢慢吸气4秒，屏住7秒，然后缓慢呼气8秒。你觉得最让你担心的是什么？",
                "听起来你的思绪可能有些纷乱。焦虑是很常见的感受，很多人都会经历。想说说具体是什么让你感到不安吗？",
                "我理解这种紧张的感觉。让我们一步一步来。你现在能感觉到什么？有什么具体的担忧吗？"
            ],
            "anger": [
                "我能感受到你的愤怒。这种情绪告诉我们有些事情需要被关注。是什么让你感到这么生气呢？",
                "听起来你心里有很多情绪。有时候把这些感受说出来会让你感觉好一些。愿意和我说说吗？",
                "我理解你的感受。愤怒往往是更深层情绪的信号。你觉得背后是什么呢？"
            ],
            "fear": [
                "我理解你的恐惧。这种感受一定很难受。你愿意告诉我是什么让你感到害怕吗？",
                "听起来你可能有些担忧。请记住，感到害怕是很正常的。想聊聊具体的担忧吗？",
                "我在这里陪伴你。恐惧往往源于未知。把它说出来可能会让你感觉好一些。"
            ],
            "depressed": [
                "我听到了你内心的低落。请知道，你值得被理解和关心。今天有什么特别让你感到沉重的吗？",
                "这种感觉一定很难承受。但请记住，即使在最黑暗的时刻，也有希望的微光。愿意和我分享更多吗？",
                "我能感受到你的痛苦。你不需要独自承受这一切。想说说你的感受吗？"
            ],
            "frustrated": [
                "我理解这种挫败感。事情没有按预期发展确实令人沮丧。是什么让你感到如此受挫呢？",
                "听起来你可能遇到了一些困难。挫败感往往意味着我们在乎某些事情。想聊聊具体的情况吗？",
                "这种感觉确实不好受。有时候把这些情绪表达出来本身就有帮助。"
            ],
            "joy": [
                "真好！听到你有这样的感受让我很开心。是什么让你感到快乐呢？",
                "太棒了！能分享一下让你心情这么好的事情吗？",
                "听起来你今天心情不错！这种积极的能量很有感染力。"
            ],
            "neutral": [
                "我在听。今天有什么想聊聊的吗？",
                "我在这里陪伴你。有什么想分享的吗？",
                "今天感觉怎么样？有什么想和我说说的吗？"
            ]
        }
        
        need_responses = {
            "validation": [
                "你的感受是完全合理的。我能理解为什么你会有这样的感觉。",
                "我听到了你，你的感受很重要。很多人在这种情况下都会有类似的感受。",
                "你有这样的感受是完全正常的。不需要为此感到抱歉。"
            ],
            "comfort": [
                "请知道，你并不孤单。我在这里陪伴你。",
                "一切都会好起来的。即使现在感觉不到，这种感受终会过去。",
                "你已经很勇敢了，能够面对这些感受。让我陪着你。"
            ],
            "support": [
                "我在这里支持你。你想怎么处理这件事？",
                "你不必独自面对这一切。我会一直陪伴着你。",
                "无论你需要什么，我都会在这里。想从哪里开始呢？"
            ],
            "understanding": [
                "让我试着理解你的感受。你是说...？",
                "我想更好地理解你的处境。能告诉我更多吗？",
                "听起来你经历了很多。我想确保我理解正确。"
            ],
            "guidance": [
                "让我们一起思考一下。你考虑过哪些选择？",
                "也许我们可以一起探索一些可能性。你目前的想法是什么？",
                "没有绝对正确的答案，但我可以帮助你理清思路。对你来说什么最重要？"
            ],
            "encouragement": [
                "你已经走到这一步了，这已经很了不起了。每一步都很重要。",
                "我相信你有能力度过这个难关。你比你想象的更强大。",
                "即使进展缓慢，你仍在前进。这本身就是值得庆祝的。"
            ]
        }
        
        responses = []
        
        if emotion in emotion_responses:
            responses.extend(emotion_responses[emotion])
        
        if need in need_responses:
            responses.extend(need_responses[need])
        
        if not responses:
            responses = [
                "我在听。请继续分享你的感受。",
                "我理解。还有什么想说说的吗？",
                "这一定很难。你想怎么处理呢？"
            ]
        
        return random.choice(responses)
    
    def _record_interaction(
        self,
        session_id: str,
        user_id: str,
        input_text: str,
        output_text: str,
        emotion: str,
        need: str,
        state: str,
        recommendations: List[Dict[str, Any]]
    ):
        try:
            self.db.log_interaction(
                session_id=session_id,
                user_id=user_id,
                input_text=input_text,
                output_text=output_text,
                emotion_analysis={
                    "emotion": emotion,
                    "need": need,
                    "state": state
                },
                recommendation_ids=[r.get("content_id") for r in recommendations]
            )
            
            self.db.log_emotion(
                user_id=user_id,
                session_id=session_id,
                emotion=emotion,
                confidence=0.7,
                inner_state=state
            )
        except Exception as e:
            self.logger.warning(f"Failed to record interaction: {e}")
        
        if session_id in self._session_histories:
            self._session_histories[session_id].append({
                "user": input_text,
                "assistant": output_text,
                "timestamp": datetime.now().isoformat()
            })
    
    def generate_stream(
        self,
        text: str,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> Generator[str, None, None]:
        if not self._initialized:
            self.initialize()
        
        if session_id is None:
            session_id = self.create_session(user_id)
        
        result = self.process_text(text, session_id, user_id)
        response = result.get("response", "")
        
        words = response.split()
        for i, word in enumerate(words):
            if i > 0:
                yield " "
            yield word
            time.sleep(0.05)
        
        yield "\n\n---\n"
        yield "情绪分析: " + result["semantic_analysis"]["emotion"]
        yield "\n"
        yield "推荐内容: " + str(len(result["recommendations"])) + " 项"
    
    @user_synchronized(user_id_arg="user_id", timeout=10.0)
    def get_user_profile(self, user_id: str) -> Dict[str, Any]:
        db_profile = self.db.get_user(user_id) or {}
        
        insights = self._get_user_insights(user_id)
        
        try:
            from src.recommendation import UserProfileManager
            profile_manager = UserProfileManager()
            pref_summary = profile_manager.get_preference_summary(user_id)
        except:
            pref_summary = {}
        
        return {
            "user_id": user_id,
            "database_profile": db_profile,
            "long_term_insights": insights,
            "preference_summary": pref_summary
        }
    
    @thread_safe(lock_name="session_end", timeout=5.0)
    def end_session(self, session_id: str):
        self.db.end_session(session_id)
        
        if session_id in self._active_sessions:
            del self._active_sessions[session_id]
        
        if session_id in self._session_histories:
            del self._session_histories[session_id]
        
        if self.dialogue_manager:
            self.dialogue_manager.clear_context(session_id)
        
        self.logger.info(f"Ended session: {session_id}")
    
    @user_synchronized(user_id_arg="user_id", timeout=30.0)
    def delete_user_data(self, user_id: str, reason: str = "user_request") -> Dict[str, Any]:
        self.logger.warning(f"Deleting all data for user {user_id}, reason: {reason}")
        
        result = self.db.delete_user_data(user_id, reason)
        
        with self._memory_lock:
            if user_id in self._user_long_term_memory:
                del self._user_long_term_memory[user_id]
        
        try:
            if self.privacy_manager:
                self.privacy_manager.record_interaction(
                    user_id=user_id,
                    content_id="data_deletion",
                    interaction_type="delete",
                    duration_seconds=0,
                    rating=None
                )
        except:
            pass
        
        return result
    
    def get_system_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "fallback_mode": self._use_fallback_mode,
            "active_sessions": len(self._active_sessions),
            "components": {
                "emotion_recognizer": {
                    "available": self.emotion_recognizer is not None,
                    "using_fallback": self.emotion_recognizer.is_using_fallback if self.emotion_recognizer else True
                },
                "psychological_analyzer": {
                    "available": self.psychological_analyzer is not None
                },
                "dialogue_manager": {
                    "available": self.dialogue_manager is not None,
                    "using_fallback": self.dialogue_manager.using_fallback if self.dialogue_manager else True
                },
                "recommendation_engine": {
                    "available": self.recommendation_engine is not None
                },
                "privacy_manager": {
                    "available": self.privacy_manager is not None
                }
            },
            "config": {
                "app_name": self.config.app.name,
                "version": self.config.app.version,
                "device": self.config.model.device,
                "quantization_bits": self.config.model.quantization_bits,
                "privacy": {
                    "encryption_enabled": self.config.privacy.encryption_enabled,
                    "data_retention_days": self.config.privacy.data_retention_days,
                    "local_storage_only": self.config.privacy.local_storage_only
                }
            },
            "long_term_memory_users": len(self._user_long_term_memory)
        }
    
    def shutdown(self):
        self.logger.info("Shutting down Emotional Companion AI...")
        
        self._save_long_term_memory()
        
        for session_id in list(self._active_sessions.keys()):
            self.end_session(session_id)
        
        self.db.close()
        
        self._initialized = False
        self.logger.info("Emotional Companion AI shutdown complete")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Emotional Companion AI (Enhanced)")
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
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Demo with streaming output"
    )
    
    args = parser.parse_args()
    
    app = EmotionalCompanionAI(
        config_path=args.config,
        model_path=args.model_path
    )
    app.initialize()
    
    if args.demo or args.stream:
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
            
            if args.stream:
                print("\nAssistant: ", end="", flush=True)
                for token in app.generate_stream(text, session_id=session_id):
                    print(token, end="", flush=True)
                print()
            else:
                result = app.process_text(text, session_id=session_id)
                
                print(f"\nEmotion: {result['semantic_analysis']['emotion']}")
                print(f"Need: {result['semantic_analysis']['need']}")
                print(f"State: {result['semantic_analysis']['state']}")
                print(f"\nResponse: {result['response']}")
                
                print(f"\nRecommendations:")
                for j, rec in enumerate(result['recommendations'], 1):
                    print(f"  {j}. [{rec.get('type', rec.get('content_type', 'unknown'))}] {rec['title']}")
        
        print("\n" + "=" * 60)
        print("  Demo Complete")
        print("=" * 60)
        
        app.end_session(session_id)
    
    status = app.get_system_status()
    print(f"\nSystem Status:")
    print(f"  - Initialized: {status['initialized']}")
    print(f"  - Fallback Mode: {status['fallback_mode']}")
    print(f"  - Active Sessions: {status['active_sessions']}")
    print(f"  - Long-term Memory Users: {status['long_term_memory_users']}")
    
    return app


if __name__ == "__main__":
    main()
