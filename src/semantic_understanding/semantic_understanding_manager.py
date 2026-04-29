from typing import Dict, List, Optional, Any

from src.utils.config_loader import get_config
from src.utils.logger import get_logger

from .emotion_recognition import EmotionRecognizer
from .psychological_analysis import PsychologicalAnalyzer
from .semantic_role_labeling import SemanticRoleLabeler
from .contrastive_learning import ContrastiveLearner


class SemanticUnderstandingManager:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        
        self.emotion_recognizer = EmotionRecognizer(model_path=model_path, device=device)
        self.psychological_analyzer = PsychologicalAnalyzer(model_path=model_path, device=device)
        self.semantic_role_labeler = SemanticRoleLabeler(model_path=model_path, device=device)
        self.contrastive_learner = ContrastiveLearner(model_path=model_path, device=device)
        
        self._initialized = False
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        try:
            self.logger.info("Initializing all semantic understanding components...")
            
            self.emotion_recognizer.initialize()
            self.psychological_analyzer.initialize()
            self.semantic_role_labeler.initialize()
            self.contrastive_learner.initialize()
            
            self._initialized = True
            self.logger.info("All semantic understanding components initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize semantic understanding manager: {e}")
            return False
    
    def analyze_text(self, text: str) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        
        self.logger.info(f"Analyzing text: {text[:50]}...")
        
        emotion_result = self.emotion_recognizer.recognize_emotion(text)
        psychological_result = self.psychological_analyzer.analyze_full(text)
        semantic_roles = self.semantic_role_labeler.label_roles(text)
        embedding = self.contrastive_learner.encode(text)
        
        result = {
            "text": text,
            "emotion_analysis": emotion_result,
            "psychological_analysis": psychological_result,
            "semantic_roles": semantic_roles,
            "embedding": embedding.tolist(),
            "comprehensive_summary": self._generate_comprehensive_summary(
                emotion_result, psychological_result, semantic_roles
            )
        }
        
        self.logger.debug(f"Text analysis result: {result}")
        return result
    
    def _generate_comprehensive_summary(
        self,
        emotion_result: Dict,
        psychological_result: Dict,
        semantic_roles: Dict
    ) -> Dict[str, Any]:
        summary = {
            "dominant_emotion": emotion_result.get("emotion", "neutral"),
            "emotion_confidence": emotion_result.get("confidence", 0.0),
            "dominant_need": psychological_result.get("psychological_needs", {}).get("dominant_need", "understanding"),
            "need_confidence": psychological_result.get("psychological_needs", {}).get("confidence", 0.0),
            "dominant_state": psychological_result.get("inner_state", {}).get("dominant_state", "calm"),
            "state_confidence": psychological_result.get("inner_state", {}).get("confidence", 0.0),
            "overall_intensity": 0.0,
            "is_negative": False,
            "requires_urgent_attention": False
        }
        
        negative_emotions = ["sadness", "anger", "fear", "disgust"]
        negative_states = ["depressed", "anxious", "frustrated"]
        
        summary["is_negative"] = (
            summary["dominant_emotion"] in negative_emotions or
            summary["dominant_state"] in negative_states
        )
        
        summary["overall_intensity"] = (
            summary["emotion_confidence"] +
            summary["need_confidence"] +
            summary["state_confidence"]
        ) / 3
        
        urgent_keywords = ["suicide", "kill myself", "end my life", "no reason to live", "better off dead"]
        text_lower = semantic_roles.get("text", "").lower()
        summary["requires_urgent_attention"] = any(
            keyword in text_lower for keyword in urgent_keywords
        )
        
        return summary
    
    def analyze_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        results = []
        for text in texts:
            results.append(self.analyze_text(text))
        return results
    
    def compare_texts(self, text1: str, text2: str) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        
        analysis1 = self.analyze_text(text1)
        analysis2 = self.analyze_text(text2)
        
        similarity = self.contrastive_learner.text_similarity(text1, text2)
        
        emotion_similarity = 1.0 if analysis1["emotion_analysis"]["emotion"] == analysis2["emotion_analysis"]["emotion"] else 0.0
        
        need_similarity = 1.0 if (
            analysis1["psychological_analysis"]["psychological_needs"]["dominant_need"] ==
            analysis2["psychological_analysis"]["psychological_needs"]["dominant_need"]
        ) else 0.0
        
        state_similarity = 1.0 if (
            analysis1["psychological_analysis"]["inner_state"]["dominant_state"] ==
            analysis2["psychological_analysis"]["inner_state"]["dominant_state"]
        ) else 0.0
        
        comparison = {
            "text1_analysis": analysis1,
            "text2_analysis": analysis2,
            "semantic_similarity": round(similarity, 4),
            "emotion_similarity": emotion_similarity,
            "need_similarity": need_similarity,
            "state_similarity": state_similarity,
            "overall_similarity": round(
                (similarity + emotion_similarity + need_similarity + state_similarity) / 4, 4
            )
        }
        
        return comparison
    
    def get_emotional_state(self, text: str) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        
        emotion = self.emotion_recognizer.recognize_emotion(text)
        state = self.psychological_analyzer.analyze_inner_state(text)
        
        return {
            "text": text,
            "emotion": emotion,
            "inner_state": state,
            "emotional_intensity": round((emotion["confidence"] + state["confidence"]) / 2, 4)
        }
    
    def get_psychological_profile(self, text: str) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        
        needs = self.psychological_analyzer.analyze_psychological_needs(text)
        state = self.psychological_analyzer.analyze_inner_state(text)
        semantic = self.semantic_role_labeler.label_roles(text)
        
        return {
            "text": text,
            "psychological_needs": needs,
            "inner_state": state,
            "semantic_context": semantic,
            "recommended_response_type": self._recommend_response_type(needs, state)
        }
    
    def _recommend_response_type(self, needs: Dict, state: Dict) -> str:
        dominant_need = needs.get("dominant_need", "understanding")
        dominant_state = state.get("dominant_state", "calm")
        
        response_types = {
            ("validation", "anxious"): "reassuring_validation",
            ("validation", "depressed"): "empathetic_listening",
            ("support", "anxious"): "practical_support",
            ("support", "depressed"): "emotional_support",
            ("understanding", "confused"): "clarification",
            ("understanding", "anxious"): "explanation",
            ("guidance", "confused"): "step_by_step_guidance",
            ("guidance", "frustrated"): "problem_solving",
            ("comfort", "sadness"): "comforting",
            ("comfort", "depressed"): "gentle_comfort",
            ("encouragement", "hopeful"): "reinforcement",
            ("encouragement", "frustrated"): "motivation"
        }
        
        return response_types.get((dominant_need, dominant_state), "general_empathy")
    
    def clear_caches(self):
        self.contrastive_learner.clear_cache()
        self.logger.info("All caches cleared")
