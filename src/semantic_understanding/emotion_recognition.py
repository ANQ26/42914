import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.utils.config_loader import get_config
from src.utils.logger import get_logger
from src.utils.thread_safe import (
    LockManager,
    circuit_breaker,
    exception_guard,
    safe_execute,
)


class EmotionRecognizer:
    _FALLBACK_EMOTION_SCORES = {
        "joy": 0.14,
        "sadness": 0.14,
        "anger": 0.14,
        "fear": 0.14,
        "surprise": 0.14,
        "disgust": 0.14,
        "neutral": 0.16
    }
    
    _KEYWORD_EMOTION_MAP = {
        "happy": ("joy", 0.8),
        "glad": ("joy", 0.7),
        "pleased": ("joy", 0.7),
        "delighted": ("joy", 0.85),
        "excited": ("joy", 0.8),
        "grateful": ("joy", 0.75),
        "thankful": ("joy", 0.7),
        
        "sad": ("sadness", 0.8),
        "unhappy": ("sadness", 0.7),
        "depressed": ("sadness", 0.9),
        "down": ("sadness", 0.6),
        "blue": ("sadness", 0.6),
        "heartbroken": ("sadness", 0.9),
        "lonely": ("sadness", 0.7),
        "empty": ("sadness", 0.7),
        
        "angry": ("anger", 0.8),
        "mad": ("anger", 0.7),
        "furious": ("anger", 0.9),
        "irritated": ("anger", 0.6),
        "annoyed": ("anger", 0.6),
        "frustrated": ("anger", 0.75),
        
        "scared": ("fear", 0.8),
        "afraid": ("fear", 0.75),
        "worried": ("fear", 0.6),
        "anxious": ("fear", 0.7),
        "nervous": ("fear", 0.65),
        "terrified": ("fear", 0.9),
        "panic": ("fear", 0.85),
        
        "surprised": ("surprise", 0.7),
        "amazed": ("surprise", 0.75),
        "astonished": ("surprise", 0.8),
        "shocked": ("surprise", 0.8),
        
        "disgusted": ("disgust", 0.7),
        "sick": ("disgust", 0.6),
        "repulsed": ("disgust", 0.8),
        
        "okay": ("neutral", 0.6),
        "fine": ("neutral", 0.6),
        "alright": ("neutral", 0.6),
        "good": ("neutral", 0.5),
        "ok": ("neutral", 0.6)
    }
    
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.model_path = model_path or self.config.model.quantized_model_path
        self.emotion_categories = self.config.semantic_understanding.emotion_categories
        
        self.model: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        self._initialized = False
        self._use_fallback = True
        
        self._lock_manager = LockManager()
        self._model_lock = self._lock_manager.get_model_lock("emotion_recognizer")
    
    def _load_model(self) -> bool:
        if self._initialized:
            return True
        
        with self._model_lock:
            if self._initialized:
                return True
            
            try:
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )
                
                if os.path.exists(self.model_path):
                    self.logger.info(f"Loading emotion recognition model from {self.model_path}")
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                    self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
                else:
                    self.logger.warning(f"Model path {self.model_path} not found, using default model")
                    default_model = "distilbert-base-uncased-finetuned-sst-2-english"
                    self.tokenizer = AutoTokenizer.from_pretrained(default_model)
                    self.model = AutoModelForSequenceClassification.from_pretrained(default_model)
                
                self.model.to(self.device)
                self.model.eval()
                self._initialized = True
                self._use_fallback = False
                self.logger.info("Emotion recognition model initialized successfully")
                return True
                
            except ImportError as e:
                self.logger.warning(f"Transformers not available: {e}, using fallback mode")
                self._use_fallback = True
                self._initialized = True
                return True
                
            except Exception as e:
                self.logger.error(f"Failed to load emotion model: {e}, using fallback mode")
                self._use_fallback = True
                self._initialized = True
                return True
    
    def initialize(self) -> bool:
        return self._load_model()
    
    def _fallback_recognize(self, text: str) -> Dict[str, Any]:
        text_lower = text.lower()
        
        scores = self._FALLBACK_EMOTION_SCORES.copy()
        dominant_emotion = "neutral"
        max_score = 0.16
        
        for keyword, (emotion, score) in self._KEYWORD_EMOTION_MAP.items():
            if keyword in text_lower:
                scores[emotion] = max(scores[emotion], score)
                if scores[emotion] > max_score:
                    max_score = scores[emotion]
                    dominant_emotion = emotion
        
        negations = ["not", "don't", "dont", "won't", "wont", "can't", "cant"]
        for negation in negations:
            if negation in text_lower:
                if dominant_emotion != "neutral":
                    scores["neutral"] = max(scores["neutral"], 0.5)
                    dominant_emotion = max(scores, key=scores.get)
                    max_score = scores[dominant_emotion]
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        
        return {
            "text": text,
            "emotion": dominant_emotion,
            "confidence": round(max_score, 4),
            "emotion_scores": scores,
            "using_fallback": True
        }
    
    @circuit_breaker(
        failure_threshold=3,
        recovery_timeout=30.0,
        name="emotion_recognizer"
    )
    def _model_recognize(self, text: str) -> Dict[str, Any]:
        if not self.model or not self.tokenizer:
            return self._fallback_recognize(text)
        
        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.model.max_length,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
            
            if len(probabilities) == 2:
                emotion_scores = {
                    "positive": float(probabilities[1]),
                    "negative": float(probabilities[0]),
                    "neutral": float(1.0 - max(probabilities))
                }
                dominant_emotion = max(emotion_scores, key=emotion_scores.get)
                confidence = emotion_scores[dominant_emotion]
                
                if dominant_emotion == "positive":
                    dominant_emotion = "joy"
                elif dominant_emotion == "negative":
                    dominant_emotion = "sadness"
            else:
                emotion_scores = {}
                for i, emotion in enumerate(self.emotion_categories[:len(probabilities)]):
                    emotion_scores[emotion] = float(probabilities[i])
                
                for emotion in self.emotion_categories[len(probabilities):]:
                    emotion_scores[emotion] = 0.0
                
                dominant_emotion = max(emotion_scores, key=emotion_scores.get)
                confidence = emotion_scores[dominant_emotion]
            
            result = {
                "text": text,
                "emotion": dominant_emotion,
                "confidence": round(confidence, 4),
                "emotion_scores": emotion_scores,
                "using_fallback": False
            }
            
            self.logger.debug(f"Emotion recognition result: {result['emotion']} ({result['confidence']})")
            return result
            
        except Exception as e:
            self.logger.warning(f"Model inference failed, using fallback: {e}")
            return self._fallback_recognize(text)
    
    def recognize_emotion(self, text: str) -> Dict[str, Any]:
        self._load_model()
        
        try:
            if self._use_fallback:
                return self._fallback_recognize(text)
            
            return self._model_recognize(text)
            
        except Exception as e:
            self.logger.error(f"Emotion recognition error: {e}", exc_info=True)
            return self._fallback_recognize(text)
    
    def recognize_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        results = []
        for text in texts:
            results.append(self.recognize_emotion(text))
        return results
    
    def get_emotion_intensity(self, text: str) -> float:
        result = self.recognize_emotion(text)
        return result.get("confidence", 0.0)
    
    def is_negative_emotion(self, text: str, threshold: float = 0.5) -> bool:
        result = self.recognize_emotion(text)
        negative_emotions = ["sadness", "anger", "fear", "disgust", "anxious", "depressed", "frustrated"]
        
        if result["emotion"] in negative_emotions:
            return result["confidence"] > threshold
        
        if "emotion_scores" in result:
            negative_score = sum(
                score for emotion, score in result["emotion_scores"].items()
                if emotion in negative_emotions
            )
            return negative_score > threshold
        
        return False
    
    @property
    def is_using_fallback(self) -> bool:
        return self._use_fallback
    
    def get_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "using_fallback": self._use_fallback,
            "device": self.device,
            "model_path": self.model_path,
            "model_loaded": self.model is not None
        }
