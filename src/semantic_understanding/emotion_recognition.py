import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class EmotionRecognizer:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.model_path = model_path or self.config.model.quantized_model_path
        self.emotion_categories = self.config.semantic_understanding.emotion_categories
        
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self._initialized = False
        
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        try:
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
            self.logger.info("Emotion recognition model initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize emotion recognition model: {e}")
            return False
    
    def recognize_emotion(self, text: str) -> Dict[str, any]:
        if not self._initialized:
            self.initialize()
        
        if not self.model or not self.tokenizer:
            return {
                "text": text,
                "emotion": "neutral",
                "confidence": 0.0,
                "emotion_scores": {}
            }
        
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
                "emotion_scores": emotion_scores
            }
            
            self.logger.debug(f"Emotion recognition result: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Emotion recognition failed: {e}")
            return {
                "text": text,
                "emotion": "neutral",
                "confidence": 0.0,
                "emotion_scores": {},
                "error": str(e)
            }
    
    def recognize_batch(self, texts: List[str]) -> List[Dict[str, any]]:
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
