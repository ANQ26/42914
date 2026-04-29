import os
from typing import Dict, List, Optional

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


class PsychologicalAnalyzer:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.model_path = model_path or self.config.model.quantized_model_path
        self.psychological_needs = self.config.semantic_understanding.psychological_needs
        self.inner_states = self.config.semantic_understanding.inner_states
        
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self._initialized = False
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        try:
            if os.path.exists(self.model_path):
                self.logger.info(f"Loading psychological analysis model from {self.model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            else:
                self.logger.warning(f"Model path {self.model_path} not found, using default model")
                default_model = "distilbert-base-uncased"
                self.tokenizer = AutoTokenizer.from_pretrained(default_model)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    default_model,
                    num_labels=len(self.psychological_needs) + len(self.inner_states)
                )
            
            self.model.to(self.device)
            self.model.eval()
            self._initialized = True
            self.logger.info("Psychological analysis model initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize psychological analysis model: {e}")
            return False
    
    def analyze_psychological_needs(self, text: str) -> Dict[str, any]:
        if not self._initialized:
            self.initialize()
        
        try:
            needs_scores = self._rule_based_needs_analysis(text)
            
            dominant_need = max(needs_scores, key=needs_scores.get)
            confidence = needs_scores[dominant_need]
            
            result = {
                "text": text,
                "dominant_need": dominant_need,
                "confidence": round(confidence, 4),
                "needs_scores": needs_scores
            }
            
            self.logger.debug(f"Psychological needs analysis result: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Psychological needs analysis failed: {e}")
            return {
                "text": text,
                "dominant_need": "understanding",
                "confidence": 0.0,
                "needs_scores": {},
                "error": str(e)
            }
    
    def _rule_based_needs_analysis(self, text: str) -> Dict[str, float]:
        text_lower = text.lower()
        scores = {need: 0.0 for need in self.psychological_needs}
        
        validation_keywords = ["i feel", "i think", "i believe", "in my opinion", "i just", "i need someone to"]
        for keyword in validation_keywords:
            if keyword in text_lower:
                scores["validation"] += 0.2
        
        support_keywords = ["help", "support", "need", "can you", "could you", "i'm stuck", "i don't know how"]
        for keyword in support_keywords:
            if keyword in text_lower:
                scores["support"] += 0.25
        
        understanding_keywords = ["why", "what's wrong", "i don't understand", "confused", "explain", "meaning"]
        for keyword in understanding_keywords:
            if keyword in text_lower:
                scores["understanding"] += 0.2
        
        guidance_keywords = ["how to", "should i", "what should", "advice", "suggest", "recommend", "guide"]
        for keyword in guidance_keywords:
            if keyword in text_lower:
                scores["guidance"] += 0.25
        
        comfort_keywords = ["sad", "lonely", "depressed", "unhappy", "miserable", "down", "heartbroken"]
        for keyword in comfort_keywords:
            if keyword in text_lower:
                scores["comfort"] += 0.3
        
        encouragement_keywords = ["tired", "exhausted", "give up", "can't go on", "no motivation", "lost hope"]
        for keyword in encouragement_keywords:
            if keyword in text_lower:
                scores["encouragement"] += 0.3
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        else:
            scores = {k: 1.0 / len(scores) for k in scores}
        
        return scores
    
    def analyze_inner_state(self, text: str) -> Dict[str, any]:
        if not self._initialized:
            self.initialize()
        
        try:
            state_scores = self._rule_based_state_analysis(text)
            
            dominant_state = max(state_scores, key=state_scores.get)
            confidence = state_scores[dominant_state]
            
            result = {
                "text": text,
                "dominant_state": dominant_state,
                "confidence": round(confidence, 4),
                "state_scores": state_scores
            }
            
            self.logger.debug(f"Inner state analysis result: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Inner state analysis failed: {e}")
            return {
                "text": text,
                "dominant_state": "calm",
                "confidence": 0.0,
                "state_scores": {},
                "error": str(e)
            }
    
    def _rule_based_state_analysis(self, text: str) -> Dict[str, float]:
        text_lower = text.lower()
        scores = {state: 0.0 for state in self.inner_states}
        
        anxious_keywords = ["anxious", "anxiety", "worried", "nervous", "stressed", "tense", "panic", "scared"]
        for keyword in anxious_keywords:
            if keyword in text_lower:
                scores["anxious"] += 0.3
        
        depressed_keywords = ["depressed", "depression", "sad", "hopeless", "empty", "worthless", "suicidal"]
        for keyword in depressed_keywords:
            if keyword in text_lower:
                scores["depressed"] += 0.35
        
        calm_keywords = ["calm", "peaceful", "relaxed", "serene", "tranquil", "okay", "fine", "good"]
        for keyword in calm_keywords:
            if keyword in text_lower:
                scores["calm"] += 0.25
        
        confused_keywords = ["confused", "confusion", "lost", "unsure", "uncertain", "doubt", "puzzled"]
        for keyword in confused_keywords:
            if keyword in text_lower:
                scores["confused"] += 0.25
        
        hopeful_keywords = ["hopeful", "hope", "optimistic", "positive", "excited", "looking forward", "grateful"]
        for keyword in hopeful_keywords:
            if keyword in text_lower:
                scores["hopeful"] += 0.25
        
        frustrated_keywords = ["frustrated", "frustration", "angry", "annoyed", "irritated", "fed up", "exasperated"]
        for keyword in frustrated_keywords:
            if keyword in text_lower:
                scores["frustrated"] += 0.3
        
        total = sum(scores.values())
        if total > 0:
            scores = {k: v / total for k, v in scores.items()}
        else:
            scores = {k: 1.0 / len(scores) for k in scores}
        
        return scores
    
    def analyze_full(self, text: str) -> Dict[str, any]:
        needs_result = self.analyze_psychological_needs(text)
        state_result = self.analyze_inner_state(text)
        
        return {
            "text": text,
            "psychological_needs": needs_result,
            "inner_state": state_result,
            "combined_confidence": round(
                (needs_result["confidence"] + state_result["confidence"]) / 2, 4
            )
        }
    
    def analyze_batch(self, texts: List[str]) -> List[Dict[str, any]]:
        results = []
        for text in texts:
            results.append(self.analyze_full(text))
        return results
