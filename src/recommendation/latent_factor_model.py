import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class LatentFactorModel:
    def __init__(
        self,
        n_factors: int = 50,
        learning_rate: float = 0.01,
        regularization: float = 0.02,
        n_epochs: int = 100
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.n_factors = n_factors or self.config.recommendation.latent_factors
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.n_epochs = n_epochs
        
        self.user_factors: Dict[str, np.ndarray] = {}
        self.item_factors: Dict[str, np.ndarray] = {}
        self.user_bias: Dict[str, float] = {}
        self.item_bias: Dict[str, float] = {}
        self.global_bias: float = 0.0
        
        self.user_ids: List[str] = []
        self.item_ids: List[str] = []
        
        self._trained = False
    
    def _get_or_create_user_factor(self, user_id: str) -> np.ndarray:
        if user_id not in self.user_factors:
            self.user_factors[user_id] = np.random.normal(scale=0.1, size=self.n_factors)
            self.user_bias[user_id] = 0.0
            if user_id not in self.user_ids:
                self.user_ids.append(user_id)
        return self.user_factors[user_id]
    
    def _get_or_create_item_factor(self, item_id: str) -> np.ndarray:
        if item_id not in self.item_factors:
            self.item_factors[item_id] = np.random.normal(scale=0.1, size=self.n_factors)
            self.item_bias[item_id] = 0.0
            if item_id not in self.item_ids:
                self.item_ids.append(item_id)
        return self.item_factors[item_id]
    
    def _predict_rating(self, user_id: str, item_id: str) -> float:
        user_factor = self._get_or_create_user_factor(user_id)
        item_factor = self._get_or_create_item_factor(item_id)
        
        prediction = (
            self.global_bias +
            self.user_bias.get(user_id, 0.0) +
            self.item_bias.get(item_id, 0.0) +
            np.dot(user_factor, item_factor)
        )
        
        return prediction
    
    def fit(
        self,
        interactions: List[Tuple[str, str, float]],
        verbose: bool = False
    ):
        if not interactions:
            self.logger.warning("No interactions provided for training")
            return
        
        all_ratings = [r for _, _, r in interactions]
        self.global_bias = np.mean(all_ratings)
        
        for epoch in range(self.n_epochs):
            total_loss = 0.0
            
            for user_id, item_id, rating in interactions:
                user_factor = self._get_or_create_user_factor(user_id)
                item_factor = self._get_or_create_item_factor(item_id)
                
                prediction = self._predict_rating(user_id, item_id)
                error = rating - prediction
                total_loss += error ** 2
                
                user_bias = self.user_bias.get(user_id, 0.0)
                item_bias = self.item_bias.get(item_id, 0.0)
                
                self.user_bias[user_id] = user_bias + self.learning_rate * (error - self.regularization * user_bias)
                self.item_bias[item_id] = item_bias + self.learning_rate * (error - self.regularization * item_bias)
                
                for f in range(self.n_factors):
                    uf = user_factor[f]
                    if_ = item_factor[f]
                    
                    user_factor[f] = uf + self.learning_rate * (error * if_ - self.regularization * uf)
                    item_factor[f] = if_ + self.learning_rate * (error * uf - self.regularization * if_)
            
            if verbose and (epoch + 1) % 10 == 0:
                rmse = np.sqrt(total_loss / len(interactions))
                self.logger.info(f"Epoch {epoch + 1}/{self.n_epochs}, RMSE: {rmse:.4f}")
        
        self._trained = True
        self.logger.info(f"Latent factor model trained with {len(self.user_ids)} users and {len(self.item_ids)} items")
    
    def predict(self, user_id: str, item_id: str) -> float:
        return self._predict_rating(user_id, item_id)
    
    def recommend_items(
        self,
        user_id: str,
        candidate_items: List[str],
        top_k: int = 10,
        exclude_seen: bool = True,
        seen_items: Optional[List[str]] = None
    ) -> List[Tuple[str, float]]:
        if exclude_seen and seen_items:
            candidates = [item for item in candidate_items if item not in seen_items]
        else:
            candidates = candidate_items
        
        if not candidates:
            return []
        
        predictions = []
        for item_id in candidates:
            rating = self._predict_rating(user_id, item_id)
            predictions.append((item_id, rating))
        
        predictions.sort(key=lambda x: x[1], reverse=True)
        
        return predictions[:top_k]
    
    def get_similar_items(self, item_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if item_id not in self.item_factors:
            return []
        
        item_factor = self.item_factors[item_id]
        
        similarities = []
        for other_id, other_factor in self.item_factors.items():
            if other_id == item_id:
                continue
            
            norm = np.linalg.norm(item_factor) * np.linalg.norm(other_factor)
            if norm > 0:
                similarity = np.dot(item_factor, other_factor) / norm
            else:
                similarity = 0.0
            
            similarities.append((other_id, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def get_similar_users(self, user_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        if user_id not in self.user_factors:
            return []
        
        user_factor = self.user_factors[user_id]
        
        similarities = []
        for other_id, other_factor in self.user_factors.items():
            if other_id == user_id:
                continue
            
            norm = np.linalg.norm(user_factor) * np.linalg.norm(other_factor)
            if norm > 0:
                similarity = np.dot(user_factor, other_factor) / norm
            else:
                similarity = 0.0
            
            similarities.append((other_id, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_k]
    
    def update_user_factor(self, user_id: str, new_factor: np.ndarray):
        if len(new_factor) != self.n_factors:
            raise ValueError(f"Factor dimension mismatch: expected {self.n_factors}, got {len(new_factor)}")
        
        self.user_factors[user_id] = new_factor
        if user_id not in self.user_ids:
            self.user_ids.append(user_id)
    
    def update_item_factor(self, item_id: str, new_factor: np.ndarray):
        if len(new_factor) != self.n_factors:
            raise ValueError(f"Factor dimension mismatch: expected {self.n_factors}, got {len(new_factor)}")
        
        self.item_factors[item_id] = new_factor
        if item_id not in self.item_ids:
            self.item_ids.append(item_id)
    
    def save_model(self, filepath: str):
        import json
        
        model_data = {
            "n_factors": self.n_factors,
            "learning_rate": self.learning_rate,
            "regularization": self.regularization,
            "n_epochs": self.n_epochs,
            "global_bias": self.global_bias,
            "user_factors": {k: v.tolist() for k, v in self.user_factors.items()},
            "item_factors": {k: v.tolist() for k, v in self.item_factors.items()},
            "user_bias": self.user_bias,
            "item_bias": self.item_bias,
            "user_ids": self.user_ids,
            "item_ids": self.item_ids,
            "_trained": self._trained
        }
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(model_data, f, indent=2)
        
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> bool:
        import json
        
        if not os.path.exists(filepath):
            self.logger.warning(f"Model file not found: {filepath}")
            return False
        
        try:
            with open(filepath, 'r') as f:
                model_data = json.load(f)
            
            self.n_factors = model_data.get("n_factors", self.n_factors)
            self.learning_rate = model_data.get("learning_rate", self.learning_rate)
            self.regularization = model_data.get("regularization", self.regularization)
            self.n_epochs = model_data.get("n_epochs", self.n_epochs)
            self.global_bias = model_data.get("global_bias", 0.0)
            
            self.user_factors = {k: np.array(v) for k, v in model_data.get("user_factors", {}).items()}
            self.item_factors = {k: np.array(v) for k, v in model_data.get("item_factors", {}).items()}
            self.user_bias = model_data.get("user_bias", {})
            self.item_bias = model_data.get("item_bias", {})
            self.user_ids = model_data.get("user_ids", [])
            self.item_ids = model_data.get("item_ids", [])
            self._trained = model_data.get("_trained", False)
            
            self.logger.info(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
