import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class ContrastiveLearner:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.model_path = model_path or self.config.model.quantized_model_path
        self.embedding_dim = 768
        
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self._initialized = False
        
        self.embedding_cache: Dict[str, np.ndarray] = {}
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        try:
            if os.path.exists(self.model_path):
                self.logger.info(f"Loading contrastive learning model from {self.model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModel.from_pretrained(self.model_path)
            else:
                self.logger.warning(f"Model path {self.model_path} not found, using default sentence transformer")
                default_model = "sentence-transformers/all-MiniLM-L6-v2"
                self.tokenizer = AutoTokenizer.from_pretrained(default_model)
                self.model = AutoModel.from_pretrained(default_model)
            
            self.model.to(self.device)
            self.model.eval()
            self._initialized = True
            self.logger.info("Contrastive learning model initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize contrastive learning model: {e}")
            return False
    
    def _mean_pooling(self, model_output, attention_mask):
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    def encode(self, text: str, use_cache: bool = True) -> np.ndarray:
        if not self._initialized:
            self.initialize()
        
        if not self.model or not self.tokenizer:
            return np.zeros(self.embedding_dim)
        
        if use_cache and text in self.embedding_cache:
            return self.embedding_cache[text]
        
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
                embeddings = self._mean_pooling(outputs, inputs['attention_mask'])
                embeddings = F.normalize(embeddings, p=2, dim=1)
            
            embedding = embeddings.cpu().numpy()[0]
            
            if use_cache:
                self.embedding_cache[text] = embedding
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"Embedding generation failed: {e}")
            return np.zeros(self.embedding_dim)
    
    def encode_batch(self, texts: List[str], use_cache: bool = True) -> np.ndarray:
        embeddings = []
        for text in texts:
            embeddings.append(self.encode(text, use_cache=use_cache))
        return np.array(embeddings)
    
    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        if np.linalg.norm(embedding1) == 0 or np.linalg.norm(embedding2) == 0:
            return 0.0
        
        similarity = np.dot(embedding1, embedding2) / (np.linalg.norm(embedding1) * np.linalg.norm(embedding2))
        return float(similarity)
    
    def text_similarity(self, text1: str, text2: str) -> float:
        embedding1 = self.encode(text1)
        embedding2 = self.encode(text2)
        return self.cosine_similarity(embedding1, embedding2)
    
    def find_most_similar(self, query: str, candidates: List[str], top_k: int = 5) -> List[Tuple[str, float]]:
        query_embedding = self.encode(query)
        
        similarities = []
        for candidate in candidates:
            candidate_embedding = self.encode(candidate)
            similarity = self.cosine_similarity(query_embedding, candidate_embedding)
            similarities.append((candidate, similarity))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def compute_contrastive_loss(
        self,
        anchor_embeddings: torch.Tensor,
        positive_embeddings: torch.Tensor,
        negative_embeddings: torch.Tensor,
        temperature: float = 0.07
    ) -> torch.Tensor:
        anchor_embeddings = F.normalize(anchor_embeddings, p=2, dim=1)
        positive_embeddings = F.normalize(positive_embeddings, p=2, dim=1)
        negative_embeddings = F.normalize(negative_embeddings, p=2, dim=1)
        
        pos_sim = torch.sum(anchor_embeddings * positive_embeddings, dim=1) / temperature
        
        neg_sim = torch.matmul(anchor_embeddings, negative_embeddings.T) / temperature
        
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        
        loss = F.cross_entropy(logits, labels)
        
        return loss
    
    def cluster_texts(self, texts: List[str], n_clusters: int = 5) -> Dict[int, List[str]]:
        from sklearn.cluster import KMeans
        
        embeddings = self.encode_batch(texts)
        
        if len(embeddings) < n_clusters:
            n_clusters = len(embeddings)
        
        if n_clusters == 0:
            return {}
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        clusters = {}
        for i, label in enumerate(cluster_labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(texts[i])
        
        return clusters
    
    def clear_cache(self):
        self.embedding_cache.clear()
        self.logger.info("Embedding cache cleared")
    
    def get_cache_size(self) -> int:
        return len(self.embedding_cache)
