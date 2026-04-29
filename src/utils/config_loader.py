import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field


class AppConfig(BaseModel):
    name: str = "EmotionalCompanionAI"
    version: str = "1.0.0"
    debug: bool = False
    port: int = 8000


class ModelConfig(BaseModel):
    base_model_path: str = "models/base_model"
    quantized_model_path: str = "models/quantized_model"
    distillation_teacher_model: str = "models/teacher_model"
    max_length: int = 512
    device: str = "cuda"
    quantization_bits: int = 4


class SemanticUnderstandingConfig(BaseModel):
    emotion_categories: list = Field(
        default_factory=lambda: ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]
    )
    psychological_needs: list = Field(
        default_factory=lambda: ["validation", "support", "understanding", "guidance", "comfort", "encouragement"]
    )
    inner_states: list = Field(
        default_factory=lambda: ["anxious", "depressed", "calm", "confused", "hopeful", "frustrated"]
    )


class RecommendationConfig(BaseModel):
    content_types: list = Field(
        default_factory=lambda: ["psychological_guidance", "healing_reading", "relaxation_audio", "emotion_adjustment"]
    )
    latent_factors: int = 50
    top_k: int = 5
    personalization_weight: float = 0.7
    diversity_weight: float = 0.3


class PrivacyConfig(BaseModel):
    encryption_enabled: bool = True
    encryption_algorithm: str = "AES-256-GCM"
    data_retention_days: int = 30
    anonymization_enabled: bool = True
    local_storage_only: bool = True


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_path: str = "logs/app.log"
    max_file_size: int = 10 * 1024 * 1024
    backup_count: int = 5


class Config(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    semantic_understanding: SemanticUnderstandingConfig = Field(default_factory=SemanticUnderstandingConfig)
    recommendation: RecommendationConfig = Field(default_factory=RecommendationConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


_config_instance: Optional[Config] = None


def load_config(config_path: Optional[str] = None) -> Config:
    global _config_instance
    
    if _config_instance is not None:
        return _config_instance
    
    if config_path is None:
        possible_paths = [
            Path("configs/config.yaml"),
            Path("config.yaml"),
            Path(os.environ.get("CONFIG_PATH", ""))
        ]
        for path in possible_paths:
            if path.exists():
                config_path = str(path)
                break
    
    if config_path and Path(config_path).exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
        _config_instance = Config(**config_data)
    else:
        _config_instance = Config()
    
    return _config_instance


def get_config() -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = load_config()
    return _config_instance


def update_config(updates: Dict[str, Any]) -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = load_config()
    
    for key, value in updates.items():
        if hasattr(_config_instance, key):
            setattr(_config_instance, key, value)
    
    return _config_instance
