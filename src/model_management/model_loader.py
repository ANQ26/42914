import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class ModelLoader:
    def __init__(self, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.model_cache: Dict[str, Tuple[PreTrainedModel, PreTrainedTokenizer]] = {}
    
    def check_model_exists(self, model_path: str) -> bool:
        if os.path.exists(model_path):
            return True
        
        from transformers.utils.hub import cached_file
        try:
            cached_file(model_path, "config.json")
            return True
        except:
            return False
    
    def load_model_and_tokenizer(
        self,
        model_name_or_path: str,
        model_type: str = "base",
        num_labels: Optional[int] = None,
        use_quantization: bool = True,
        quantization_bits: Optional[int] = None,
        force_reload: bool = False
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        cache_key = f"{model_name_or_path}_{model_type}_{num_labels}"
        
        if not force_reload and cache_key in self.model_cache:
            self.logger.info(f"Using cached model: {model_name_or_path}")
            return self.model_cache[cache_key]
        
        self.logger.info(f"Loading model from: {model_name_or_path}")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            
            if use_quantization and quantization_bits:
                model = self._load_quantized_model(
                    model_name_or_path,
                    model_type,
                    num_labels,
                    quantization_bits
                )
            else:
                model = self._load_regular_model(
                    model_name_or_path,
                    model_type,
                    num_labels
                )
            
            model.to(self.device)
            model.eval()
            
            self.model_cache[cache_key] = (model, tokenizer)
            self.logger.info(f"Model loaded successfully: {model_name_or_path}")
            
            return model, tokenizer
            
        except Exception as e:
            self.logger.error(f"Failed to load model {model_name_or_path}: {e}")
            raise
    
    def _load_quantized_model(
        self,
        model_name_or_path: str,
        model_type: str,
        num_labels: Optional[int],
        quantization_bits: int
    ) -> PreTrainedModel:
        self.logger.info(f"Loading {quantization_bits}-bit quantized model...")
        
        try:
            from transformers import BitsAndBytesConfig
            
            if quantization_bits == 4:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16
                )
            elif quantization_bits == 8:
                bnb_config = BitsAndBytesConfig(
                    load_in_8bit=True
                )
            else:
                self.logger.warning(f"Unsupported quantization bits: {quantization_bits}, using 8-bit")
                bnb_config = BitsAndBytesConfig(
                    load_in_8bit=True
                )
            
            if model_type == "classification":
                model = AutoModelForSequenceClassification.from_pretrained(
                    model_name_or_path,
                    quantization_config=bnb_config,
                    device_map="auto",
                    num_labels=num_labels
                )
            elif model_type == "token_classification":
                model = AutoModelForTokenClassification.from_pretrained(
                    model_name_or_path,
                    quantization_config=bnb_config,
                    device_map="auto",
                    num_labels=num_labels
                )
            else:
                model = AutoModel.from_pretrained(
                    model_name_or_path,
                    quantization_config=bnb_config,
                    device_map="auto"
                )
            
            return model
            
        except ImportError:
            self.logger.warning("bitsandbytes not available, using dynamic quantization")
            return self._load_with_dynamic_quantization(
                model_name_or_path,
                model_type,
                num_labels,
                quantization_bits
            )
    
    def _load_with_dynamic_quantization(
        self,
        model_name_or_path: str,
        model_type: str,
        num_labels: Optional[int],
        quantization_bits: int
    ) -> PreTrainedModel:
        model = self._load_regular_model(model_name_or_path, model_type, num_labels)
        
        try:
            from torch.ao.quantization import quantize_dynamic
            
            model.eval()
            
            if quantization_bits == 16:
                from torch.ao.quantization import float16_dynamic_qconfig
                quantized_model = quantize_dynamic(
                    model,
                    qconfig=float16_dynamic_qconfig
                )
            else:
                quantized_model = quantize_dynamic(
                    model,
                    {torch.nn.Linear},
                    dtype=torch.qint8
                )
            
            self.logger.info("Dynamic quantization applied successfully")
            return quantized_model
            
        except Exception as e:
            self.logger.warning(f"Dynamic quantization failed: {e}, using unquantized model")
            return model
    
    def _load_regular_model(
        self,
        model_name_or_path: str,
        model_type: str,
        num_labels: Optional[int]
    ) -> PreTrainedModel:
        if model_type == "classification":
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path,
                num_labels=num_labels
            )
        elif model_type == "token_classification":
            model = AutoModelForTokenClassification.from_pretrained(
                model_name_or_path,
                num_labels=num_labels
            )
        else:
            model = AutoModel.from_pretrained(model_name_or_path)
        
        return model
    
    def load_for_emotion_recognition(
        self,
        model_path: Optional[str] = None,
        use_quantization: bool = True
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        model_path = model_path or self.config.model.quantized_model_path
        
        if os.path.exists(model_path):
            return self.load_model_and_tokenizer(
                model_path,
                model_type="classification",
                num_labels=7,
                use_quantization=use_quantization,
                quantization_bits=self.config.model.quantization_bits
            )
        else:
            self.logger.warning(f"Custom emotion model not found at {model_path}, using default")
            default_model = "distilbert-base-uncased-finetuned-sst-2-english"
            return self.load_model_and_tokenizer(
                default_model,
                model_type="classification",
                num_labels=2,
                use_quantization=use_quantization,
                quantization_bits=self.config.model.quantization_bits
            )
    
    def load_for_sentence_embeddings(
        self,
        model_path: Optional[str] = None,
        use_quantization: bool = True
    ) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
        model_path = model_path or self.config.model.quantized_model_path
        
        if os.path.exists(model_path):
            return self.load_model_and_tokenizer(
                model_path,
                model_type="base",
                use_quantization=use_quantization,
                quantization_bits=self.config.model.quantization_bits
            )
        else:
            self.logger.warning("Custom embedding model not found, using default sentence transformer")
            default_model = "sentence-transformers/all-MiniLM-L6-v2"
            return self.load_model_and_tokenizer(
                default_model,
                model_type="base",
                use_quantization=use_quantization,
                quantization_bits=self.config.model.quantization_bits
            )
    
    def clear_cache(self):
        self.model_cache.clear()
        self.logger.info("Model cache cleared")
    
    def get_cached_models(self) -> Dict[str, Any]:
        return {
            "cached_models": list(self.model_cache.keys()),
            "cache_size": len(self.model_cache)
        }
