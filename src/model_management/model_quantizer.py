import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class ModelQuantizer:
    def __init__(self, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.quantization_bits = self.config.model.quantization_bits
        
    def quantize_model_dynamic(
        self,
        model: PreTrainedModel,
        quantization_bits: int = 8
    ) -> PreTrainedModel:
        self.logger.info(f"Applying dynamic quantization ({quantization_bits}-bit) to model...")
        
        try:
            from torch.ao.quantization import (
                default_dynamic_qconfig,
                float16_dynamic_qconfig,
                get_default_dynamic_qconfig,
                quantize_dynamic,
            )
            
            model.eval()
            
            if quantization_bits == 16:
                quantized_model = quantize_dynamic(
                    model,
                    qconfig=float16_dynamic_qconfig,
                )
            elif quantization_bits == 8:
                quantized_model = quantize_dynamic(
                    model,
                    {torch.nn.Linear},
                    dtype=torch.qint8
                )
            else:
                self.logger.warning(f"Unsupported quantization bits: {quantization_bits}, using 8-bit")
                quantized_model = quantize_dynamic(
                    model,
                    {torch.nn.Linear},
                    dtype=torch.qint8
                )
            
            self.logger.info("Dynamic quantization completed successfully")
            return quantized_model
            
        except Exception as e:
            self.logger.error(f"Dynamic quantization failed: {e}")
            return model
    
    def quantize_model_4bit(
        self,
        model_name_or_path: str,
        model_type: str = "base",
        num_labels: Optional[int] = None
    ) -> PreTrainedModel:
        self.logger.info(f"Applying 4-bit quantization to model from {model_name_or_path}...")
        
        try:
            from transformers import BitsAndBytesConfig
            
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            
            if model_type == "classification":
                model = AutoModelForSequenceClassification.from_pretrained(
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
            
            self.logger.info("4-bit quantization completed successfully")
            return model
            
        except ImportError:
            self.logger.warning("bitsandbytes not available, falling back to dynamic quantization")
            return self._load_and_quantize_dynamic(model_name_or_path, model_type, num_labels)
        except Exception as e:
            self.logger.error(f"4-bit quantization failed: {e}")
            return self._load_and_quantize_dynamic(model_name_or_path, model_type, num_labels)
    
    def _load_and_quantize_dynamic(
        self,
        model_name_or_path: str,
        model_type: str = "base",
        num_labels: Optional[int] = None
    ) -> PreTrainedModel:
        self.logger.info(f"Loading model from {model_name_or_path} for dynamic quantization...")
        
        if model_type == "classification":
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name_or_path,
                num_labels=num_labels
            )
        else:
            model = AutoModel.from_pretrained(model_name_or_path)
        
        return self.quantize_model_dynamic(model, 8)
    
    def quantize_model_8bit(
        self,
        model_name_or_path: str,
        model_type: str = "base",
        num_labels: Optional[int] = None
    ) -> PreTrainedModel:
        self.logger.info(f"Applying 8-bit quantization to model from {model_name_or_path}...")
        
        try:
            from transformers import BitsAndBytesConfig
            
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
            else:
                model = AutoModel.from_pretrained(
                    model_name_or_path,
                    quantization_config=bnb_config,
                    device_map="auto"
                )
            
            self.logger.info("8-bit quantization completed successfully")
            return model
            
        except ImportError:
            self.logger.warning("bitsandbytes not available, falling back to dynamic quantization")
            return self._load_and_quantize_dynamic(model_name_or_path, model_type, num_labels)
        except Exception as e:
            self.logger.error(f"8-bit quantization failed: {e}")
            return self._load_and_quantize_dynamic(model_name_or_path, model_type, num_labels)
    
    def auto_quantize(
        self,
        model_name_or_path: str,
        model_type: str = "base",
        num_labels: Optional[int] = None,
        target_bits: Optional[int] = None
    ) -> tuple:
        target_bits = target_bits or self.quantization_bits
        
        self.logger.info(f"Auto-quantizing model to {target_bits}-bit...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        
        if target_bits == 4:
            model = self.quantize_model_4bit(model_name_or_path, model_type, num_labels)
        elif target_bits == 8:
            model = self.quantize_model_8bit(model_name_or_path, model_type, num_labels)
        elif target_bits == 16:
            model = self._load_and_quantize_dynamic(model_name_or_path, model_type, num_labels)
        else:
            self.logger.warning(f"Unsupported quantization bits: {target_bits}, using 8-bit")
            model = self.quantize_model_8bit(model_name_or_path, model_type, num_labels)
        
        return model, tokenizer
    
    def save_quantized_model(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        output_path: str
    ) -> bool:
        try:
            os.makedirs(output_path, exist_ok=True)
            
            model.save_pretrained(output_path)
            tokenizer.save_pretrained(output_path)
            
            self.logger.info(f"Quantized model saved to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save quantized model: {e}")
            return False
    
    def get_model_size(self, model: PreTrainedModel) -> Dict[str, float]:
        param_size = 0
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
        
        buffer_size = 0
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
        
        size_all_mb = (param_size + buffer_size) / 1024**2
        
        return {
            "parameters_mb": param_size / 1024**2,
            "buffers_mb": buffer_size / 1024**2,
            "total_mb": size_all_mb
        }
    
    def compare_model_sizes(
        self,
        original_model: PreTrainedModel,
        quantized_model: PreTrainedModel
    ) -> Dict[str, Any]:
        original_size = self.get_model_size(original_model)
        quantized_size = self.get_model_size(quantized_model)
        
        reduction = {
            "parameters": (original_size["parameters_mb"] - quantized_size["parameters_mb"]) / original_size["parameters_mb"] * 100 if original_size["parameters_mb"] > 0 else 0,
            "total": (original_size["total_mb"] - quantized_size["total_mb"]) / original_size["total_mb"] * 100 if original_size["total_mb"] > 0 else 0
        }
        
        return {
            "original_size_mb": original_size,
            "quantized_size_mb": quantized_size,
            "size_reduction_percent": reduction
        }
