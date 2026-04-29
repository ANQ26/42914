import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from src.utils.config_loader import get_config
from src.utils.logger import get_logger

from .model_loader import ModelLoader


class LocalDeploymentManager:
    def __init__(self):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.model_loader = ModelLoader()
        self.device = self.model_loader.device
        
        self._initialized = False
        self._models_loaded: Dict[str, Any] = {}
    
    def check_system_requirements(self) -> Dict[str, Any]:
        self.logger.info("Checking system requirements for local deployment...")
        
        requirements = {
            "os": platform.system(),
            "os_version": platform.version(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
            "mps_available": hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False,
            "recommended_device": self._get_recommended_device(),
            "has_gpu_acceleration": False
        }
        
        if requirements["cuda_available"]:
            requirements["has_gpu_acceleration"] = True
            requirements["gpu_info"] = self._get_cuda_info()
        elif requirements["mps_available"]:
            requirements["has_gpu_acceleration"] = True
        
        self.logger.info(f"System requirements check completed: {requirements}")
        return requirements
    
    def _get_recommended_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def _get_cuda_info(self) -> Dict[str, Any]:
        info = {}
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                device_name = torch.cuda.get_device_name(i)
                device_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
                info[f"cuda:{i}"] = {
                    "name": device_name,
                    "memory_gb": round(device_memory, 2)
                }
        return info
    
    def check_model_files(self, model_path: str) -> Dict[str, bool]:
        self.logger.info(f"Checking model files at: {model_path}")
        
        required_files = [
            "config.json",
            "pytorch_model.bin",
            "tokenizer_config.json",
            "vocab.txt"
        ]
        
        alternative_files = {
            "pytorch_model.bin": ["model.safetensors", "pytorch_model.bin.index.json"],
            "vocab.txt": ["vocab.json", "merges.txt", "tokenizer.json"]
        }
        
        model_path = Path(model_path)
        file_status = {}
        
        for req_file in required_files:
            file_exists = (model_path / req_file).exists()
            
            if not file_exists and req_file in alternative_files:
                for alt_file in alternative_files[req_file]:
                    if (model_path / alt_file).exists():
                        file_exists = True
                        break
            
            file_status[req_file] = file_exists
        
        all_required = all(file_status.values())
        self.logger.info(f"Model files check: {'PASSED' if all_required else 'FAILED'}")
        
        return file_status
    
    def prepare_local_model(
        self,
        source_model_name: str,
        output_path: str,
        quantization_bits: int = 4,
        model_type: str = "base",
        num_labels: Optional[int] = None
    ) -> Dict[str, Any]:
        self.logger.info(f"Preparing local model from {source_model_name} to {output_path}")
        
        from .model_quantizer import ModelQuantizer
        
        quantizer = ModelQuantizer(device=self.device)
        
        try:
            model, tokenizer = quantizer.auto_quantize(
                model_name_or_path=source_model_name,
                model_type=model_type,
                num_labels=num_labels,
                target_bits=quantization_bits
            )
            
            os.makedirs(output_path, exist_ok=True)
            
            model.save_pretrained(output_path)
            tokenizer.save_pretrained(output_path)
            
            model_size = quantizer.get_model_size(model)
            
            result = {
                "success": True,
                "source_model": source_model_name,
                "output_path": output_path,
                "quantization_bits": quantization_bits,
                "model_size_mb": model_size,
                "message": f"Model prepared successfully at {output_path}"
            }
            
            self.logger.info(f"Local model preparation completed: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to prepare local model: {e}")
            return {
                "success": False,
                "source_model": source_model_name,
                "output_path": output_path,
                "error": str(e),
                "message": f"Model preparation failed: {e}"
            }
    
    def initialize_local_deployment(
        self,
        emotion_model_path: Optional[str] = None,
        embedding_model_path: Optional[str] = None,
        use_quantization: bool = True
    ) -> Dict[str, Any]:
        self.logger.info("Initializing local deployment...")
        
        results = {
            "system_check": self.check_system_requirements(),
            "models_loaded": {},
            "success": True,
            "errors": []
        }
        
        try:
            self.logger.info("Loading emotion recognition model...")
            emotion_model, emotion_tokenizer = self.model_loader.load_for_emotion_recognition(
                emotion_model_path,
                use_quantization=use_quantization
            )
            self._models_loaded["emotion"] = {
                "model": emotion_model,
                "tokenizer": emotion_tokenizer
            }
            results["models_loaded"]["emotion"] = "SUCCESS"
            
        except Exception as e:
            self.logger.error(f"Failed to load emotion model: {e}")
            results["models_loaded"]["emotion"] = f"FAILED: {e}"
            results["errors"].append(f"Emotion model: {e}")
            results["success"] = False
        
        try:
            self.logger.info("Loading sentence embedding model...")
            embedding_model, embedding_tokenizer = self.model_loader.load_for_sentence_embeddings(
                embedding_model_path,
                use_quantization=use_quantization
            )
            self._models_loaded["embedding"] = {
                "model": embedding_model,
                "tokenizer": embedding_tokenizer
            }
            results["models_loaded"]["embedding"] = "SUCCESS"
            
        except Exception as e:
            self.logger.error(f"Failed to load embedding model: {e}")
            results["models_loaded"]["embedding"] = f"FAILED: {e}"
            results["errors"].append(f"Embedding model: {e}")
        
        self._initialized = True
        self.logger.info(f"Local deployment initialization completed: {'SUCCESS' if results['success'] else 'PARTIAL'}")
        
        return results
    
    def test_inference(self, test_text: str = "Hello, how are you feeling today?") -> Dict[str, Any]:
        if not self._initialized:
            return {
                "success": False,
                "error": "Local deployment not initialized. Call initialize_local_deployment() first."
            }
        
        self.logger.info("Running inference test...")
        
        results = {
            "test_text": test_text,
            "tests": {},
            "success": True
        }
        
        if "emotion" in self._models_loaded:
            try:
                model = self._models_loaded["emotion"]["model"]
                tokenizer = self._models_loaded["emotion"]["tokenizer"]
                
                inputs = tokenizer(
                    test_text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    logits = outputs.logits
                    probabilities = torch.softmax(logits, dim=1)
                
                results["tests"]["emotion_model"] = {
                    "success": True,
                    "output_shape": list(logits.shape),
                    "probabilities": probabilities.cpu().numpy().tolist()[0]
                }
                
            except Exception as e:
                self.logger.error(f"Emotion model inference test failed: {e}")
                results["tests"]["emotion_model"] = {
                    "success": False,
                    "error": str(e)
                }
                results["success"] = False
        
        if "embedding" in self._models_loaded:
            try:
                model = self._models_loaded["embedding"]["model"]
                tokenizer = self._models_loaded["embedding"]["tokenizer"]
                
                inputs = tokenizer(
                    test_text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = model(**inputs)
                    last_hidden = outputs.last_hidden_state
                    embedding = last_hidden.mean(dim=1)
                
                results["tests"]["embedding_model"] = {
                    "success": True,
                    "embedding_shape": list(embedding.shape),
                    "embedding_mean": float(embedding.mean().cpu())
                }
                
            except Exception as e:
                self.logger.error(f"Embedding model inference test failed: {e}")
                results["tests"]["embedding_model"] = {
                    "success": False,
                    "error": str(e)
                }
                results["success"] = False
        
        self.logger.info(f"Inference test completed: {'SUCCESS' if results['success'] else 'FAILED'}")
        return results
    
    def get_deployment_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "device": self.device,
            "loaded_models": list(self._models_loaded.keys()),
            "system_info": self.check_system_requirements() if self._initialized else None
        }
    
    def shutdown(self):
        self.logger.info("Shutting down local deployment...")
        
        self.model_loader.clear_cache()
        self._models_loaded.clear()
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._initialized = False
        self.logger.info("Local deployment shutdown completed")
