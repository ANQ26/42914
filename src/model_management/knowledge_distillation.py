import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import Dataset
from torch.optim import AdamW
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class KnowledgeDistillationTrainer:
    def __init__(
        self,
        teacher_model_name: Optional[str] = None,
        student_model_name: Optional[str] = None,
        device: Optional[str] = None,
        temperature: float = 2.0,
        alpha: float = 0.7
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.teacher_model_name = teacher_model_name or self.config.model.distillation_teacher_model
        self.student_model_name = student_model_name
        
        self.temperature = temperature
        self.alpha = alpha
        
        self.teacher_model: Optional[nn.Module] = None
        self.student_model: Optional[nn.Module] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        
        self._initialized = False
    
    def initialize(
        self,
        num_labels: int = 7,
        model_type: str = "classification"
    ) -> bool:
        if self._initialized:
            return True
        
        try:
            self.logger.info("Initializing teacher and student models for distillation...")
            
            if os.path.exists(self.teacher_model_name):
                self.logger.info(f"Loading teacher model from {self.teacher_model_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.teacher_model_name)
                
                if model_type == "classification":
                    self.teacher_model = AutoModelForSequenceClassification.from_pretrained(
                        self.teacher_model_name
                    )
                else:
                    self.teacher_model = AutoModel.from_pretrained(self.teacher_model_name)
            else:
                self.logger.warning(f"Teacher model not found at {self.teacher_model_name}, using default")
                default_teacher = "distilbert-base-uncased-finetuned-sst-2-english"
                self.tokenizer = AutoTokenizer.from_pretrained(default_teacher)
                self.teacher_model = AutoModelForSequenceClassification.from_pretrained(default_teacher)
            
            if self.student_model_name and os.path.exists(self.student_model_name):
                self.logger.info(f"Loading student model from {self.student_model_name}")
                if model_type == "classification":
                    self.student_model = AutoModelForSequenceClassification.from_pretrained(
                        self.student_model_name,
                        num_labels=num_labels
                    )
                else:
                    self.student_model = AutoModel.from_pretrained(self.student_model_name)
            else:
                self.logger.info("Creating smaller student model...")
                if model_type == "classification":
                    self.student_model = AutoModelForSequenceClassification.from_pretrained(
                        "distilbert-base-uncased",
                        num_labels=num_labels
                    )
                else:
                    self.student_model = AutoModel.from_pretrained("distilbert-base-uncased")
            
            self.teacher_model.to(self.device)
            self.student_model.to(self.device)
            
            self.teacher_model.eval()
            self.student_model.train()
            
            self._initialized = True
            self.logger.info("Knowledge distillation models initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize distillation models: {e}")
            return False
    
    def _compute_distillation_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 2.0,
        alpha: float = 0.7
    ) -> torch.Tensor:
        soft_targets = F.softmax(teacher_logits / temperature, dim=-1)
        log_soft_student = F.log_softmax(student_logits / temperature, dim=-1)
        
        distillation_loss = F.kl_div(
            log_soft_student,
            soft_targets,
            reduction="batchmean"
        ) * (temperature ** 2)
        
        if labels is not None:
            student_loss = F.cross_entropy(student_logits, labels)
            total_loss = alpha * distillation_loss + (1 - alpha) * student_loss
        else:
            total_loss = distillation_loss
        
        return total_loss
    
    def train_distillation(
        self,
        train_dataset: Dataset,
        num_epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 100,
        max_length: int = 128
    ) -> Dict[str, List[float]]:
        if not self._initialized:
            raise RuntimeError("Models not initialized. Call initialize() first.")
        
        self.logger.info("Starting knowledge distillation training...")
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                padding="max_length",
                truncation=True,
                max_length=max_length
            )
        
        tokenized_dataset = train_dataset.map(tokenize_function, batched=True)
        tokenized_dataset.set_format(
            "torch",
            columns=["input_ids", "attention_mask", "label"]
        )
        
        from torch.utils.data import DataLoader
        
        dataloader = DataLoader(
            tokenized_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        
        optimizer = AdamW(self.student_model.parameters(), lr=learning_rate)
        
        total_steps = len(dataloader) * num_epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        training_stats = {
            "loss": [],
            "distillation_loss": [],
            "student_loss": []
        }
        
        for epoch in range(num_epochs):
            self.student_model.train()
            total_loss = 0.0
            
            for step, batch in enumerate(dataloader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch.get("label")
                if labels is not None:
                    labels = labels.to(self.device)
                
                with torch.no_grad():
                    teacher_outputs = self.teacher_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask
                    )
                    teacher_logits = teacher_outputs.logits
                
                student_outputs = self.student_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                student_logits = student_outputs.logits
                
                loss = self._compute_distillation_loss(
                    student_logits=student_logits,
                    teacher_logits=teacher_logits,
                    labels=labels,
                    temperature=self.temperature,
                    alpha=self.alpha
                )
                
                total_loss += loss.item()
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), 1.0)
                
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                if (step + 1) % 10 == 0:
                    self.logger.info(
                        f"Epoch {epoch + 1}/{num_epochs}, Step {step + 1}/{len(dataloader)}, "
                        f"Loss: {loss.item():.4f}"
                    )
            
            avg_loss = total_loss / len(dataloader)
            training_stats["loss"].append(avg_loss)
            
            self.logger.info(f"Epoch {epoch + 1}/{num_epochs} completed. Average Loss: {avg_loss:.4f}")
        
        self.logger.info("Knowledge distillation training completed")
        return training_stats
    
    def save_student_model(self, output_path: str) -> bool:
        if not self._initialized or self.student_model is None:
            self.logger.error("Student model not initialized")
            return False
        
        try:
            os.makedirs(output_path, exist_ok=True)
            
            self.student_model.save_pretrained(output_path)
            if self.tokenizer:
                self.tokenizer.save_pretrained(output_path)
            
            self.logger.info(f"Student model saved to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save student model: {e}")
            return False
    
    def get_student_model(self) -> Optional[nn.Module]:
        return self.student_model
    
    def evaluate_distillation(
        self,
        eval_dataset: Dataset,
        batch_size: int = 16,
        max_length: int = 128
    ) -> Dict[str, float]:
        if not self._initialized:
            raise RuntimeError("Models not initialized. Call initialize() first.")
        
        self.logger.info("Evaluating distilled model...")
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                padding="max_length",
                truncation=True,
                max_length=max_length
            )
        
        tokenized_dataset = eval_dataset.map(tokenize_function, batched=True)
        tokenized_dataset.set_format(
            "torch",
            columns=["input_ids", "attention_mask", "label"]
        )
        
        from torch.utils.data import DataLoader
        
        dataloader = DataLoader(
            tokenized_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        self.student_model.eval()
        self.teacher_model.eval()
        
        total_correct_student = 0
        total_correct_teacher = 0
        total_samples = 0
        total_kl_div = 0.0
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch.get("label")
                if labels is not None:
                    labels = labels.to(self.device)
                
                student_outputs = self.student_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                student_logits = student_outputs.logits
                student_preds = torch.argmax(student_logits, dim=-1)
                
                teacher_outputs = self.teacher_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                teacher_logits = teacher_outputs.logits
                teacher_preds = torch.argmax(teacher_logits, dim=-1)
                
                if labels is not None:
                    total_correct_student += (student_preds == labels).sum().item()
                    total_correct_teacher += (teacher_preds == labels).sum().item()
                
                student_probs = F.softmax(student_logits / self.temperature, dim=-1)
                teacher_probs = F.softmax(teacher_logits / self.temperature, dim=-1)
                
                kl_div = F.kl_div(
                    F.log_softmax(student_logits / self.temperature, dim=-1),
                    teacher_probs,
                    reduction="batchmean"
                )
                total_kl_div += kl_div.item()
                
                total_samples += input_ids.size(0)
        
        results = {
            "student_accuracy": total_correct_student / total_samples if total_samples > 0 else 0.0,
            "teacher_accuracy": total_correct_teacher / total_samples if total_samples > 0 else 0.0,
            "avg_kl_divergence": total_kl_div / len(dataloader),
            "accuracy_relative_to_teacher": (
                (total_correct_student / total_samples) / (total_correct_teacher / total_samples)
                if total_correct_teacher > 0 else 0.0
            )
        }
        
        self.logger.info(f"Distillation evaluation results: {results}")
        return results
