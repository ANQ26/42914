import os
from typing import Dict, List, Optional, Tuple

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class SemanticRoleLabeler:
    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.model_path = model_path or self.config.model.quantized_model_path
        
        self.model: Optional[PreTrainedModel] = None
        self.tokenizer: Optional[PreTrainedTokenizer] = None
        self._initialized = False
        
        self.core_roles = {
            "ARG0": "Agent/Experiencer",
            "ARG1": "Patient/Theme",
            "ARG2": "Instrument/Beneficiary/Attribute",
            "ARG3": "Starting point",
            "ARG4": "Ending point",
            "ARGM-LOC": "Location",
            "ARGM-TMP": "Time",
            "ARGM-CAU": "Cause",
            "ARGM-PRP": "Purpose",
            "ARGM-MNR": "Manner",
            "ARGM-ADV": "Adverbial",
            "ARGM-DIS": "Discourse marker",
            "ARGM-MOD": "Modal verb",
            "ARGM-NEG": "Negation marker"
        }
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        try:
            if os.path.exists(self.model_path):
                self.logger.info(f"Loading SRL model from {self.model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                self.model = AutoModelForTokenClassification.from_pretrained(self.model_path)
            else:
                self.logger.warning(f"Model path {self.model_path} not found, using default model")
                default_model = "facebook/bart-base"
                self.tokenizer = AutoTokenizer.from_pretrained(default_model)
                self.model = AutoModelForTokenClassification.from_pretrained(
                    default_model,
                    num_labels=len(self.core_roles) + 1
                )
            
            self.model.to(self.device)
            self.model.eval()
            self._initialized = True
            self.logger.info("Semantic role labeler initialized successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to initialize semantic role labeler: {e}")
            return False
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        if not self._initialized:
            self.initialize()
        
        try:
            entities = {
                "agents": [],
                "patients": [],
                "locations": [],
                "times": [],
                "causes": [],
                "purposes": []
            }
            
            simple_entities = self._rule_based_entity_extraction(text)
            entities.update(simple_entities)
            
            self.logger.debug(f"Entity extraction result: {entities}")
            return entities
            
        except Exception as e:
            self.logger.error(f"Entity extraction failed: {e}")
            return {"agents": [], "patients": [], "locations": [], "times": [], "causes": [], "purposes": [], "error": str(e)}
    
    def _rule_based_entity_extraction(self, text: str) -> Dict[str, List[str]]:
        entities = {
            "agents": [],
            "patients": [],
            "locations": [],
            "times": [],
            "causes": [],
            "purposes": []
        }
        
        import re
        
        first_person_patterns = [r'\bi\b', r'\bme\b', r'\bmy\b', r'\bmyself\b']
        for pattern in first_person_patterns:
            if re.search(pattern, text.lower()):
                entities["agents"].append("speaker")
                break
        
        second_person_patterns = [r'\byou\b', r'\byour\b', r'\byourself\b']
        for pattern in second_person_patterns:
            if re.search(pattern, text.lower()):
                entities["agents"].append("listener")
                break
        
        location_keywords = ["at", "in", "on", "near", "by", "from", "to"]
        time_keywords = ["today", "tomorrow", "yesterday", "now", "then", "morning", "afternoon", "evening", "night"]
        cause_keywords = ["because", "since", "as", "due to", "on account of"]
        purpose_keywords = ["to", "in order to", "so that", "for the purpose of"]
        
        words = text.split()
        for i, word in enumerate(words):
            word_lower = word.lower().strip(",.?!;:")
            
            if word_lower in time_keywords:
                entities["times"].append(word_lower)
            
            if i > 0:
                prev_word = words[i-1].lower().strip(",.?!;:")
                
                if prev_word in location_keywords and word_lower not in ["the", "a", "an", "my", "your", "his", "her", "its"]:
                    entities["locations"].append(word_lower)
                
                if prev_word in cause_keywords:
                    entities["causes"].append(word_lower)
                
                if prev_word == "for" or prev_word in purpose_keywords:
                    entities["purposes"].append(word_lower)
        
        entities = {k: list(set(v)) for k, v in entities.items()}
        
        return entities
    
    def extract_predicates(self, text: str) -> List[Dict[str, any]]:
        if not self._initialized:
            self.initialize()
        
        try:
            predicates = []
            
            import re
            import nltk
            from nltk.tokenize import word_tokenize
            from nltk.tag import pos_tag
            
            try:
                nltk.data.find('tokenizers/punkt')
                nltk.data.find('taggers/averaged_perceptron_tagger')
            except LookupError:
                nltk.download('punkt')
                nltk.download('averaged_perceptron_tagger')
            
            words = word_tokenize(text)
            tagged = pos_tag(words)
            
            for i, (word, tag) in enumerate(tagged):
                if tag.startswith('VB'):
                    predicates.append({
                        "predicate": word,
                        "position": i,
                        "tag": tag,
                        "arguments": self._extract_arguments_for_predicate(text, i, words)
                    })
            
            self.logger.debug(f"Predicate extraction result: {predicates}")
            return predicates
            
        except Exception as e:
            self.logger.error(f"Predicate extraction failed: {e}")
            return []
    
    def _extract_arguments_for_predicate(self, text: str, predicate_pos: int, words: List[str]) -> Dict[str, str]:
        arguments = {}
        
        if predicate_pos > 0:
            before_predicate = " ".join(words[:predicate_pos])
            arguments["before_context"] = before_predicate
        
        if predicate_pos < len(words) - 1:
            after_predicate = " ".join(words[predicate_pos+1:])
            arguments["after_context"] = after_predicate
        
        return arguments
    
    def label_roles(self, text: str) -> Dict[str, any]:
        if not self._initialized:
            self.initialize()
        
        try:
            entities = self.extract_entities(text)
            predicates = self.extract_predicates(text)
            
            result = {
                "text": text,
                "entities": entities,
                "predicates": predicates,
                "semantic_summary": self._generate_semantic_summary(entities, predicates)
            }
            
            self.logger.debug(f"Semantic role labeling result: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Semantic role labeling failed: {e}")
            return {
                "text": text,
                "entities": {},
                "predicates": [],
                "semantic_summary": "",
                "error": str(e)
            }
    
    def _generate_semantic_summary(self, entities: Dict[str, List[str]], predicates: List[Dict[str, any]]) -> str:
        summary_parts = []
        
        if entities.get("agents"):
            summary_parts.append(f"Agents: {', '.join(entities['agents'])}")
        
        if predicates:
            predicate_words = [p["predicate"] for p in predicates]
            summary_parts.append(f"Actions: {', '.join(predicate_words)}")
        
        if entities.get("patients"):
            summary_parts.append(f"Patients: {', '.join(entities['patients'])}")
        
        if entities.get("times"):
            summary_parts.append(f"Time: {', '.join(entities['times'])}")
        
        if entities.get("locations"):
            summary_parts.append(f"Location: {', '.join(entities['locations'])}")
        
        return " | ".join(summary_parts) if summary_parts else "No significant semantic elements identified"
    
    def analyze_batch(self, texts: List[str]) -> List[Dict[str, any]]:
        results = []
        for text in texts:
            results.append(self.label_roles(text))
        return results
