import re
from typing import Any, Dict, List, Optional, Pattern, Tuple

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class DataAnonymizer:
    def __init__(self):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self._patterns: Dict[str, Pattern] = self._compile_patterns()
        self._replacements: Dict[str, str] = {
            "email": "[EMAIL]",
            "phone": "[PHONE]",
            "name": "[NAME]",
            "location": "[LOCATION]",
            "date": "[DATE]",
            "time": "[TIME]",
            "id_number": "[ID]",
            "ip_address": "[IP]",
            "url": "[URL]",
            "credit_card": "[CREDIT_CARD]",
            "ssn": "[SSN]"
        }
    
    def _compile_patterns(self) -> Dict[str, Pattern]:
        patterns = {
            "email": re.compile(
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
                re.IGNORECASE
            ),
            "phone": re.compile(
                r'(\+?\d{1,3}[-.\s]?)?(\(?\d{2,4}\)?[-.\s]?)?\d{3,4}[-.\s]?\d{4}',
                re.IGNORECASE
            ),
            "ip_address": re.compile(
                r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b',
                re.IGNORECASE
            ),
            "url": re.compile(
                r'https?://(?:[-\w.]|%[\da-fA-F]{2})+(?:/(?:[-\w._~:/?#[\]@!$&\'()*+,;=%]|%[\da-fA-F]{2})*)?',
                re.IGNORECASE
            ),
            "date": re.compile(
                r'\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b',
                re.IGNORECASE
            ),
            "time": re.compile(
                r'\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|am|pm)?\b',
                re.IGNORECASE
            ),
            "credit_card": re.compile(
                r'\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{16}\b',
                re.IGNORECASE
            ),
            "ssn": re.compile(
                r'\b\d{3}[-]?\d{2}[-]?\d{4}\b',
                re.IGNORECASE
            )
        }
        
        return patterns
    
    def anonymize_email(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        matches = []
        
        def replace_email(match: re.Match) -> str:
            original = match.group(0)
            matches.append({
                "type": "email",
                "original": original,
                "replacement": self._replacements["email"],
                "position": match.span()
            })
            return self._replacements["email"]
        
        anonymized_text = self._patterns["email"].sub(replace_email, text)
        return anonymized_text, matches
    
    def anonymize_phone(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        matches = []
        
        def replace_phone(match: re.Match) -> str:
            original = match.group(0)
            if len(original.replace('-', '').replace(' ', '').replace('(', '').replace(')', '')) < 7:
                return original
            
            matches.append({
                "type": "phone",
                "original": original,
                "replacement": self._replacements["phone"],
                "position": match.span()
            })
            return self._replacements["phone"]
        
        anonymized_text = self._patterns["phone"].sub(replace_phone, text)
        return anonymized_text, matches
    
    def anonymize_ip(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        matches = []
        
        def replace_ip(match: re.Match) -> str:
            original = match.group(0)
            matches.append({
                "type": "ip_address",
                "original": original,
                "replacement": self._replacements["ip_address"],
                "position": match.span()
            })
            return self._replacements["ip_address"]
        
        anonymized_text = self._patterns["ip_address"].sub(replace_ip, text)
        return anonymized_text, matches
    
    def anonymize_url(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        matches = []
        
        def replace_url(match: re.Match) -> str:
            original = match.group(0)
            matches.append({
                "type": "url",
                "original": original,
                "replacement": self._replacements["url"],
                "position": match.span()
            })
            return self._replacements["url"]
        
        anonymized_text = self._patterns["url"].sub(replace_url, text)
        return anonymized_text, matches
    
    def anonymize_credit_card(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        matches = []
        
        def replace_credit_card(match: re.Match) -> str:
            original = match.group(0)
            clean_number = re.sub(r'[-\s]', '', original)
            if len(clean_number) != 16:
                return original
            
            matches.append({
                "type": "credit_card",
                "original": original,
                "replacement": self._replacements["credit_card"],
                "position": match.span()
            })
            return self._replacements["credit_card"]
        
        anonymized_text = self._patterns["credit_card"].sub(replace_credit_card, text)
        return anonymized_text, matches
    
    def anonymize_date(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        matches = []
        
        def replace_date(match: re.Match) -> str:
            original = match.group(0)
            matches.append({
                "type": "date",
                "original": original,
                "replacement": self._replacements["date"],
                "position": match.span()
            })
            return self._replacements["date"]
        
        anonymized_text = self._patterns["date"].sub(replace_date, text)
        return anonymized_text, matches
    
    def anonymize_time(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        matches = []
        
        def replace_time(match: re.Match) -> str:
            original = match.group(0)
            matches.append({
                "type": "time",
                "original": original,
                "replacement": self._replacements["time"],
                "position": match.span()
            })
            return self._replacements["time"]
        
        anonymized_text = self._patterns["time"].sub(replace_time, text)
        return anonymized_text, matches
    
    def anonymize_text(
        self,
        text: str,
        categories: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        if categories is None:
            categories = [
                "email", "phone", "ip_address", "url", 
                "credit_card", "date", "time"
            ]
        
        all_matches = []
        anonymized_text = text
        
        for category in categories:
            if category == "email":
                anonymized_text, matches = self.anonymize_email(anonymized_text)
                all_matches.extend(matches)
            elif category == "phone":
                anonymized_text, matches = self.anonymize_phone(anonymized_text)
                all_matches.extend(matches)
            elif category == "ip_address":
                anonymized_text, matches = self.anonymize_ip(anonymized_text)
                all_matches.extend(matches)
            elif category == "url":
                anonymized_text, matches = self.anonymize_url(anonymized_text)
                all_matches.extend(matches)
            elif category == "credit_card":
                anonymized_text, matches = self.anonymize_credit_card(anonymized_text)
                all_matches.extend(matches)
            elif category == "date":
                anonymized_text, matches = self.anonymize_date(anonymized_text)
                all_matches.extend(matches)
            elif category == "time":
                anonymized_text, matches = self.anonymize_time(anonymized_text)
                all_matches.extend(matches)
        
        return {
            "original_text": text,
            "anonymized_text": anonymized_text,
            "matches": all_matches,
            "total_anonymized": len(all_matches),
            "categories_used": categories
        }
    
    def mask_partial(self, text: str, visible_chars: int = 4, mask_char: str = '*') -> str:
        if len(text) <= visible_chars:
            return mask_char * len(text)
        
        visible = text[:visible_chars]
        masked = mask_char * (len(text) - visible_chars)
        return visible + masked
    
    def mask_email(self, email: str) -> str:
        try:
            local, domain = email.split('@')
            
            if len(local) > 2:
                masked_local = local[0] + '*' * (len(local) - 2) + local[-1]
            else:
                masked_local = '*' * len(local)
            
            return f"{masked_local}@{domain}"
            
        except:
            return self._replacements["email"]
    
    def mask_phone(self, phone: str) -> str:
        digits = re.sub(r'[^\d]', '', phone)
        
        if len(digits) < 7:
            return self._replacements["phone"]
        
        if len(digits) >= 10:
            masked = digits[:3] + '****' + digits[-4:]
        else:
            masked = digits[:2] + '****' + digits[-2:]
        
        return masked
    
    def generate_pseudonym(self, seed: str, length: int = 8) -> str:
        import hashlib
        
        hash_obj = hashlib.sha256(seed.encode())
        hash_hex = hash_obj.hexdigest()
        
        prefixes = ["User", "Person", "Individual", "Subject", "Case"]
        import random
        random.seed(int(hash_hex[:8], 16))
        prefix = random.choice(prefixes)
        
        suffix = hash_hex[:length].upper()
        
        return f"{prefix}_{suffix}"
    
    def anonymize_dictionary(
        self,
        data: Dict[str, Any],
        sensitive_fields: List[str]
    ) -> Dict[str, Any]:
        anonymized = {}
        
        for key, value in data.items():
            if key in sensitive_fields:
                if isinstance(value, str):
                    if '@' in value and '.' in value:
                        anonymized[key] = self.mask_email(value)
                    elif re.match(r'^[\d\s\-\+\(\)]+$', value):
                        anonymized[key] = self.mask_phone(value)
                    else:
                        anonymized[key] = self.generate_pseudonym(value)
                else:
                    anonymized[key] = self._replacements.get(str(type(value)), "[MASKED]")
            elif isinstance(value, dict):
                anonymized[key] = self.anonymize_dictionary(value, sensitive_fields)
            elif isinstance(value, list):
                anonymized[key] = [
                    self.anonymize_dictionary(item, sensitive_fields) if isinstance(item, dict)
                    else (self.anonymize_text(item)["anonymized_text"] if isinstance(item, str) else item)
                    for item in value
                ]
            else:
                anonymized[key] = value
        
        return anonymized
    
    def get_anonymization_statistics(
        self,
        original_text: str,
        anonymized_text: str
    ) -> Dict[str, Any]:
        original_words = original_text.split()
        anonymized_words = anonymized_text.split()
        
        replacement_count = sum(
            1 for word in anonymized_words if word.startswith('[') and word.endswith(']')
        )
        
        total_words = len(original_words)
        anonymized_ratio = replacement_count / total_words if total_words > 0 else 0
        
        return {
            "original_word_count": total_words,
            "anonymized_count": replacement_count,
            "anonymized_ratio": round(anonymized_ratio, 4),
            "preservation_ratio": round(1 - anonymized_ratio, 4)
        }
