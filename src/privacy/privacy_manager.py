import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

from src.utils.config_loader import get_config
from src.utils.logger import get_logger

from .data_anonymization import DataAnonymizer
from .data_encryption import DataEncryptor
from .data_retention import DataRetentionManager


class PrivacyManager:
    def __init__(
        self,
        encryption_enabled: Optional[bool] = None,
        anonymization_enabled: Optional[bool] = None,
        local_storage_only: Optional[bool] = None
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.encryption_enabled = (
            encryption_enabled if encryption_enabled is not None 
            else self.config.privacy.encryption_enabled
        )
        self.anonymization_enabled = (
            anonymization_enabled if anonymization_enabled is not None
            else self.config.privacy.anonymization_enabled
        )
        self.local_storage_only = (
            local_storage_only if local_storage_only is not None
            else self.config.privacy.local_storage_only
        )
        
        self.encryptor: Optional[DataEncryptor] = None
        self.anonymizer: Optional[DataAnonymizer] = None
        self.retention_manager: Optional[DataRetentionManager] = None
        
        self._audit_log: List[Dict[str, Any]] = []
        self._initialized = False
        
        self._initialize_components()
    
    def _initialize_components(self):
        if self._initialized:
            return
        
        try:
            if self.encryption_enabled:
                self.logger.info("Initializing encryption component...")
                self.encryptor = DataEncryptor()
            
            if self.anonymization_enabled:
                self.logger.info("Initializing anonymization component...")
                self.anonymizer = DataAnonymizer()
            
            self.logger.info("Initializing data retention manager...")
            self.retention_manager = DataRetentionManager()
            
            self._initialized = True
            self.logger.info("Privacy manager initialized successfully")
            
            self._log_audit_event(
                event_type="initialization",
                details={
                    "encryption_enabled": self.encryption_enabled,
                    "anonymization_enabled": self.anonymization_enabled,
                    "local_storage_only": self.local_storage_only
                }
            )
            
        except Exception as e:
            self.logger.error(f"Failed to initialize privacy manager: {e}")
            raise
    
    def _log_audit_event(
        self,
        event_type: str,
        details: Dict[str, Any],
        user_id: Optional[str] = None
    ):
        event = {
            "timestamp": datetime.now().isoformat(),
            "event_type": event_type,
            "user_id": user_id,
            "details": details
        }
        
        self._audit_log.append(event)
        
        if len(self._audit_log) > 1000:
            self._save_audit_log()
            self._audit_log = []
    
    def _save_audit_log(self):
        try:
            log_path = "data/audit_log.json"
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            
            existing_logs = []
            if os.path.exists(log_path):
                with open(log_path, 'r', encoding='utf-8') as f:
                    existing_logs = json.load(f)
            
            all_logs = existing_logs + self._audit_log
            
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(all_logs, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"Audit log saved to {log_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save audit log: {e}")
    
    def protect_sensitive_data(
        self,
        data: Union[str, Dict[str, Any]],
        user_id: Optional[str] = None,
        encrypt: bool = True,
        anonymize: bool = True
    ) -> Dict[str, Any]:
        self._log_audit_event(
            event_type="data_protection",
            details={"action": "protect", "encrypt": encrypt, "anonymize": anonymize},
            user_id=user_id
        )
        
        result = {
            "original_data": data,
            "protected_data": None,
            "encryption_applied": False,
            "anonymization_applied": False,
            "anonymization_matches": [],
            "errors": []
        }
        
        processed_data = data
        
        if anonymize and self.anonymization_enabled and self.anonymizer:
            if isinstance(processed_data, str):
                anonymization_result = self.anonymizer.anonymize_text(processed_data)
                processed_data = anonymization_result["anonymized_text"]
                result["anonymization_applied"] = True
                result["anonymization_matches"] = anonymization_result["matches"]
            elif isinstance(processed_data, dict):
                sensitive_fields = ["email", "phone", "name", "address", "id", "ssn", "credit_card"]
                processed_data = self.anonymizer.anonymize_dictionary(processed_data, sensitive_fields)
                result["anonymization_applied"] = True
        
        if encrypt and self.encryption_enabled and self.encryptor:
            try:
                if isinstance(processed_data, str):
                    encrypted = self.encryptor.encrypt(processed_data)
                else:
                    data_str = json.dumps(processed_data, ensure_ascii=False)
                    encrypted = self.encryptor.encrypt(data_str)
                
                result["protected_data"] = encrypted
                result["encryption_applied"] = True
                
            except Exception as e:
                self.logger.error(f"Encryption failed: {e}")
                result["errors"].append(f"Encryption failed: {str(e)}")
                result["protected_data"] = processed_data
        else:
            result["protected_data"] = processed_data
        
        return result
    
    def recover_protected_data(
        self,
        protected_data: Dict[str, Any],
        was_encrypted: bool = True,
        user_id: Optional[str] = None
    ) -> Dict[str, Any]:
        self._log_audit_event(
            event_type="data_recovery",
            details={"action": "recover", "was_encrypted": was_encrypted},
            user_id=user_id
        )
        
        result = {
            "protected_data": protected_data,
            "recovered_data": None,
            "decryption_applied": False,
            "errors": []
        }
        
        recovered_data = protected_data
        
        if was_encrypted and self.encryption_enabled and self.encryptor:
            try:
                if isinstance(protected_data, dict) and "ciphertext" in protected_data:
                    decrypted_bytes = self.encryptor.decrypt(protected_data)
                    
                    try:
                        recovered_data = json.loads(decrypted_bytes.decode('utf-8'))
                    except:
                        recovered_data = decrypted_bytes.decode('utf-8')
                    
                    result["decryption_applied"] = True
                    
            except Exception as e:
                self.logger.error(f"Decryption failed: {e}")
                result["errors"].append(f"Decryption failed: {str(e)}")
        
        result["recovered_data"] = recovered_data
        return result
    
    def mask_user_identifier(self, user_id: str) -> str:
        if self.anonymizer:
            return self.anonymizer.generate_pseudonym(user_id)
        
        import hashlib
        return hashlib.sha256(user_id.encode()).hexdigest()[:16]
    
    def validate_local_storage_compliance(self) -> Dict[str, Any]:
        self._log_audit_event(
            event_type="compliance_check",
            details={"check": "local_storage"}
        )
        
        result = {
            "local_storage_only_enabled": self.local_storage_only,
            "checks": {},
            "compliant": True,
            "warnings": []
        }
        
        import socket
        
        try:
            hostname = socket.gethostname()
            ip_addresses = socket.gethostbyname_ex(hostname)[2]
            
            local_ips = []
            external_ips = []
            
            for ip in ip_addresses:
                if ip.startswith('127.') or ip.startswith('192.168.') or ip.startswith('10.') or ip.startswith('172.'):
                    local_ips.append(ip)
                else:
                    external_ips.append(ip)
            
            result["checks"]["network"] = {
                "hostname": hostname,
                "local_ips": local_ips,
                "external_ips": external_ips
            }
            
            if self.local_storage_only and external_ips:
                result["warnings"].append(
                    "External network interfaces detected. Ensure no data is sent to external servers."
                )
            
        except Exception as e:
            result["checks"]["network"] = {"error": str(e)}
        
        result["checks"]["storage"] = {
            "data_directory_exists": os.path.exists("data"),
            "models_directory_exists": os.path.exists("models")
        }
        
        return result
    
    def get_privacy_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "encryption_enabled": self.encryption_enabled,
            "anonymization_enabled": self.anonymization_enabled,
            "local_storage_only": self.local_storage_only,
            "components": {
                "encryptor": self.encryptor is not None,
                "anonymizer": self.anonymizer is not None,
                "retention_manager": self.retention_manager is not None
            },
            "audit_log_count": len(self._audit_log)
        }
    
    def run_data_cleanup(
        self,
        dry_run: bool = False,
        archive_before_delete: bool = True
    ) -> Dict[str, Any]:
        if not self.retention_manager:
            return {
                "success": False,
                "error": "Retention manager not initialized"
            }
        
        self._log_audit_event(
            event_type="data_cleanup",
            details={"dry_run": dry_run, "archive_before_delete": archive_before_delete}
        )
        
        return self.retention_manager.cleanup_expired_data(
            dry_run=dry_run,
            archive_before_delete=archive_before_delete
        )
    
    def export_audit_log(
        self,
        output_path: str,
        encrypt: bool = True
    ) -> bool:
        try:
            self._save_audit_log()
            
            log_path = "data/audit_log.json"
            
            if not os.path.exists(log_path):
                self.logger.warning("No audit log to export")
                return False
            
            if encrypt and self.encryptor:
                with open(log_path, 'r', encoding='utf-8') as f:
                    log_content = f.read()
                
                encrypted = self.encryptor.encrypt(log_content)
                
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(encrypted, f, ensure_ascii=False, indent=2)
            else:
                import shutil
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                shutil.copy2(log_path, output_path)
            
            self.logger.info(f"Audit log exported to {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to export audit log: {e}")
            return False
    
    def shutdown(self):
        self.logger.info("Shutting down privacy manager...")
        
        self._save_audit_log()
        
        self._log_audit_event(
            event_type="shutdown",
            details={"reason": "manual_shutdown"}
        )
        
        self._save_audit_log()
        
        self.logger.info("Privacy manager shutdown completed")
