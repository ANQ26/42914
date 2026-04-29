import base64
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

from cryptography.hazmat.primitives import hashes, padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class DataEncryptor:
    def __init__(
        self,
        key_path: Optional[str] = None,
        algorithm: Optional[str] = None
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.algorithm = algorithm or self.config.privacy.encryption_algorithm
        self.key_path = key_path or "data/encryption_key.key"
        
        self._key: Optional[bytes] = None
        self._initialized = False
        
        self._initialize_encryption()
    
    def _initialize_encryption(self):
        if self._initialized:
            return
        
        try:
            if Path(self.key_path).exists():
                self._load_key()
            else:
                self._generate_key()
            
            self._initialized = True
            self.logger.info("Data encryptor initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize data encryptor: {e}")
            raise
    
    def _generate_key(self, key_size: int = 32):
        self.logger.info("Generating new encryption key...")
        
        key = os.urandom(key_size)
        
        salt = os.urandom(16)
        
        key_data = {
            "key": key,
            "salt": salt,
            "algorithm": self.algorithm,
            "key_size": key_size
        }
        
        os.makedirs(os.path.dirname(self.key_path), exist_ok=True)
        with open(self.key_path, 'wb') as f:
            f.write(salt + key)
        
        self._key = key
        self.logger.info(f"New encryption key generated and saved to {self.key_path}")
    
    def _load_key(self):
        self.logger.info(f"Loading encryption key from {self.key_path}")
        
        with open(self.key_path, 'rb') as f:
            key_data = f.read()
        
        salt = key_data[:16]
        self._key = key_data[16:]
        
        self.logger.info("Encryption key loaded successfully")
    
    def _derive_key(self, password: str, salt: bytes) -> bytes:
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        return kdf.derive(password.encode())
    
    def encrypt(self, data: Union[str, bytes]) -> Dict[str, Any]:
        if not self._initialized:
            self._initialize_encryption()
        
        if isinstance(data, str):
            data_bytes = data.encode('utf-8')
        else:
            data_bytes = data
        
        iv = os.urandom(12)
        
        cipher = Cipher(
            algorithms.AES(self._key),
            modes.GCM(iv)
        )
        encryptor = cipher.encryptor()
        
        ciphertext = encryptor.update(data_bytes) + encryptor.finalize()
        
        encrypted_data = {
            "ciphertext": base64.b64encode(ciphertext).decode('utf-8'),
            "iv": base64.b64encode(iv).decode('utf-8'),
            "tag": base64.b64encode(encryptor.tag).decode('utf-8'),
            "algorithm": "AES-256-GCM"
        }
        
        self.logger.debug("Data encrypted successfully")
        return encrypted_data
    
    def decrypt(self, encrypted_data: Dict[str, Any]) -> bytes:
        if not self._initialized:
            self._initialize_encryption()
        
        try:
            ciphertext = base64.b64decode(encrypted_data["ciphertext"])
            iv = base64.b64decode(encrypted_data["iv"])
            tag = base64.b64decode(encrypted_data["tag"])
            
            cipher = Cipher(
                algorithms.AES(self._key),
                modes.GCM(iv, tag)
            )
            decryptor = cipher.decryptor()
            
            plaintext = decryptor.update(ciphertext) + decryptor.finalize()
            
            self.logger.debug("Data decrypted successfully")
            return plaintext
            
        except Exception as e:
            self.logger.error(f"Decryption failed: {e}")
            raise
    
    def decrypt_to_string(self, encrypted_data: Dict[str, Any]) -> str:
        plaintext_bytes = self.decrypt(encrypted_data)
        return plaintext_bytes.decode('utf-8')
    
    def encrypt_file(self, input_path: str, output_path: str) -> bool:
        try:
            with open(input_path, 'rb') as f:
                file_data = f.read()
            
            encrypted_data = self.encrypt(file_data)
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                import json
                json.dump(encrypted_data, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"File encrypted: {input_path} -> {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"File encryption failed: {e}")
            return False
    
    def decrypt_file(self, input_path: str, output_path: str) -> bool:
        try:
            import json
            
            with open(input_path, 'r', encoding='utf-8') as f:
                encrypted_data = json.load(f)
            
            plaintext = self.decrypt(encrypted_data)
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'wb') as f:
                f.write(plaintext)
            
            self.logger.info(f"File decrypted: {input_path} -> {output_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"File decryption failed: {e}")
            return False
    
    def hash_data(self, data: Union[str, bytes], algorithm: str = "sha256") -> str:
        if isinstance(data, str):
            data_bytes = data.encode('utf-8')
        else:
            data_bytes = data
        
        hash_obj = hashlib.new(algorithm)
        hash_obj.update(data_bytes)
        
        return hash_obj.hexdigest()
    
    def hash_file(self, file_path: str, algorithm: str = "sha256") -> Optional[str]:
        try:
            hash_obj = hashlib.new(algorithm)
            
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    hash_obj.update(chunk)
            
            return hash_obj.hexdigest()
            
        except Exception as e:
            self.logger.error(f"File hashing failed: {e}")
            return None
    
    def generate_secure_id(self, length: int = 32) -> str:
        random_bytes = os.urandom(length)
        return base64.urlsafe_b64encode(random_bytes).decode('utf-8')[:length]
    
    def rotate_key(self, new_key_path: Optional[str] = None):
        self.logger.info("Rotating encryption key...")
        
        old_key = self._key
        
        self._generate_key()
        
        if new_key_path:
            os.rename(self.key_path, new_key_path)
        
        self.logger.info("Encryption key rotated successfully")
        return old_key
    
    def get_key_info(self) -> Dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "key_size": len(self._key) * 8 if self._key else 0,
            "key_path": self.key_path,
            "initialized": self._initialized
        }
