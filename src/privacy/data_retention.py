import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class DataRetentionManager:
    def __init__(
        self,
        retention_days: Optional[int] = None,
        data_dirs: Optional[List[str]] = None
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.retention_days = retention_days or self.config.privacy.data_retention_days
        self.data_dirs = data_dirs or ["data", "logs"]
        
        self._retention_policies: Dict[str, int] = {
            "user_profiles": 90,
            "interaction_logs": 30,
            "model_outputs": 7,
            "raw_inputs": 3,
            "backups": 180
        }
    
    def _get_file_age_days(self, file_path: str) -> float:
        try:
            file_stat = os.stat(file_path)
            modification_time = datetime.fromtimestamp(file_stat.st_mtime)
            age = datetime.now() - modification_time
            return age.total_seconds() / (24 * 60 * 60)
        except Exception as e:
            self.logger.error(f"Failed to get file age for {file_path}: {e}")
            return 0.0
    
    def _determine_retention_days(self, file_path: str) -> int:
        path_lower = file_path.lower()
        
        for category, days in self._retention_policies.items():
            if category in path_lower:
                return days
        
        return self.retention_days
    
    def is_expired(
        self,
        file_path: str,
        custom_retention_days: Optional[int] = None
    ) -> bool:
        retention_days = custom_retention_days or self._determine_retention_days(file_path)
        file_age_days = self._get_file_age_days(file_path)
        
        return file_age_days > retention_days
    
    def find_expired_files(
        self,
        directory: str,
        custom_retention_days: Optional[int] = None,
        recursive: bool = True
    ) -> List[Dict[str, Any]]:
        expired_files = []
        
        if not os.path.exists(directory):
            self.logger.warning(f"Directory not found: {directory}")
            return expired_files
        
        try:
            for root, dirs, files in os.walk(directory):
                for filename in files:
                    file_path = os.path.join(root, filename)
                    
                    if self.is_expired(file_path, custom_retention_days):
                        file_age = self._get_file_age_days(file_path)
                        retention_days = custom_retention_days or self._determine_retention_days(file_path)
                        
                        expired_files.append({
                            "file_path": file_path,
                            "file_size": os.path.getsize(file_path),
                            "age_days": round(file_age, 2),
                            "retention_days": retention_days,
                            "is_expired": True
                        })
                
                if not recursive:
                    break
        
        except Exception as e:
            self.logger.error(f"Error scanning directory {directory}: {e}")
        
        self.logger.info(f"Found {len(expired_files)} expired files in {directory}")
        return expired_files
    
    def archive_file(
        self,
        file_path: str,
        archive_dir: str,
        create_archive: bool = True
    ) -> Optional[str]:
        if not os.path.exists(file_path):
            self.logger.warning(f"File not found: {file_path}")
            return None
        
        try:
            os.makedirs(archive_dir, exist_ok=True)
            
            filename = os.path.basename(file_path)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            archive_name = f"archived_{timestamp}_{filename}"
            archive_path = os.path.join(archive_dir, archive_name)
            
            if create_archive:
                shutil.make_archive(
                    archive_path.replace('.zip', ''),
                    'zip',
                    os.path.dirname(file_path),
                    filename
                )
                final_archive_path = archive_path.replace('.zip', '') + '.zip'
            else:
                shutil.copy2(file_path, archive_path)
                final_archive_path = archive_path
            
            self.logger.info(f"File archived: {file_path} -> {final_archive_path}")
            return final_archive_path
            
        except Exception as e:
            self.logger.error(f"Failed to archive file {file_path}: {e}")
            return None
    
    def secure_delete_file(self, file_path: str, passes: int = 3) -> bool:
        if not os.path.exists(file_path):
            self.logger.warning(f"File not found for deletion: {file_path}")
            return False
        
        try:
            file_size = os.path.getsize(file_path)
            
            if file_size > 0:
                with open(file_path, 'r+b') as f:
                    for pass_num in range(passes):
                        f.seek(0)
                        
                        if pass_num % 3 == 0:
                            data = b'\x00' * file_size
                        elif pass_num % 3 == 1:
                            data = b'\xFF' * file_size
                        else:
                            import secrets
                            data = secrets.token_bytes(file_size)
                        
                        f.write(data)
                        f.flush()
                        os.fsync(f.fileno())
            
            os.remove(file_path)
            
            self.logger.info(f"Securely deleted file: {file_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to securely delete file {file_path}: {e}")
            
            try:
                os.remove(file_path)
                self.logger.info(f"Standard delete succeeded after secure delete failed: {file_path}")
                return True
            except:
                return False
    
    def cleanup_expired_data(
        self,
        archive_before_delete: bool = True,
        archive_dir: str = "data/archives",
        dry_run: bool = False
    ) -> Dict[str, Any]:
        self.logger.info("Starting expired data cleanup...")
        
        results = {
            "timestamp": datetime.now().isoformat(),
            "dry_run": dry_run,
            "directories_scanned": self.data_dirs,
            "files_found": 0,
            "files_archived": 0,
            "files_deleted": 0,
            "total_size_bytes": 0,
            "errors": []
        }
        
        for directory in self.data_dirs:
            if not os.path.exists(directory):
                continue
            
            expired_files = self.find_expired_files(directory)
            results["files_found"] += len(expired_files)
            
            for file_info in expired_files:
                file_path = file_info["file_path"]
                results["total_size_bytes"] += file_info["file_size"]
                
                if dry_run:
                    self.logger.info(f"Dry run: Would process {file_path}")
                    continue
                
                try:
                    if archive_before_delete:
                        archived_path = self.archive_file(file_path, archive_dir)
                        if archived_path:
                            results["files_archived"] += 1
                    
                    if self.secure_delete_file(file_path):
                        results["files_deleted"] += 1
                        
                except Exception as e:
                    self.logger.error(f"Error processing {file_path}: {e}")
                    results["errors"].append({
                        "file_path": file_path,
                        "error": str(e)
                    })
        
        results["total_size_mb"] = round(results["total_size_bytes"] / (1024 * 1024), 2)
        
        self.logger.info(
            f"Cleanup completed: Found {results['files_found']} files, "
            f"Archived {results['files_archived']}, Deleted {results['files_deleted']}, "
            f"Total size: {results['total_size_mb']} MB"
        )
        
        return results
    
    def set_retention_policy(self, category: str, days: int):
        self._retention_policies[category] = days
        self.logger.info(f"Set retention policy for {category}: {days} days")
    
    def get_retention_policies(self) -> Dict[str, int]:
        return self._retention_policies.copy()
    
    def get_data_usage_report(self, directory: str) -> Dict[str, Any]:
        if not os.path.exists(directory):
            return {
                "directory": directory,
                "exists": False,
                "total_size_bytes": 0,
                "file_count": 0
            }
        
        total_size = 0
        file_count = 0
        file_types = {}
        
        for root, dirs, files in os.walk(directory):
            for filename in files:
                file_path = os.path.join(root, filename)
                try:
                    size = os.path.getsize(file_path)
                    total_size += size
                    file_count += 1
                    
                    _, ext = os.path.splitext(filename)
                    ext = ext.lower() or ".no_extension"
                    if ext not in file_types:
                        file_types[ext] = {"count": 0, "size_bytes": 0}
                    file_types[ext]["count"] += 1
                    file_types[ext]["size_bytes"] += size
                    
                except Exception as e:
                    self.logger.warning(f"Could not access {file_path}: {e}")
        
        return {
            "directory": directory,
            "exists": True,
            "total_size_bytes": total_size,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "file_count": file_count,
            "file_types": file_types
        }
