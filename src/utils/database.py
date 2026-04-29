import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class DatabaseManager:
    _instance: Optional['DatabaseManager'] = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance
    
    def __init__(self, db_path: Optional[str] = None):
        if self._initialized:
            return
        
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.db_path = db_path or "data/emotional_companion.db"
        self._local = threading.local()
        
        self._initialize_database()
        self._initialized = True
    
    def _get_connection(self) -> sqlite3.Connection:
        if not hasattr(self._local, 'connection'):
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
            self._local.connection = sqlite3.connect(
                self.db_path,
                check_same_thread=False,
                isolation_level=None
            )
            self._local.connection.row_factory = sqlite3.Row
        
        return self._local.connection
    
    @contextmanager
    def get_cursor(self):
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            yield cursor
            conn.commit()
        except Exception as e:
            conn.rollback()
            self.logger.error(f"Database operation failed: {e}")
            raise
        finally:
            cursor.close()
    
    def _initialize_database(self):
        self.logger.info(f"Initializing database at {self.db_path}")
        
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        emotion_preference TEXT DEFAULT '{}',
                        need_preference TEXT DEFAULT '{}',
                        content_type_preference TEXT DEFAULT '{}',
                        latent_factors TEXT,
                        total_interactions INTEGER DEFAULT 0,
                        long_term_memory TEXT DEFAULT '{}',
                        metadata TEXT DEFAULT '{}'
                    )
                ''')
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        ended_at TIMESTAMP,
                        status TEXT DEFAULT 'active',
                        context_summary TEXT DEFAULT '{}',
                        metadata TEXT DEFAULT '{}',
                        FOREIGN KEY (user_id) REFERENCES users(user_id)
                    )
                ''')
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS interactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        input_text TEXT,
                        output_text TEXT,
                        emotion_analysis TEXT,
                        recommendation_ids TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (session_id) REFERENCES sessions(session_id),
                        FOREIGN KEY (user_id) REFERENCES users(user_id)
                    )
                ''')
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS content_interactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL,
                        content_id TEXT NOT NULL,
                        interaction_type TEXT NOT NULL,
                        duration_seconds INTEGER,
                        rating REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users(user_id)
                    )
                ''')
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS emotion_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL,
                        session_id TEXT,
                        emotion TEXT NOT NULL,
                        confidence REAL,
                        emotion_scores TEXT,
                        inner_state TEXT,
                        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users(user_id),
                        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
                    )
                ''')
                
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS deleted_records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        table_name TEXT NOT NULL,
                        record_id TEXT,
                        deletion_reason TEXT,
                        deleted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        deletion_verified INTEGER DEFAULT 0
                    )
                ''')
                
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_interactions_session_id ON interactions(session_id)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_emotion_history_user_id ON emotion_history(user_id)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_content_interactions_user_id ON content_interactions(user_id)')
            
            self.logger.info("Database initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize database: {e}")
            raise
    
    def create_user(self, user_id: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT OR IGNORE INTO users (user_id, metadata)
                    VALUES (?, ?)
                ''', (user_id, json.dumps(metadata or {})))
                
                return cursor.rowcount > 0
                
        except Exception as e:
            self.logger.error(f"Failed to create user {user_id}: {e}")
            return False
    
    def get_user(self, user_id: str) -> Optional[Dict[str, Any]]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('SELECT * FROM users WHERE user_id = ?', (user_id,))
                row = cursor.fetchone()
                
                if row:
                    return self._row_to_dict(row)
                return None
                
        except Exception as e:
            self.logger.error(f"Failed to get user {user_id}: {e}")
            return None
    
    def update_user(self, user_id: str, updates: Dict[str, Any]) -> bool:
        try:
            allowed_fields = [
                'emotion_preference', 'need_preference', 'content_type_preference',
                'latent_factors', 'total_interactions', 'long_term_memory', 'metadata'
            ]
            
            update_dict = {k: v for k, v in updates.items() if k in allowed_fields}
            if not update_dict:
                return False
            
            set_clauses = []
            values = []
            
            for key, value in update_dict.items():
                if isinstance(value, dict):
                    set_clauses.append(f"{key} = ?")
                    values.append(json.dumps(value))
                else:
                    set_clauses.append(f"{key} = ?")
                    values.append(value)
            
            set_clauses.append("updated_at = CURRENT_TIMESTAMP")
            values.append(user_id)
            
            with self.get_cursor() as cursor:
                query = f'''
                    UPDATE users 
                    SET {', '.join(set_clauses)}
                    WHERE user_id = ?
                '''
                cursor.execute(query, values)
                
                return cursor.rowcount > 0
                
        except Exception as e:
            self.logger.error(f"Failed to update user {user_id}: {e}")
            return False
    
    def create_session(self, session_id: str, user_id: str, context: Optional[Dict[str, Any]] = None) -> bool:
        try:
            self.create_user(user_id)
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO sessions (session_id, user_id, context_summary, status)
                    VALUES (?, ?, ?, 'active')
                ''', (session_id, user_id, json.dumps(context or {})))
                
                return cursor.rowcount > 0
                
        except Exception as e:
            self.logger.error(f"Failed to create session {session_id}: {e}")
            return False
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('SELECT * FROM sessions WHERE session_id = ?', (session_id,))
                row = cursor.fetchone()
                
                if row:
                    return self._row_to_dict(row)
                return None
                
        except Exception as e:
            self.logger.error(f"Failed to get session {session_id}: {e}")
            return None
    
    def end_session(self, session_id: str) -> bool:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    UPDATE sessions 
                    SET status = 'ended', ended_at = CURRENT_TIMESTAMP
                    WHERE session_id = ? AND status = 'active'
                ''', (session_id,))
                
                return cursor.rowcount > 0
                
        except Exception as e:
            self.logger.error(f"Failed to end session {session_id}: {e}")
            return False
    
    def log_interaction(
        self,
        session_id: str,
        user_id: str,
        input_text: Optional[str] = None,
        output_text: Optional[str] = None,
        emotion_analysis: Optional[Dict[str, Any]] = None,
        recommendation_ids: Optional[List[str]] = None
    ) -> int:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO interactions 
                    (session_id, user_id, input_text, output_text, emotion_analysis, recommendation_ids)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    session_id,
                    user_id,
                    input_text,
                    output_text,
                    json.dumps(emotion_analysis) if emotion_analysis else None,
                    json.dumps(recommendation_ids) if recommendation_ids else None
                ))
                
                return cursor.lastrowid
                
        except Exception as e:
            self.logger.error(f"Failed to log interaction: {e}")
            return -1
    
    def log_emotion(
        self,
        user_id: str,
        session_id: Optional[str],
        emotion: str,
        confidence: float,
        emotion_scores: Optional[Dict[str, float]] = None,
        inner_state: Optional[str] = None
    ) -> int:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO emotion_history 
                    (user_id, session_id, emotion, confidence, emotion_scores, inner_state)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    user_id,
                    session_id,
                    emotion,
                    confidence,
                    json.dumps(emotion_scores) if emotion_scores else None,
                    inner_state
                ))
                
                return cursor.lastrowid
                
        except Exception as e:
            self.logger.error(f"Failed to log emotion: {e}")
            return -1
    
    def log_content_interaction(
        self,
        user_id: str,
        content_id: str,
        interaction_type: str,
        duration_seconds: Optional[int] = None,
        rating: Optional[float] = None
    ) -> int:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    INSERT INTO content_interactions 
                    (user_id, content_id, interaction_type, duration_seconds, rating)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    user_id,
                    content_id,
                    interaction_type,
                    duration_seconds,
                    rating
                ))
                
                return cursor.lastrowid
                
        except Exception as e:
            self.logger.error(f"Failed to log content interaction: {e}")
            return -1
    
    def get_user_emotion_history(self, user_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    SELECT * FROM emotion_history 
                    WHERE user_id = ? 
                    ORDER BY timestamp DESC 
                    LIMIT ?
                ''', (user_id, limit))
                
                return [self._row_to_dict(row) for row in cursor.fetchall()]
                
        except Exception as e:
            self.logger.error(f"Failed to get emotion history for user {user_id}: {e}")
            return []
    
    def get_user_content_interactions(
        self,
        user_id: str,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    SELECT * FROM content_interactions 
                    WHERE user_id = ? 
                    ORDER BY created_at DESC 
                    LIMIT ?
                ''', (user_id, limit))
                
                return [self._row_to_dict(row) for row in cursor.fetchall()]
                
        except Exception as e:
            self.logger.error(f"Failed to get content interactions for user {user_id}: {e}")
            return []
    
    def get_session_interactions(self, session_id: str) -> List[Dict[str, Any]]:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    SELECT * FROM interactions 
                    WHERE session_id = ? 
                    ORDER BY created_at ASC
                ''', (session_id,))
                
                return [self._row_to_dict(row) for row in cursor.fetchall()]
                
        except Exception as e:
            self.logger.error(f"Failed to get session interactions for {session_id}: {e}")
            return []
    
    def delete_user_data(
        self,
        user_id: str,
        reason: str = "user_request"
    ) -> Dict[str, Any]:
        result = {
            "user_id": user_id,
            "tables_affected": {},
            "success": True,
            "errors": []
        }
        
        try:
            with self.get_cursor() as cursor:
                tables_to_clean = [
                    ("emotion_history", "user_id"),
                    ("content_interactions", "user_id"),
                    ("interactions", "user_id"),
                    ("sessions", "user_id"),
                    ("users", "user_id")
                ]
                
                for table, id_col in tables_to_clean:
                    try:
                        cursor.execute(f'''
                            INSERT INTO deleted_records (table_name, record_id, deletion_reason)
                            SELECT ?, {id_col}, ? FROM {table} WHERE {id_col} = ?
                        ''', (table, reason, user_id))
                        
                        cursor.execute(f'DELETE FROM {table} WHERE {id_col} = ?', (user_id,))
                        
                        result["tables_affected"][table] = cursor.rowcount
                        
                    except Exception as e:
                        result["errors"].append(f"{table}: {str(e)}")
                        result["success"] = False
                
                cursor.execute('''
                    UPDATE deleted_records 
                    SET deletion_verified = 1 
                    WHERE record_id = ? AND deletion_reason = ?
                ''', (user_id, reason))
                
            self.logger.info(f"Deleted user data for {user_id}: {result}")
            
        except Exception as e:
            self.logger.error(f"Failed to delete user data for {user_id}: {e}")
            result["success"] = False
            result["errors"].append(str(e))
        
        return result
    
    def get_deletion_records(self, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        try:
            with self.get_cursor() as cursor:
                if user_id:
                    cursor.execute('''
                        SELECT * FROM deleted_records 
                        WHERE record_id = ? 
                        ORDER BY deleted_at DESC
                    ''', (user_id,))
                else:
                    cursor.execute('SELECT * FROM deleted_records ORDER BY deleted_at DESC')
                
                return [self._row_to_dict(row) for row in cursor.fetchall()]
                
        except Exception as e:
            self.logger.error(f"Failed to get deletion records: {e}")
            return []
    
    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        result = dict(row)
        
        for key in ['emotion_preference', 'need_preference', 'content_type_preference',
                    'latent_factors', 'long_term_memory', 'metadata', 'context_summary',
                    'emotion_analysis', 'recommendation_ids', 'emotion_scores']:
            if key in result and result[key]:
                try:
                    result[key] = json.loads(result[key])
                except:
                    pass
        
        return result
    
    def get_or_create_user(self, user_id: str) -> Dict[str, Any]:
        user = self.get_user(user_id)
        if user is None:
            self.create_user(user_id)
            user = self.get_user(user_id)
        return user or {}
    
    def load_latent_factors(
        self,
        entity_type: str,
        entity_id: str
    ) -> Optional[Dict[str, Any]]:
        try:
            if entity_type == "user":
                user = self.get_user(entity_id)
                if user and user.get('latent_factors'):
                    return {
                        "entity_type": "user",
                        "entity_id": entity_id,
                        "factors": user['latent_factors']
                    }
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to load latent factors: {e}")
            return None
    
    def save_latent_factors(
        self,
        entity_type: str,
        entity_id: str,
        factors: List[float]
    ) -> bool:
        try:
            if entity_type == "user":
                return self.update_user(entity_id, {"latent_factors": factors})
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to save latent factors: {e}")
            return False
    
    def get_user_profile_summary(self, user_id: str) -> Dict[str, Any]:
        try:
            user = self.get_user(user_id)
            if not user:
                return {
                    "user_id": user_id,
                    "total_interactions": 0,
                    "last_active": None,
                    "emotion_preference": {},
                    "need_preference": {},
                    "content_type_preference": {}
                }
            
            return {
                "user_id": user_id,
                "total_interactions": user.get('total_interactions', 0),
                "last_active": user.get('updated_at'),
                "emotion_preference": user.get('emotion_preference', {}),
                "need_preference": user.get('need_preference', {}),
                "content_type_preference": user.get('content_type_preference', {})
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get user profile summary: {e}")
            return {"user_id": user_id, "total_interactions": 0, "last_active": None}
    
    def record_emotion(
        self,
        user_id: str,
        session_id: str,
        emotion_data: Dict[str, Any]
    ) -> int:
        emotion = emotion_data.get('emotion', 'neutral')
        confidence = emotion_data.get('confidence', 0.5)
        emotion_scores = emotion_data.get('emotion_scores')
        inner_state = emotion_data.get('inner_state')
        
        result = self.log_emotion(
            user_id=user_id,
            session_id=session_id,
            emotion=emotion,
            confidence=confidence,
            emotion_scores=emotion_scores,
            inner_state=inner_state
        )
        
        self.update_user_activity(user_id)
        
        return result
    
    def record_need(
        self,
        user_id: str,
        session_id: str,
        need_data: Dict[str, Any]
    ) -> int:
        try:
            user = self.get_user(user_id)
            if user:
                need_prefs = user.get('need_preference', {})
                dominant_need = need_data.get('dominant_need', 'understanding')
                
                if dominant_need not in need_prefs:
                    need_prefs[dominant_need] = {"count": 0, "last_seen": None}
                need_prefs[dominant_need]["count"] += 1
                need_prefs[dominant_need]["last_seen"] = datetime.now().isoformat()
                
                self.update_user(user_id, {"need_preference": need_prefs})
            
            self.update_user_activity(user_id)
            return 1
            
        except Exception as e:
            self.logger.error(f"Failed to record need: {e}")
            return -1
    
    def update_user_activity(self, user_id: str) -> bool:
        try:
            user = self.get_user(user_id)
            if user:
                current_count = user.get('total_interactions', 0)
                return self.update_user(user_id, {"total_interactions": current_count + 1})
            return False
            
        except Exception as e:
            self.logger.error(f"Failed to update user activity: {e}")
            return False
    
    def get_user_preferences(
        self,
        user_id: str,
        preference_type: str
    ) -> Dict[str, float]:
        try:
            user = self.get_user(user_id)
            if not user:
                return {}
            
            prefs = None
            if preference_type == "emotion":
                prefs = user.get('emotion_preference', {})
            elif preference_type == "need":
                prefs = user.get('need_preference', {})
            elif preference_type == "content_type":
                prefs = user.get('content_type_preference', {})
            
            if not prefs:
                return {}
            
            result = {}
            for key, value in prefs.items():
                if isinstance(value, dict):
                    result[key] = float(value.get('count', 0))
                else:
                    result[key] = float(value)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to get user preferences: {e}")
            return {}
    
    def get_emotion_history(
        self,
        user_id: str,
        days: int = 30,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        try:
            from datetime import datetime, timedelta
            
            cutoff_date = (datetime.now() - timedelta(days=days)).isoformat()
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    SELECT * FROM emotion_history 
                    WHERE user_id = ? AND timestamp >= ?
                    ORDER BY timestamp DESC 
                    LIMIT ?
                ''', (user_id, cutoff_date, limit))
                
                return [self._row_to_dict(row) for row in cursor.fetchall()]
                
        except Exception as e:
            self.logger.error(f"Failed to get emotion history: {e}")
            return self.get_user_emotion_history(user_id, limit)
    
    def secure_delete_user(self, user_id: str) -> bool:
        result = self.delete_user_data(user_id, "user_requested_secure_delete")
        return result.get("success", False)
    
    def cleanup_old_data(self, keep_days: int = 30) -> Dict[str, int]:
        try:
            from datetime import datetime, timedelta
            
            cutoff_date = (datetime.now() - timedelta(days=keep_days)).isoformat()
            result = {
                "emotion_history": 0,
                "interactions": 0,
                "content_interactions": 0,
                "sessions": 0
            }
            
            with self.get_cursor() as cursor:
                cursor.execute('''
                    DELETE FROM emotion_history WHERE timestamp < ?
                ''', (cutoff_date,))
                result["emotion_history"] = cursor.rowcount
                
                cursor.execute('''
                    DELETE FROM interactions WHERE created_at < ?
                ''', (cutoff_date,))
                result["interactions"] = cursor.rowcount
                
                cursor.execute('''
                    DELETE FROM content_interactions WHERE created_at < ?
                ''', (cutoff_date,))
                result["content_interactions"] = cursor.rowcount
                
                cursor.execute('''
                    DELETE FROM sessions 
                    WHERE status = 'ended' AND ended_at < ?
                ''', (cutoff_date,))
                result["sessions"] = cursor.rowcount
            
            self.logger.info(f"Cleaned up old data: {result}")
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to cleanup old data: {e}")
            return {"error": str(e)}
    
    def update_session_activity(self, session_id: str) -> bool:
        try:
            with self.get_cursor() as cursor:
                cursor.execute('''
                    UPDATE sessions 
                    SET metadata = json_set(
                        COALESCE(metadata, '{}'),
                        '$.last_activity',
                        ?
                    )
                    WHERE session_id = ?
                ''', (datetime.now().isoformat(), session_id))
                
                return cursor.rowcount > 0
                
        except Exception as e:
            self.logger.error(f"Failed to update session activity: {e}")
            return False
    
    def close(self):
        if hasattr(self._local, 'connection'):
            self._local.connection.close()
            delattr(self._local, 'connection')
        
        self.logger.info("Database connection closed")
