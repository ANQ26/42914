import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from main import EmotionalCompanionAI
from src.utils.config_loader import get_config
from src.utils.logger import setup_logger


app = FastAPI(
    title="Emotional Companion AI API",
    description="基于大模型的情绪陪伴与内容推荐服务",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = get_config()
logger = setup_logger(
    name="EmotionalCompanionAPI",
    log_level=config.logging.level
)

companion_ai: Optional[EmotionalCompanionAI] = None


class TextInput(BaseModel):
    text: str = Field(..., description="用户输入的文本内容", min_length=1)
    session_id: Optional[str] = Field(None, description="会话ID，用于保持上下文")
    user_id: Optional[str] = Field(None, description="用户ID，用于个性化推荐")


class InteractionInput(BaseModel):
    user_id: str = Field(..., description="用户ID")
    content_id: str = Field(..., description="内容ID")
    interaction_type: str = Field(..., description="交互类型：view, like, complete, rating")
    duration_seconds: Optional[int] = Field(None, description="交互持续时间（秒）")
    rating: Optional[float] = Field(None, ge=1.0, le=5.0, description="评分（1-5）")


class RecommendationRequest(BaseModel):
    user_id: str = Field(..., description="用户ID")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="返回推荐数量")


@app.on_event("startup")
async def startup_event():
    global companion_ai
    logger.info("Starting Emotional Companion AI API...")
    
    companion_ai = EmotionalCompanionAI()
    companion_ai.initialize()
    
    logger.info("Emotional Companion AI API started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    global companion_ai
    logger.info("Shutting down Emotional Companion AI API...")
    
    if companion_ai:
        companion_ai.shutdown()
    
    logger.info("Emotional Companion AI API shutdown complete")


@app.get("/")
async def root():
    return {
        "name": "Emotional Companion AI API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    global companion_ai
    return {
        "status": "healthy" if companion_ai and companion_ai._initialized else "initializing",
        "timestamp": uuid.uuid1().time_low
    }


@app.post("/api/analyze")
async def analyze_text(input: TextInput):
    global companion_ai
    if not companion_ai:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        result = companion_ai.process_text(
            text=input.text,
            session_id=input.session_id,
            user_id=input.user_id
        )
        
        return {
            "success": True,
            "data": result
        }
        
    except Exception as e:
        logger.error(f"Analysis error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/session/create")
async def create_session(user_id: Optional[str] = Query(None)):
    global companion_ai
    if not companion_ai:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    session_id = companion_ai.create_session(user_id=user_id)
    
    return {
        "success": True,
        "session_id": session_id,
        "user_id": user_id or "auto_generated"
    }


@app.get("/api/session/{session_id}")
async def get_session(session_id: str):
    global companion_ai
    if not companion_ai:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    session_history = companion_ai.get_session_history(session_id)
    
    if not session_history:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "success": True,
        "data": session_history
    }


@app.post("/api/session/{session_id}/end")
async def end_session(session_id: str):
    global companion_ai
    if not companion_ai:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    companion_ai.end_session(session_id)
    
    return {
        "success": True,
        "message": f"Session {session_id} ended"
    }


@app.post("/api/interaction/record")
async def record_interaction(input: InteractionInput):
    global companion_ai
    if not companion_ai:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        companion_ai.record_interaction(
            user_id=input.user_id,
            content_id=input.content_id,
            interaction_type=input.interaction_type,
            duration_seconds=input.duration_seconds,
            rating=input.rating
        )
        
        return {
            "success": True,
            "message": "Interaction recorded"
        }
        
    except Exception as e:
        logger.error(f"Interaction recording error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/recommendations")
async def get_recommendations(request: RecommendationRequest):
    global companion_ai
    if not companion_ai:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        recommendations = companion_ai.get_recommendations(
            user_id=request.user_id,
            top_k=request.top_k
        )
        
        return {
            "success": True,
            "user_id": request.user_id,
            "recommendations": recommendations
        }
        
    except Exception as e:
        logger.error(f"Recommendation error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/user/{user_id}/profile")
async def get_user_profile(user_id: str):
    global companion_ai
    if not companion_ai:
        raise HTTPException(status_code=503, detail="Service not initialized")
    
    try:
        profile = companion_ai.get_user_profile(user_id)
        
        return {
            "success": True,
            "user_id": user_id,
            "profile": profile
        }
        
    except Exception as e:
        logger.error(f"Profile retrieval error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status")
async def get_system_status():
    global companion_ai
    if not companion_ai:
        return {
            "success": True,
            "status": {
                "initialized": False,
                "message": "Service not fully initialized"
            }
        }
    
    status = companion_ai.get_system_status()
    
    return {
        "success": True,
        "status": status
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=config.app.port,
        reload=False
    )
