import json
import os
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from src.utils.config_loader import get_config
from src.utils.logger import get_logger


class ContentType(str, Enum):
    PSYCHOLOGICAL_GUIDANCE = "psychological_guidance"
    HEALING_READING = "healing_reading"
    RELAXATION_AUDIO = "relaxation_audio"
    EMOTION_ADJUSTMENT = "emotion_adjustment"


class EmotionTag(str, Enum):
    JOY = "joy"
    SADNESS = "sadness"
    ANGER = "anger"
    FEAR = "fear"
    SURPRISE = "surprise"
    DISGUST = "disgust"
    NEUTRAL = "neutral"
    ANXIOUS = "anxious"
    DEPRESSED = "depressed"
    CALM = "calm"
    CONFUSED = "confused"
    HOPEFUL = "hopeful"
    FRUSTRATED = "frustrated"


class ContentItem(BaseModel):
    id: str
    title: str
    content_type: ContentType
    content: str
    description: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    emotion_tags: List[EmotionTag] = Field(default_factory=list)
    need_tags: List[str] = Field(default_factory=list)
    difficulty_level: int = Field(default=1, ge=1, le=5)
    duration_seconds: Optional[int] = None
    author: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    view_count: int = 0
    like_count: int = 0
    average_rating: float = 0.0
    
    class Config:
        use_enum_values = True


class ContentLibrary:
    def __init__(self, library_path: Optional[str] = None):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.library_path = library_path or "data/content_library.json"
        self.contents: Dict[str, ContentItem] = {}
        self._initialized = False
        
        self.load_library()
    
    def load_library(self) -> bool:
        try:
            if os.path.exists(self.library_path):
                self.logger.info(f"Loading content library from {self.library_path}")
                with open(self.library_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                for item_data in data.get("contents", []):
                    content_item = ContentItem(**item_data)
                    self.contents[content_item.id] = content_item
                
                self._initialized = True
                self.logger.info(f"Loaded {len(self.contents)} content items from library")
            else:
                self.logger.warning(f"Content library not found at {self.library_path}, initializing empty library")
                self._initialize_default_library()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load content library: {e}")
            self._initialize_default_library()
            return False
    
    def _initialize_default_library(self):
        self.logger.info("Initializing default content library with sample items")
        
        default_contents = [
            ContentItem(
                id="guidance_001",
                title="深呼吸放松法",
                content_type=ContentType.PSYCHOLOGICAL_GUIDANCE,
                content="找一个安静的地方坐下，闭上眼睛。慢慢地吸气4秒，屏住呼吸7秒，然后缓慢呼气8秒。重复这个循环3-5次。这种4-7-8呼吸法可以帮助您快速进入放松状态。",
                description="一种简单有效的呼吸放松技巧",
                tags=["呼吸", "放松", "减压"],
                emotion_tags=[EmotionTag.ANXIOUS, EmotionTag.FEAR, EmotionTag.FRUSTRATED],
                need_tags=["comfort", "support"],
                difficulty_level=1
            ),
            ContentItem(
                id="guidance_002",
                title="情绪觉察练习",
                content_type=ContentType.PSYCHOLOGICAL_GUIDANCE,
                content="现在，花一点时间注意您的情绪。不要评判它，只是观察：您现在感觉到什么？这种情绪在身体的哪个部位？它的强度是多少（1-10）？记住，所有情绪都是正常的，它们是您内心的信使。",
                description="学习觉察和接纳自己的情绪",
                tags=["情绪", "觉察", "接纳"],
                emotion_tags=[EmotionTag.SADNESS, EmotionTag.ANGER, EmotionTag.CONFUSED],
                need_tags=["understanding", "validation"],
                difficulty_level=2
            ),
            ContentItem(
                id="reading_001",
                title="《当下的力量》精选段落",
                content_type=ContentType.HEALING_READING,
                content="痛苦不是由您生活中的情境造成的，而是由您对情境的思考造成的。学会区分情境和您对情境的思考。情境本身是中性的，它只是如是。真正的力量永远在当下。",
                description="埃克哈特·托利关于活在当下的智慧",
                tags=["当下", "正念", "智慧"],
                emotion_tags=[EmotionTag.ANXIOUS, EmotionTag.DEPRESSED, EmotionTag.FRUSTRATED],
                need_tags=["guidance", "comfort"],
                difficulty_level=3,
                author="埃克哈特·托利"
            ),
            ContentItem(
                id="reading_002",
                title="自我同情的重要性",
                content_type=ContentType.HEALING_READING,
                content="当您感到困难时，试着像对待一位好朋友那样对待自己。如果您的朋友正在经历您现在的感受，您会说什么？您会给予什么支持？现在，把同样的善意给予自己。您值得被善待，尤其是被您自己。",
                description="学习培养对自己的 compassion",
                tags=["自我关怀", "接纳", "善意"],
                emotion_tags=[EmotionTag.SADNESS, EmotionTag.DEPRESSED, EmotionTag.FRUSTRATED],
                need_tags=["comfort", "validation"],
                difficulty_level=2
            ),
            ContentItem(
                id="audio_001",
                title="海洋波浪冥想",
                content_type=ContentType.RELAXATION_AUDIO,
                content="[想象舒缓的海洋波浪声] 随着每一次呼吸，想象自己坐在宁静的海边。波浪轻轻地涌来又退去，带走您的紧张和担忧。吸气时，感受清新的海风；呼气时，释放所有的压力。让自己完全沉浸在这份宁静中。",
                description="基于自然声音的冥想引导",
                tags=["冥想", "自然", "宁静"],
                emotion_tags=[EmotionTag.ANXIOUS, EmotionTag.FEAR, EmotionTag.FRUSTRATED],
                need_tags=["comfort", "relaxation"],
                difficulty_level=1,
                duration_seconds=600
            ),
            ContentItem(
                id="audio_002",
                title="渐进式身体放松",
                content_type=ContentType.RELAXATION_AUDIO,
                content="从您的脚趾开始，有意识地绷紧然后放松每一组肌肉。感受紧张的释放，让放松的感觉向上蔓延。继续到您的脚、小腿、大腿、腹部、胸部、手臂、手、肩膀、颈部和脸部。当您完成时，您会感到全身轻松。",
                description="系统的身体放松练习",
                tags=["放松", "身体", "肌肉"],
                emotion_tags=[EmotionTag.ANXIOUS, EmotionTag.TENSE, EmotionTag.FRUSTRATED],
                need_tags=["comfort", "support"],
                difficulty_level=2,
                duration_seconds=900
            ),
            ContentItem(
                id="adjustment_001",
                title="负面情绪转化三步法",
                content_type=ContentType.EMOTION_ADJUSTMENT,
                content="第一步：觉察 - 注意到您的情绪，不要逃避。第二步：接纳 - 允许自己有这种感受，不要评判。第三步：转化 - 问自己：这个情绪想告诉我什么？我可以从中学到什么？每一种情绪都有它存在的意义，学会与它共处。",
                description="将负面情绪转化为成长机会",
                tags=["情绪", "转化", "成长"],
                emotion_tags=[EmotionTag.SADNESS, EmotionTag.ANGER, EmotionTag.FEAR, EmotionTag.FRUSTRATED],
                need_tags=["guidance", "understanding"],
                difficulty_level=3
            ),
            ContentItem(
                id="adjustment_002",
                title="建立积极思维模式",
                content_type=ContentType.EMOTION_ADJUSTMENT,
                content="每天花5分钟写下三件您感恩的事情。它们可以是很小的事，比如一杯温暖的咖啡、阳光的温暖，或者朋友的一句问候。这个简单的练习可以帮助您的大脑重新连接，更多地关注生活中的积极方面，而不是消极方面。",
                description="培养感恩心态，重塑思维模式",
                tags=["感恩", "积极", "思维"],
                emotion_tags=[EmotionTag.SADNESS, EmotionTag.DEPRESSED, EmotionTag.FRUSTRATED],
                need_tags=["encouragement", "guidance"],
                difficulty_level=2
            )
        ]
        
        for content in default_contents:
            self.contents[content.id] = content
        
        self._initialized = True
        self.logger.info(f"Default library initialized with {len(self.contents)} sample items")
    
    def save_library(self) -> bool:
        try:
            os.makedirs(os.path.dirname(self.library_path), exist_ok=True)
            
            data = {
                "last_updated": datetime.now().isoformat(),
                "contents": [item.dict() for item in self.contents.values()]
            }
            
            with open(self.library_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            
            self.logger.info(f"Content library saved to {self.library_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save content library: {e}")
            return False
    
    def add_content(self, content: ContentItem) -> bool:
        try:
            if content.id in self.contents:
                self.logger.warning(f"Content with id {content.id} already exists, updating")
            
            self.contents[content.id] = content
            self.save_library()
            self.logger.info(f"Content {content.id} added successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to add content: {e}")
            return False
    
    def get_content(self, content_id: str) -> Optional[ContentItem]:
        return self.contents.get(content_id)
    
    def get_all_contents(self) -> List[ContentItem]:
        return list(self.contents.values())
    
    def search_by_type(self, content_type: ContentType) -> List[ContentItem]:
        return [c for c in self.contents.values() if c.content_type == content_type]
    
    def search_by_emotion(self, emotion_tag: EmotionTag) -> List[ContentItem]:
        return [c for c in self.contents.values() if emotion_tag in c.emotion_tags]
    
    def search_by_need(self, need_tag: str) -> List[ContentItem]:
        return [c for c in self.contents.values() if need_tag in c.need_tags]
    
    def search_by_tags(self, tags: List[str]) -> List[ContentItem]:
        results = []
        for content in self.contents.values():
            if any(tag in content.tags for tag in tags):
                results.append(content)
        return results
    
    def update_stats(self, content_id: str, view: bool = False, like: bool = False, rating: Optional[float] = None) -> bool:
        content = self.get_content(content_id)
        if not content:
            return False
        
        if view:
            content.view_count += 1
        
        if like:
            content.like_count += 1
        
        if rating is not None and 1.0 <= rating <= 5.0:
            content.average_rating = (content.average_rating * content.view_count + rating) / (content.view_count + 1)
        
        content.updated_at = datetime.now()
        return self.save_library()
    
    def get_popular_contents(self, limit: int = 10) -> List[ContentItem]:
        contents = list(self.contents.values())
        contents.sort(key=lambda x: (x.view_count, x.like_count, x.average_rating), reverse=True)
        return contents[:limit]
