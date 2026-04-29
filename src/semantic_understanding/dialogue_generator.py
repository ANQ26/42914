import os
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Generator, List, Optional, Tuple

from src.utils.config_loader import get_config
from src.utils.logger import get_logger
from src.utils.thread_safe import CircuitBreaker, LockManager, SafeDict, circuit_breaker


@dataclass
class DialogueContext:
    user_id: str
    session_id: str
    history: Deque[Dict[str, str]] = field(default_factory=lambda: deque(maxlen=20))
    emotion_history: List[Dict[str, Any]] = field(default_factory=list)
    max_history: int = 10
    
    def add_message(self, role: str, content: str):
        self.history.append({"role": role, "content": content})
    
    def get_formatted_history(self) -> List[Dict[str, str]]:
        return list(self.history)
    
    def get_last_n_messages(self, n: int) -> List[Dict[str, str]]:
        return list(self.history)[-n:]


@dataclass
class GenerationConfig:
    max_tokens: int = 500
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    repetition_penalty: float = 1.1
    stream: bool = True
    stop_strings: List[str] = field(default_factory=lambda: ["\n\n", "User:", "Assistant:"])


class BaseDialogueGenerator(ABC):
    def __init__(self, name: str):
        self.name = name
        self.logger = get_logger(f"{__name__}.{name}")
        self._available = False
    
    @abstractmethod
    def initialize(self) -> bool:
        pass
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        context: Optional[DialogueContext] = None,
        config: Optional[GenerationConfig] = None
    ) -> str:
        pass
    
    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        context: Optional[DialogueContext] = None,
        config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        pass
    
    @property
    def available(self) -> bool:
        return self._available


class RuleBasedFallbackGenerator(BaseDialogueGenerator):
    _EMOTION_RESPONSES = {
        "sadness": [
            "我理解你现在可能感到很难过。这种感受是完全正常的，不需要为此感到羞耻。你愿意告诉我更多吗？",
            "听起来你的心情很低落。请记住，你并不孤单，这些感受终会过去的。想聊聊是什么让你感到难过吗？",
            "我听到了你的悲伤。有时候允许自己感受这些情绪本身就是一种疗愈。你现在最需要的是什么呢？"
        ],
        "joy": [
            "真好！听到你有这样的感受让我很开心。是什么让你感到快乐呢？",
            "太棒了！能分享一下让你心情这么好的事情吗？",
            "听起来你今天心情不错！这种积极的能量很有感染力。"
        ],
        "anger": [
            "我能感受到你的情绪。这种感觉一定很不舒服。是什么让你感到如此愤怒呢？",
            "听起来你心里有很多情绪。有时候把这些感受说出来会让你感觉好一些。愿意和我说说吗？",
            "我理解你的感受。愤怒往往是更深层情绪的信号。你觉得背后是什么呢？"
        ],
        "fear": [
            "我理解你的恐惧。这种感受一定很难受。你愿意告诉我是什么让你感到害怕吗？",
            "听起来你可能有些焦虑。请记住，感到害怕是很正常的。想聊聊具体的担忧吗？",
            "我在这里陪伴你。恐惧往往源于未知。把它说出来可能会让你感觉好一些。"
        ],
        "anxious": [
            "我注意到你可能感到有些焦虑。让我们一起深呼吸，慢慢放松下来。你现在最担心的是什么？",
            "听起来你的思绪可能有些纷乱。焦虑是很常见的感受。想说说是什么让你感到不安吗？",
            "我理解这种紧张的感觉。让我们一步一步来。你现在能感觉到什么？"
        ],
        "depressed": [
            "我听到了你内心的低落。请知道，你值得被理解和关心。今天有什么特别让你感到沉重的吗？",
            "这种感觉一定很难承受。但请记住，即使在最黑暗的时刻，也有希望的微光。愿意和我分享更多吗？",
            "我能感受到你的痛苦。你不需要独自承受这一切。想说说你的感受吗？"
        ],
        "frustrated": [
            "我理解这种挫败感。事情没有按预期发展确实令人沮丧。是什么让你感到如此受挫呢？",
            "听起来你可能遇到了一些困难。挫败感往往意味着我们在乎某些事情。想聊聊具体的情况吗？",
            "这种感觉确实不好受。有时候把这些情绪表达出来本身就有帮助。"
        ],
        "neutral": [
            "我在听。今天有什么想聊聊的吗？",
            "我在这里陪伴你。有什么想分享的吗？",
            "今天感觉怎么样？有什么想和我说说的吗？"
        ],
        "confused": [
            "听起来你可能有些困惑。有时候把事情说出来能帮助我们理清思路。想聊聊具体的情况吗？",
            "我理解这种不确定的感觉。让我们一起试着弄清楚。是什么让你感到困惑呢？",
            "困惑往往是理解的开始。愿意和我分享更多吗？"
        ]
    }
    
    _NEED_RESPONSES = {
        "validation": [
            "你的感受是完全合理的。我能理解为什么你会有这样的感觉。",
            "我听到了你，你的感受很重要。很多人在这种情况下都会有类似的感受。",
            "你有这样的感受是完全正常的。不需要为此感到抱歉。"
        ],
        "comfort": [
            "请知道，你并不孤单。我在这里陪伴你。",
            "一切都会好起来的。即使现在感觉不到，这种感受终会过去。",
            "你已经很勇敢了，能够面对这些感受。让我陪着你。"
        ],
        "support": [
            "我在这里支持你。你想怎么处理这件事？",
            "你不必独自面对这一切。我会一直陪伴着你。",
            "无论你需要什么，我都会在这里。想从哪里开始呢？"
        ],
        "understanding": [
            "让我试着理解你的感受。你是说...？",
            "我想更好地理解你的处境。能告诉我更多吗？",
            "听起来你经历了很多。我想确保我理解正确。"
        ],
        "guidance": [
            "让我们一起思考一下。你考虑过哪些选择？",
            "也许我们可以一起探索一些可能性。你目前的想法是什么？",
            "没有绝对正确的答案，但我可以帮助你理清思路。对你来说什么最重要？"
        ],
        "encouragement": [
            "你已经走到这一步了，这已经很了不起了。每一步都很重要。",
            "我相信你有能力度过这个难关。你比你想象的更强大。",
            "即使进展缓慢，你仍在前进。这本身就是值得庆祝的。"
        ]
    }
    
    _GENERAL_RESPONSES = [
        "我在听。请继续分享你的感受。",
        "我理解。还有什么想说说的吗？",
        "这一定很难。你想怎么处理呢？",
        "我在这里陪伴你。你现在最需要什么？",
        "你的感受很重要。愿意和我分享更多吗？",
        "谢谢你愿意和我分享。这需要勇气。",
        "我想更好地理解你的感受。能告诉我更多吗？"
    ]
    
    def __init__(self):
        super().__init__("RuleBasedFallback")
        self._available = True
    
    def initialize(self) -> bool:
        self._available = True
        self.logger.info("Rule-based fallback generator initialized")
        return True
    
    def _select_response(
        self,
        emotion: Optional[str] = None,
        need: Optional[str] = None
    ) -> str:
        import random
        
        responses = []
        
        if need and need in self._NEED_RESPONSES:
            responses.extend(self._NEED_RESPONSES[need])
        
        if emotion and emotion in self._EMOTION_RESPONSES:
            responses.extend(self._EMOTION_RESPONSES[emotion])
        
        if not responses:
            responses = self._GENERAL_RESPONSES
        
        return random.choice(responses)
    
    def generate(
        self,
        prompt: str,
        context: Optional[DialogueContext] = None,
        config: Optional[GenerationConfig] = None
    ) -> str:
        emotion = None
        need = None
        
        if context and context.emotion_history:
            latest_emotion = context.emotion_history[-1]
            emotion = latest_emotion.get("emotion")
            need = latest_emotion.get("need")
        
        return self._select_response(emotion, need)
    
    def generate_stream(
        self,
        prompt: str,
        context: Optional[DialogueContext] = None,
        config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        response = self.generate(prompt, context, config)
        
        words = response.split()
        for i, word in enumerate(words):
            if i > 0:
                yield " "
            yield word
            time.sleep(0.05)


class HuggingFaceGenerator(BaseDialogueGenerator):
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        super().__init__("HuggingFace")
        
        self.config = get_config()
        self.device = device or self.config.model.device
        
        if self.device == "cuda" and not hasattr(__import__('torch'), 'cuda') or \
           (self.device == "cuda" and not __import__('torch').cuda.is_available()):
            self.device = "cpu"
        
        self.model_path = model_path or self.config.model.quantized_model_path
        self.model: Optional[Any] = None
        self.tokenizer: Optional[Any] = None
        
        self._lock_manager = LockManager()
        self._model_lock = self._lock_manager.get_model_lock("huggingface_generator")
    
    def initialize(self) -> bool:
        with self._model_lock:
            if self._available:
                return True
            
            try:
                self.logger.info(f"Loading HuggingFace model from {self.model_path}")
                
                from transformers import (
                    AutoModelForCausalLM,
                    AutoTokenizer,
                    pipeline,
                )
                
                if os.path.exists(self.model_path):
                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
                    self.model = AutoModelForCausalLM.from_pretrained(self.model_path)
                else:
                    self.logger.warning("Custom model not found, using default small model")
                    default_model = "distilgpt2"
                    self.tokenizer = AutoTokenizer.from_pretrained(default_model)
                    self.model = AutoModelForCausalLM.from_pretrained(default_model)
                
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                
                self.model.to(self.device)
                self.model.eval()
                
                self._available = True
                self.logger.info("HuggingFace generator initialized successfully")
                return True
                
            except ImportError as e:
                self.logger.warning(f"Transformers not available: {e}")
                self._available = False
                return False
                
            except Exception as e:
                self.logger.error(f"Failed to initialize HuggingFace generator: {e}")
                self._available = False
                return False
    
    @circuit_breaker(
        failure_threshold=3,
        recovery_timeout=60.0,
        name="hf_generator"
    )
    def _generate_with_model(
        self,
        prompt: str,
        config: GenerationConfig
    ) -> str:
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not initialized")
        
        try:
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            import torch
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=config.max_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    repetition_penalty=config.repetition_penalty,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            generated_text = self.tokenizer.decode(
                outputs[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            if generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()
            
            return generated_text
            
        except Exception as e:
            self.logger.error(f"Model generation failed: {e}")
            raise
    
    def generate(
        self,
        prompt: str,
        context: Optional[DialogueContext] = None,
        config: Optional[GenerationConfig] = None
    ) -> str:
        if not self._available:
            raise RuntimeError("Generator not available")
        
        config = config or GenerationConfig()
        
        full_prompt = self._build_prompt(prompt, context)
        
        try:
            with self._model_lock:
                return self._generate_with_model(full_prompt, config)
        except Exception as e:
            self.logger.error(f"Generation failed: {e}")
            raise
    
    def generate_stream(
        self,
        prompt: str,
        context: Optional[DialogueContext] = None,
        config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        config = config or GenerationConfig()
        
        response = self.generate(prompt, context, config)
        
        words = response.split()
        for i, word in enumerate(words):
            if i > 0:
                yield " "
            yield word
            time.sleep(0.03)
    
    def _build_prompt(
        self,
        user_input: str,
        context: Optional[DialogueContext] = None
    ) -> str:
        system_prompt = """你是一位温暖、理解、富有同情心的心理健康陪伴者。
请用自然、流畅的中文回复用户。保持对话简短但有意义。
不要使用专业术语，要用普通人能理解的语言。
要表现出真正的关心和理解，而不是机械的回答。

记住：
1. 先共情，再回应
2. 认可用户的感受是合理的
3. 不要评判，不要说教
4. 保持对话的连续性
5. 适当提出开放式问题鼓励用户分享

"""
        
        if context and context.get_formatted_history():
            history = context.get_formatted_history()
            conversation = ""
            for msg in history:
                if msg["role"] == "user":
                    conversation += f"用户：{msg['content']}\n"
                elif msg["role"] == "assistant":
                    conversation += f"助手：{msg['content']}\n"
            
            full_prompt = f"{system_prompt}\n\n{conversation}\n用户：{user_input}\n助手："
        else:
            full_prompt = f"{system_prompt}\n\n用户：{user_input}\n助手："
        
        return full_prompt


class DialogueManager:
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self._contexts: Dict[str, DialogueContext] = {}
        self._lock_manager = LockManager()
        
        self._primary_generator: Optional[BaseDialogueGenerator] = None
        self._fallback_generator = RuleBasedFallbackGenerator()
        self._fallback_generator.initialize()
        
        self._model_path = model_path
        self._device = device
        
        self._initialized = False
        self._using_fallback = True
    
    def initialize(self) -> bool:
        if self._initialized:
            return True
        
        self.logger.info("Initializing dialogue manager...")
        
        try:
            self._primary_generator = HuggingFaceGenerator(
                model_path=self._model_path,
                device=self._device
            )
            
            if self._primary_generator.initialize():
                self._using_fallback = False
                self.logger.info("Using HuggingFace generator as primary")
            else:
                self._using_fallback = True
                self.logger.warning("Primary generator unavailable, using fallback")
                
        except Exception as e:
            self.logger.warning(f"Failed to initialize primary generator: {e}, using fallback")
            self._using_fallback = True
        
        self._initialized = True
        self.logger.info("Dialogue manager initialized successfully")
        return True
    
    def get_or_create_context(
        self,
        session_id: str,
        user_id: str
    ) -> DialogueContext:
        lock = self._lock_manager.get_session_lock(session_id)
        
        with lock:
            if session_id not in self._contexts:
                self._contexts[session_id] = DialogueContext(
                    user_id=user_id,
                    session_id=session_id
                )
                self.logger.debug(f"Created new context for session {session_id}")
            
            return self._contexts[session_id]
    
    def update_emotion_context(
        self,
        session_id: str,
        emotion: str,
        need: Optional[str] = None,
        confidence: float = 0.5
    ):
        if session_id in self._contexts:
            self._contexts[session_id].emotion_history.append({
                "emotion": emotion,
                "need": need,
                "confidence": confidence
            })
    
    def _get_generator(self) -> BaseDialogueGenerator:
        if not self._using_fallback and self._primary_generator and self._primary_generator.available:
            return self._primary_generator
        return self._fallback_generator
    
    def generate(
        self,
        user_input: str,
        session_id: str,
        user_id: str,
        config: Optional[GenerationConfig] = None
    ) -> str:
        self.initialize()
        
        context = self.get_or_create_context(session_id, user_id)
        context.add_message("user", user_input)
        
        generator = self._get_generator()
        
        try:
            response = generator.generate(user_input, context, config)
            
            lock = self._lock_manager.get_session_lock(session_id)
            with lock:
                context.add_message("assistant", response)
            
            return response
            
        except Exception as e:
            self.logger.error(f"Generation failed, using fallback: {e}")
            response = self._fallback_generator.generate(user_input, context, config)
            
            lock = self._lock_manager.get_session_lock(session_id)
            with lock:
                context.add_message("assistant", response)
            
            return response
    
    def generate_stream(
        self,
        user_input: str,
        session_id: str,
        user_id: str,
        config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        self.initialize()
        
        context = self.get_or_create_context(session_id, user_id)
        context.add_message("user", user_input)
        
        generator = self._get_generator()
        full_response = []
        
        try:
            for token in generator.generate_stream(user_input, context, config):
                full_response.append(token)
                yield token
                
        except Exception as e:
            self.logger.error(f"Stream generation failed, using fallback: {e}")
            
            for token in self._fallback_generator.generate_stream(user_input, context, config):
                full_response.append(token)
                yield token
        
        response_text = "".join(full_response)
        lock = self._lock_manager.get_session_lock(session_id)
        with lock:
            context.add_message("assistant", response_text)
    
    def clear_context(self, session_id: str):
        lock = self._lock_manager.get_session_lock(session_id)
        
        with lock:
            if session_id in self._contexts:
                del self._contexts[session_id]
                self.logger.debug(f"Cleared context for session {session_id}")
    
    @property
    def using_fallback(self) -> bool:
        return self._using_fallback
    
    def get_status(self) -> Dict[str, Any]:
        return {
            "initialized": self._initialized,
            "using_fallback": self._using_fallback,
            "primary_available": (
                self._primary_generator.available 
                if self._primary_generator else False
            ),
            "active_contexts": len(self._contexts)
        }
