import json
import os
import re
import threading
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional, Tuple

import torch

from src.utils.config_loader import get_config
from src.utils.logger import get_logger
from src.utils.thread_safe import CircuitBreaker, GracefulDegradation, with_exception_handler


class BaseResponseGenerator(ABC):
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        pass
    
    @abstractmethod
    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        pass
    
    @property
    @abstractmethod
    def is_available(self) -> bool:
        pass


class RuleBasedResponseGenerator(BaseResponseGenerator):
    def __init__(self):
        self.logger = get_logger(__name__)
        
        self._response_templates = {
            "sadness": [
                "我理解你现在可能感到很难过。这种感受是完全正常的，不需要为此感到羞耻。请记住，你不是一个人，我在这里陪伴你。",
                "听到你心情不好，我感到很抱歉。悲伤是我们情绪的一部分，它会来也会走。你愿意告诉我发生了什么吗？",
                "我能感受到你的痛苦。在这样的时刻，对自己温柔一点很重要。也许可以试着做一些让自己感到稍微舒服一点的事情。"
            ],
            "anxious": [
                "我注意到你可能感到有些焦虑。让我们一起深呼吸：慢慢吸气4秒，屏住7秒，然后缓慢呼气8秒。感觉好一点了吗？",
                "焦虑的感觉真的不舒服。但请记住，这些感受是暂时的。你能告诉我，现在是什么让你感到最担心吗？",
                "我理解焦虑的感觉有多难受。试着把注意力集中在当下：你能看到什么？听到什么？感受到什么？这样可以帮助你回到现在。"
            ],
            "anger": [
                "我能感受到你的愤怒。这种情绪告诉我们有些事情需要被关注。你愿意告诉我是什么让你感到这么生气吗？",
                "愤怒是一种强大的情绪。在表达之前，试着给自己一点时间冷静下来。你觉得是什么触发了这种情绪？",
                "我理解你现在可能感到很挫败。愤怒往往掩盖了其他更深层的感受。你觉得在这愤怒之下，还有什么其他的情绪吗？"
            ],
            "hopeful": [
                "听到你充满希望，真好！希望是一股强大的力量。是什么让你感到乐观呢？",
                "积极的心态真的很棒！继续保持这种态度。你最近有什么让你感到开心的事情吗？",
                "希望是治愈的开始。我很高兴看到你有这样的心态。愿意分享一下是什么给了你这种感觉吗？"
            ],
            "neutral": [
                "今天过得怎么样？有什么想和我分享的吗？",
                "我在这里陪伴你。有什么想聊的吗？",
                "很高兴和你交流。今天有什么特别的事情发生吗？"
            ],
            "depressed": [
                "我理解你可能感到非常低落。请记住，你并不孤单，很多人都经历过类似的感受。你愿意告诉我更多吗？",
                "抑郁的感觉真的很沉重。但请相信，这种感觉不是永恒的。即使只是一小步，试着做一些让你感到稍微好一点的事情。",
                "我能感受到你的痛苦。在这样的时刻，寻求帮助是勇敢的表现。你想谈谈现在的感受吗？"
            ]
        }
        
        self._comfort_phrases = [
            "我在这里陪伴你。",
            "你的感受是完全正常的。",
            "你并不孤单。",
            "慢慢来，不需要着急。",
            "我在倾听。",
            "你的感受很重要。",
            "这是可以理解的。"
        ]
        
        self._supportive_questions = {
            "sadness": ["你想告诉我更多吗？", "这种感觉持续多久了？", "有什么让你稍微好受一点的事情吗？"],
            "anxious": ["你觉得最让你担心的是什么？", "这种情况以前发生过吗？", "你觉得什么能帮助你？"],
            "anger": ["是什么让你感到这么生气？", "这种情况经常发生吗？", "你觉得应该怎么处理比较好？"],
            "depressed": ["这种感觉从什么时候开始的？", "最近生活中有什么变化吗？", "有没有什么让你稍微感到有希望的事情？"]
        }
        
        self._initialized = True
    
    @property
    def is_available(self) -> bool:
        return True
    
    def _select_template(self, emotion: str, dominant_need: str, context: Dict) -> str:
        import random
        
        emotion_key = emotion.lower()
        if emotion_key not in self._response_templates:
            emotion_key = "neutral"
        
        templates = self._response_templates[emotion_key]
        base_response = random.choice(templates)
        
        phrases = random.sample(self._comfort_phrases, 2)
        for phrase in phrases:
            if phrase not in base_response:
                base_response += " " + phrase
                break
        
        if emotion_key in self._supportive_questions:
            questions = self._supportive_questions[emotion_key]
            if questions:
                base_response += " " + random.choice(questions)
        
        return base_response
    
    @with_exception_handler(default_return="我理解你的感受。我在这里陪伴你。有什么想和我分享的吗？")
    def generate(self, prompt: str, **kwargs) -> str:
        emotion = kwargs.get("emotion", "neutral")
        dominant_need = kwargs.get("dominant_need", "understanding")
        context = kwargs.get("context", {})
        
        response = self._select_template(emotion, dominant_need, context)
        
        self.logger.debug(f"Generated rule-based response for emotion: {emotion}")
        return response
    
    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        response = self.generate(prompt, **kwargs)
        
        words = response.split()
        for i, word in enumerate(words):
            if i > 0:
                yield " "
            yield word
            import time
            time.sleep(0.05)
        
        self.logger.debug(f"Generated stream response (rule-based)")


class LLMResponseGenerator(BaseResponseGenerator):
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        use_quantization: bool = True
    ):
        self.config = get_config()
        self.logger = get_logger(__name__)
        
        self.device = device or self.config.model.device
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"
        
        self.model_path = model_path or self.config.model.quantized_model_path
        self.use_quantization = use_quantization
        
        self.model = None
        self.tokenizer = None
        self._available = False
        self._initialization_error = None
        
        self._lock = threading.Lock()
        
        self._circuit_breaker = CircuitBreaker(
            failure_threshold=3,
            recovery_timeout=60,
            fallback_function=self._fallback_generate
        )
        
        self._initialize()
    
    def _initialize(self):
        try:
            self.logger.info(f"Initializing LLM response generator on {self.device}...")
            
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            
            model_to_load = self.model_path
            
            if not os.path.exists(self.model_path):
                self.logger.warning(f"Model path {self.model_path} not found, trying default models")
                
                default_models = [
                    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                    "distilgpt2",
                    "facebook/opt-125m"
                ]
                
                for default_model in default_models:
                    try:
                        self.logger.info(f"Trying default model: {default_model}")
                        model_to_load = default_model
                        break
                    except Exception:
                        continue
            
            if self.use_quantization and self.device == "cuda":
                try:
                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16
                    )
                    
                    self.tokenizer = AutoTokenizer.from_pretrained(model_to_load)
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_to_load,
                        quantization_config=bnb_config,
                        device_map="auto"
                    )
                    
                except ImportError:
                    self.logger.warning("bitsandbytes not available, using standard loading")
                    self._load_standard(model_to_load)
                except Exception as e:
                    self.logger.warning(f"Quantized loading failed: {e}, trying standard")
                    self._load_standard(model_to_load)
            else:
                self._load_standard(model_to_load)
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self._available = True
            self.logger.info(f"LLM response generator initialized successfully with model: {model_to_load}")
            
        except Exception as e:
            self._initialization_error = str(e)
            self._available = False
            self.logger.error(f"Failed to initialize LLM response generator: {e}")
    
    def _load_standard(self, model_to_load: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_to_load)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_to_load,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        )
        self.model.to(self.device)
        self.model.eval()
    
    def _fallback_generate(self, prompt: str, **kwargs) -> str:
        self.logger.warning("Using fallback generation (rule-based)")
        fallback = RuleBasedResponseGenerator()
        return fallback.generate(prompt, **kwargs)
    
    @property
    def is_available(self) -> bool:
        return self._available and self.model is not None
    
    def _build_prompt(
        self,
        user_message: str,
        emotion: str,
        dominant_need: str,
        inner_state: str,
        conversation_history: Optional[List[Dict]] = None
    ) -> str:
        system_prompt = """你是一位专业、温暖、有同理心的情绪陪伴者。你的角色是：
1. 倾听用户的情绪和困扰
2. 表达理解和共情
3. 提供适当的支持和建议
4. 保持自然、流畅的对话风格

请根据用户的情绪状态调整你的回应：
- 如果用户感到悲伤或抑郁：表达共情，给予安慰，鼓励表达
- 如果用户感到焦虑或恐惧：提供平静和安全感，建议放松技巧
- 如果用户感到愤怒或挫败：先理解他们的情绪，然后帮助他们冷静思考
- 如果用户感到积极或充满希望：强化这种积极情绪，鼓励他们

注意：
- 不要使用机械的模板化语言
- 保持回应简洁但有意义
- 适当提问以促进对话
- 永远保持专业但温暖的语气
"""
        
        emotion_description = {
            "sadness": "悲伤",
            "anger": "愤怒",
            "fear": "恐惧",
            "joy": "快乐",
            "anxious": "焦虑",
            "depressed": "抑郁",
            "frustrated": "挫败",
            "hopeful": "充满希望",
            "calm": "平静",
            "confused": "困惑",
            "neutral": "中性"
        }
        
        need_description = {
            "validation": "需要被理解和认可",
            "support": "需要支持和帮助",
            "understanding": "需要被理解",
            "guidance": "需要指导和建议",
            "comfort": "需要安慰",
            "encouragement": "需要鼓励"
        }
        
        context_info = f"""
用户当前情绪：{emotion_description.get(emotion, emotion)}
用户心理需求：{need_description.get(dominant_need, dominant_need)}
用户内在状态：{emotion_description.get(inner_state, inner_state)}
"""
        
        if conversation_history:
            history_text = "\n".join([
                f"用户: {h.get('user', '')}\n助手: {h.get('assistant', '')}"
                for h in conversation_history[-5:]
            ])
        else:
            history_text = ""
        
        full_prompt = f"""{system_prompt}

{context_info}

对话历史：
{history_text}

用户: {user_message}

助手:"""
        
        return full_prompt
    
    @with_exception_handler(default_return="我理解你的感受。我在这里陪伴你。")
    @CircuitBreaker(failure_threshold=3, recovery_timeout=60)
    def generate(self, prompt: str, **kwargs) -> str:
        if not self.is_available:
            self.logger.warning("LLM not available, using fallback")
            return self._fallback_generate(prompt, **kwargs)
        
        with self._lock:
            try:
                emotion = kwargs.get("emotion", "neutral")
                dominant_need = kwargs.get("dominant_need", "understanding")
                inner_state = kwargs.get("inner_state", "calm")
                conversation_history = kwargs.get("conversation_history")
                max_new_tokens = kwargs.get("max_new_tokens", 200)
                temperature = kwargs.get("temperature", 0.7)
                
                full_prompt = self._build_prompt(
                    prompt, emotion, dominant_need, inner_state, conversation_history
                )
                
                inputs = self.tokenizer(
                    full_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048,
                    padding=True
                ).to(self.device)
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=True,
                        top_p=0.9,
                        top_k=50,
                        repetition_penalty=1.1,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
                
                response = self.tokenizer.decode(
                    outputs[0][inputs['input_ids'].shape[1]:],
                    skip_special_tokens=True
                )
                
                response = self._clean_response(response)
                
                self.logger.debug(f"Generated LLM response ({len(response)} chars)")
                return response
                
            except Exception as e:
                self.logger.error(f"LLM generation failed: {e}")
                return self._fallback_generate(prompt, **kwargs)
    
    def _clean_response(self, response: str) -> str:
        response = response.strip()
        
        response = re.split(r'\n(用户|User):', response)[0]
        response = re.split(r'\n(助手|Assistant):', response)[0]
        
        for prefix in ["我理解", "我听到", "你好", "谢谢", "好的"]:
            if response.startswith(prefix) and len(response) > len(prefix) + 5:
                break
        
        while response.endswith(('，', '、', '。', '？', '！', ',', '.', '?', '!')):
            response = response[:-1]
        
        if not response.endswith(('。', '？', '！', '.', '?', '!')):
            response += '。'
        
        return response
    
    @with_exception_handler(default_return=None)
    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        if not self.is_available:
            self.logger.warning("LLM not available for streaming, using rule-based fallback")
            fallback = RuleBasedResponseGenerator()
            yield from fallback.generate_stream(prompt, **kwargs)
            return
        
        with self._lock:
            try:
                emotion = kwargs.get("emotion", "neutral")
                dominant_need = kwargs.get("dominant_need", "understanding")
                inner_state = kwargs.get("inner_state", "calm")
                conversation_history = kwargs.get("conversation_history")
                max_new_tokens = kwargs.get("max_new_tokens", 200)
                temperature = kwargs.get("temperature", 0.7)
                
                full_prompt = self._build_prompt(
                    prompt, emotion, dominant_need, inner_state, conversation_history
                )
                
                inputs = self.tokenizer(
                    full_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=2048
                ).to(self.device)
                
                from transformers import TextIteratorStreamer
                import threading
                
                streamer = TextIteratorStreamer(
                    self.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True
                )
                
                generation_kwargs = {
                    **inputs,
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "do_sample": True,
                    "top_p": 0.9,
                    "top_k": 50,
                    "repetition_penalty": 1.1,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                    "streamer": streamer
                }
                
                thread = threading.Thread(
                    target=self.model.generate,
                    kwargs=generation_kwargs
                )
                thread.start()
                
                for text in streamer:
                    if text:
                        yield text
                
                thread.join()
                
                self.logger.debug("Completed streaming response generation")
                
            except Exception as e:
                self.logger.error(f"Streaming generation failed: {e}")
                fallback = RuleBasedResponseGenerator()
                yield from fallback.generate_stream(prompt, **kwargs)


class HybridResponseGenerator(BaseResponseGenerator):
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        prefer_llm: bool = True
    ):
        self.logger = get_logger(__name__)
        
        self.prefer_llm = prefer_llm
        
        self.llm_generator: Optional[LLMResponseGenerator] = None
        self.rule_generator = RuleBasedResponseGenerator()
        
        self._lock = threading.Lock()
        
        self._initialize(model_path, device)
    
    def _initialize(self, model_path: Optional[str], device: Optional[str]):
        try:
            self.llm_generator = LLMResponseGenerator(
                model_path=model_path,
                device=device
            )
        except Exception as e:
            self.logger.warning(f"Failed to initialize LLM generator: {e}")
            self.llm_generator = None
    
    @property
    def is_available(self) -> bool:
        return (self.llm_generator is not None and self.llm_generator.is_available) or True
    
    @property
    def llm_available(self) -> bool:
        return self.llm_generator is not None and self.llm_generator.is_available
    
    def _should_use_llm(self, **kwargs) -> bool:
        if not self.llm_available:
            return False
        
        if not self.prefer_llm:
            return False
        
        force_rule_based = kwargs.get("force_rule_based", False)
        if force_rule_based:
            return False
        
        emotion = kwargs.get("emotion", "neutral")
        high_priority_emotions = ["depressed", "anxious", "fear"]
        if emotion in high_priority_emotions:
            return True
        
        return True
    
    @with_exception_handler(default_return="我理解你的感受。我在这里陪伴你。")
    def generate(self, prompt: str, **kwargs) -> str:
        with self._lock:
            if self._should_use_llm(**kwargs):
                try:
                    response = self.llm_generator.generate(prompt, **kwargs)
                    if response and len(response.strip()) > 0:
                        return response
                except Exception as e:
                    self.logger.warning(f"LLM generation failed, falling back to rule-based: {e}")
            
            return self.rule_generator.generate(prompt, **kwargs)
    
    @with_exception_handler(default_return=None)
    def generate_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        with self._lock:
            if self._should_use_llm(**kwargs):
                try:
                    generator = self.llm_generator.generate_stream(prompt, **kwargs)
                    first_chunk = next(generator, None)
                    
                    if first_chunk:
                        yield first_chunk
                        yield from generator
                        return
                        
                except Exception as e:
                    self.logger.warning(f"LLM streaming failed, falling back to rule-based: {e}")
            
            yield from self.rule_generator.generate_stream(prompt, **kwargs)
    
    def get_generation_stats(self) -> Dict[str, Any]:
        return {
            "llm_available": self.llm_available,
            "prefer_llm": self.prefer_llm,
            "active_generator": "llm" if self.llm_available and self.prefer_llm else "rule_based"
        }
