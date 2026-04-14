
import torch
import numpy as np
from typing import List, Type, Dict
from pydantic import BaseModel
from qwen_tts import Qwen3TTSModel

from models.model import Model


class QwenCustomVoiceExtra(BaseModel):
    pass

# @register_model(ModelTypes.QWEN_TTS_06B_CUSTOM, priority=LoadPriority.CRITICAL, lazy=False, vram_mb=2000 )
class QwenCustomVoiceModel(Model):
    languages = ["auto", "chinese", "english", "french", "german", "italian", "japanese", "korean", "portuguese", "russian", "spanish"]
    voices: List[str] = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"]
    extra: Type[BaseModel] = QwenCustomVoiceExtra


    def __init__(self):
        self._model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            device_map="cuda:0",
            dtype=torch.bfloat16,)


    def pre_process(self, input: str, voice: str, language: str, instructions: str, **kwargs) -> Dict[str, any]:
        return {"normalized_text": input.strip()}

    def synthesize(self, input: str, voice: str, language: str, instructions: str, pre_processed: Dict[str, any], **kwargs) -> tuple[np.ndarray, int]:
        text     = pre_processed["normalized_text"]

        wavs, sr = self._model.generate_custom_voice(
            text=text,
            language=language,
            speaker=voice,
            instruct=instructions,
        )
        return  wavs[0], sr



    def post_process(self, audio: np.ndarray, sr: int, **kwargs) -> tuple[np.ndarray, int]:
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio, sr

    def to(self, target:str):
        self._model.model = self._model.model.to(target)
