from time import sleep
from typing import List, Type, Dict

import numpy
import numpy as np
from pydantic import BaseModel, Field
from sympy.printing.pytorch import torch

from models.model import Model


class ExampleExtraParams(BaseModel):
    noise_scale: float = Field(default=0.5, ge=0.0, le=1.0)  # era obrigatório, agora tem default
    speed: float = Field(default=1.0, ge=0.25, le=4.0)

class ExampleModel(Model):
    def to(self, target: str):
        if target == "cpu" and hasattr(self, "_fake_tensor"):
            self._fake_tensor = self._fake_tensor.to("cpu")
        elif target == "cuda" and hasattr(self, "_fake_tensor"):
            self._fake_tensor = self._fake_tensor.to("cuda")
        return self

    voices: List[str] = ["Lucas", "Felipe"]
    extra: Type[BaseModel] = ExampleExtraParams
    vram_mb_size: int = 0  # sobrescreva nas subclasses

    def __init__(self):
        sleep(3)
        if self.vram_mb_size > 0 and torch.cuda.is_available():
            n_floats = (self.vram_mb_size * 1024 * 1024) // 4
            self._fake_tensor = torch.zeros(n_floats, dtype=torch.float32, device="cuda")

    def pre_process(self, input: str, voice: str,  language: str, instructions: str, **kwargs) -> Dict[str, any]:
        text = input.strip().lower().replace("\n", " ")
        return {"normalized_text": text}

    def post_process(self, audio: np.ndarray, sr: int, **kwargs) -> tuple[np.ndarray, int]:
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio, sr

    def synthesize(self, input: str, voice: str, language: str, instructions: str, pre_processed: Dict[str, any], **kwargs) -> tuple[np.ndarray, int]:
        sr          = 22050
        speed       = kwargs.get("speed", 1.0)
        noise_scale = kwargs.get("noise_scale", 0.5)
        text        = pre_processed["normalized_text"]
        duration    = len(text) * 0.06 / speed
        t           = np.linspace(0, duration, int(sr * duration))
        audio       = (np.sin(2 * np.pi * 440 * t) * noise_scale * 32767).astype(np.int16)
        return audio, sr


class ExampleModel50MB(ExampleModel):
    vram_mb_size: int = 50

class ExampleModel100MB(ExampleModel):
    vram_mb_size: int = 100

class ExampleModel900MB(ExampleModel):
    vram_mb_size: int = 900

class ExampleModel2000MB(ExampleModel):
    vram_mb_size: int = 2000

class ExampleModel9999MB(ExampleModel):
    vram_mb_size: int = 9999


class ExampleModel500MB(ExampleModel):
    vram_mb_size: int = 500

class ExampleModel1500MB(ExampleModel):
    vram_mb_size: int = 1500

class ExampleModel3000MB(ExampleModel):
    vram_mb_size: int = 3000

class ExampleFailed(ExampleModel):
    def __init__(self, **kwargs):
        raise Exception("Failed to initialize ExampleModel.")

class InfinityWaitModel(Model):
    def synthesize(self, input: str, voice: str, language: str, instructions: str, pre_processed: Dict[str, any],
                   **kwargs) -> tuple[list[numpy.ndarray], int]:
        pass

    def post_process(self, audio: list[numpy.ndarray], sr: int, **kwargs) -> tuple[list[numpy.ndarray], int]:
        pass

    def to(self, target: str):
        pass

    def __init__(self):
        sleep(9999)

    def pre_process(self, input: str, voice: str, language: str, instructions: str, **kwargs) -> Dict[str, any]:
        pass





