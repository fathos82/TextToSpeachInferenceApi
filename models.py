from abc import ABC, abstractmethod
from time import sleep

import numpy

import torch
import numpy as np
from typing import List, Type, Dict, final, Literal
from pydantic import BaseModel, Field
from qwen_tts import Qwen3TTSModel
class Model(ABC):
    """
    Classe base abstrata para modelos TTS.
    Todo provider deve herdar desta classe e implementar os três métodos abstratos.
    O fluxo de execução é orquestrado pelo método concreto `speech`:
        pre_process → synthesize → post_process

    Atributos:
        voices: Lista de vozes disponíveis para o modelo.
        extra:  Classe Pydantic com parâmetros extras aceitos pelo modelo.
                None se o modelo não aceitar parâmetros extras.
    """

    voices: List[str] = []
    extra: Type[BaseModel] = None

    @abstractmethod
    def pre_process(self, input: str, voice: str, language: str, **kwargs) -> Dict[str, any]:
        """
        Pré-processa os dados de entrada antes da síntese.
        Executado antes do `synthesize` — o resultado é passado via `pre_processed`.

        Args:
            input:    Texto original recebido do request.
            voice:    Voz selecionada.
            **kwargs: Parâmetros extras declarados em `extra` (ex: instruct, seed).

        Returns:
            Dicionário com os dados transformados a serem consumidos pelo `synthesize`.
            NÃO retorne dados já presentes nos argumentos — apenas os dados novos/transformados.
        """
        pass

    @abstractmethod
    def synthesize(self, input: str, voice: str, pre_processed: Dict[str, any], **kwargs) -> tuple[list[numpy.ndarray], int]:
        """
        Realiza a inferência do modelo e gera o áudio bruto.

        Args:
            input:         Texto original recebido do request.
            voice:         Voz selecionada. Deve estar em `voices`.
            pre_processed: Dados retornados pelo `pre_process` (texto normalizado, tokens, etc).
                           Acesse via pre_processed["chave"].
            **kwargs:      Parâmetros extras declarados em `extra` (ex: instruct, seed).

        Returns:
            Tupla (wav, sample_rate) com o áudio bruto gerado pelo modelo.
        """
        pass

    @abstractmethod
    def post_process(self, audio: list[numpy.ndarray], sr: int, **kwargs) -> tuple[list[numpy.ndarray], int]:
        """
        Pós-processa o áudio gerado pelo `synthesize`.
        Use para normalização de volume, remoção de silêncio, conversão de formato, etc.

        Args:
            audio:    Lista de arrays de áudio gerados pelo `synthesize`.
            sr:       Taxa de amostragem em Hz retornada pelo `synthesize`.
            **kwargs: Parâmetros extras declarados em `extra` (ex: noise_scale).

        Returns:
            Tupla (wav, sample_rate) com o áudio final pronto para ser entregue ao cliente.
        """
        pass

    @abstractmethod
    def to(self, target:str):
        pass


    @final
    def speech(self, **kwargs) -> tuple[list[numpy.ndarray], int]:
        """
        Orquestra o fluxo completo de síntese: pre_process → synthesize → post_process.
        Não deve ser sobrescrito pelos providers.

        Args:
            **kwargs: Todos os parâmetros do request (input, voice, language, extras, etc).

        Returns:
            Tupla (wav, sample_rate) com o áudio final.
        """
        pre =  self.pre_process(**kwargs)
        audio, sr =  self.synthesize(pre_processed=pre, **kwargs)
        audio, sr =  self.post_process(audio, sr, **kwargs)
        return audio, sr

class ExampleExtraParams(BaseModel):
    noise_scale: float = Field(default=0.5, ge=0.0, le=1.0)  # era obrigatório, agora tem default
    speed: float = Field(default=1.0, ge=0.25, le=4.0)

class ExampleModel(Model):
    def to(self, target: str):
        pass

    voices: List[str] = ["Lucas", "Felipe"]
    extra: Type[BaseModel] = ExampleExtraParams
    vram_mb_size: int = 0  # sobrescreva nas subclasses

    def __init__(self):
        sleep(3)
        if self.vram_mb_size > 0 and torch.cuda.is_available():
            n_floats = (self.vram_mb_size * 1024 * 1024) // 4
            self._fake_tensor = torch.zeros(n_floats, dtype=torch.float32, device="cuda")

    def pre_process(self, input: str, voice: str, **kwargs) -> Dict[str, any]:
        text = input.strip().lower().replace("\n", " ")
        return {"normalized_text": text}

    def post_process(self, audio: np.ndarray, sr: int, **kwargs) -> tuple[np.ndarray, int]:
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio, sr

    def synthesize(self, input: str, voice: str, pre_processed: Dict[str, any], **kwargs) -> tuple[np.ndarray, int]:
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
    def __init__(self):
        sleep(9999)

    def pre_process(self, input: str, voice: str, language: str, **kwargs) -> Dict[str, any]:
        pass



class QwenCustomVoiceExtra(BaseModel):
    instruct: str = Field(default="", description="Instrução de estilo, ex: 'fale com raiva'")
    language: Literal["auto", "chinese", "english", "french", "german", "italian", "japanese", "korean", "portuguese", "russian", "spanish"] = "auto"

class QwenCustomVoiceModel(Model):

    voices: List[str] = ["Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden", "Ono_Anna", "Sohee"]
    extra: Type[BaseModel] = QwenCustomVoiceExtra


    def __init__(self):
        self._model = Qwen3TTSModel.from_pretrained(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
            device_map="cuda:0",
            dtype=torch.bfloat16,)


    def pre_process(self, input: str, voice: str, **kwargs) -> Dict[str, any]:
        return {"normalized_text": input.strip()}

    def post_process(self, audio: np.ndarray, sr: int, **kwargs) -> tuple[np.ndarray, int]:
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio, sr

    def synthesize(self, input: str, voice: str, pre_processed: Dict[str, any], **kwargs) -> tuple[np.ndarray, int]:
        text     = pre_processed["normalized_text"]
        instruct = kwargs.get("instruct", "")
        language = kwargs.get("language", "Auto")

        wavs, sr = self._model.generate_custom_voice(
            text=text,
            language=language,
            speaker=voice,
            instruct=instruct,
        )
        return  wavs[0], sr

    def to(self, target:str):
        self._model.model.to(target)

