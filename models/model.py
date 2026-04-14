from abc import ABC, abstractmethod
from time import sleep

import numpy

import torch
import numpy as np
from typing import List, Type, Dict, final
from pydantic import BaseModel, Field



class Model(ABC):
    """
    Classe base abstrata para modelos TTS.
    Todo provider deve herdar desta classe e implementar os métodos abstratos.

    Fluxo de execução orquestrado pelo método concreto `speech`:
        pre_process → synthesize → post_process

    Atributos de classe:
        language: Idiomas suportados pelo modelo (ex: ["pt-BR", "en-US"]).
        voices:   Vozes disponíveis para síntese.
        extra:    Classe Pydantic com parâmetros extras aceitos pelo modelo.
                  None se o modelo não aceitar parâmetros extras.
    """
    languages: List[str]       = []
    voices:   List[str]       = []
    extra:    Type[BaseModel] = None

    @abstractmethod
    def pre_process(
        self,
        input:        str,
        voice:        str,
        language:     str,
        instructions: str,
        **kwargs,
    ) -> Dict[str, any]:
        """
        Pré-processa os dados de entrada antes da síntese.
        O resultado é passado diretamente ao `synthesize` via `pre_processed`.

        Args:
            input:        Texto original recebido do request.
            voice:        Voz selecionada.
            language:     Idioma selecionado.
            instructions: Instruções de estilo ou prosódia (ex: "fale devagar").
            **kwargs:     Parâmetros extras declarados em `extra`.

        Returns:
            Dicionário com os dados transformados a serem consumidos pelo `synthesize`.
            Não retorne dados já presentes nos argumentos — apenas dados novos ou transformados.
        """
        pass

    @abstractmethod
    def synthesize(
        self,
        input:         str,
        voice:         str,
        language:      str,
        instructions:  str,
        pre_processed: Dict[str, any],
        **kwargs,
    ) -> tuple[list[numpy.ndarray], int]:
        """
        Realiza a inferência e gera o áudio bruto.

        Args:
            input:         Texto original recebido do request.
            voice:         Voz selecionada. Deve estar em `voices`.
            language:      Idioma selecionado. Deve estar em `language`.
            instructions:  Instruções de estilo ou prosódia.
            pre_processed: Dados retornados pelo `pre_process`. Acesse via pre_processed["chave"].
            **kwargs:      Parâmetros extras declarados em `extra`.

        Returns:
            Tupla (audio, sample_rate) com o áudio bruto gerado pelo modelo.
        """
        pass

    @abstractmethod
    def post_process(
        self,
        audio: list[numpy.ndarray],
        sr:    int,
        **kwargs,
    ) -> tuple[list[numpy.ndarray], int]:
        """
        Pós-processa o áudio gerado pelo `synthesize`.
        Use para normalização de volume, remoção de silêncio, conversão de formato, etc.

        Args:
            audio:    Lista de arrays de áudio retornados pelo `synthesize`.
            sr:       Taxa de amostragem em Hz retornada pelo `synthesize`.
            **kwargs: Parâmetros extras declarados em `extra`.

        Returns:
            Tupla (audio, sample_rate) com o áudio final pronto para entrega ao cliente.
        """
        pass

    @abstractmethod
    def to(self, target: str):
        """
        Move os tensores do modelo para o device especificado.
        Deve ser implementado por cada provider para mover seus tensores internos.

        Args:
            target: Device de destino — "cuda" para GPU ou "cpu" para RAM.
        """
        pass

    @final
    def speech(self, **kwargs) -> tuple[list[numpy.ndarray], int]:
        """
        Orquestra o fluxo completo de síntese: pre_process → synthesize → post_process.
        Não deve ser sobrescrito pelos providers.

        Args:
            **kwargs: Todos os parâmetros do request (input, voice, language, instructions, extras, etc).

        Returns:
            Tupla (audio, sample_rate) com o áudio final.
        """
        pre        = self.pre_process(**kwargs)
        audio, sr  = self.synthesize(pre_processed=pre, **kwargs)
        audio, sr  = self.post_process(audio, sr, **kwargs)
        return audio, sr
