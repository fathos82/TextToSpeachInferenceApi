# utils.py

import gc
import time
import torch
from models import Model
from dataclasses import dataclass


def free_vram_mb() -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.mem_get_info()[0] // (1024 ** 2)


def total_vram_mb() -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.mem_get_info()[1] // (1024 ** 2)


def evict_score(entry) -> float:
    """
    Quanto maior o score, mais candidato a ser descarregado.
    Prioridade baixa + tempo ocioso elevam o score.
    """
    time_idle = time.time() - entry.last_used
    return entry.priority + (time_idle / 3600)


def loaded_models(registry: dict) -> list:
    return [
        (name, entry) for name, entry in registry.items()
        if entry.instance is not None
    ]


def release_model(instance: Model):
    """Libera a memória de um modelo."""
    del instance
    gc.collect()
    torch.cuda.empty_cache()