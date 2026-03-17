# utils.py

import gc

import psutil
import torch
from models import Model


def free_vram_mb() -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.mem_get_info()[0] // (1024 ** 2)


def total_vram_mb() -> int:
    if not torch.cuda.is_available():
        return 0
    return torch.cuda.mem_get_info()[1] // (1024 ** 2)


def ram_offload_limit_mb(max_ram_percent=50) -> int:
    total_ram_mb = psutil.virtual_memory().total / (1024 * 1024)
    return int(total_ram_mb *  max_ram_percent/ 100)