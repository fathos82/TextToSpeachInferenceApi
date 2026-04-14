"""
model_pool.py

Pool de modelos com gerenciamento de VRAM via evicção otimizada.
A lógica de seleção de candidatos foi extraída para GPUEvictionPlanner.
"""

import asyncio
import enum
import gc
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Dict

import torch

from eviction_planner import GPUEvictionPlanner
from exceptions import VramNotFreedAfterEviction, NoEvictCandidateError
from logging_config import get_logger
from models.model import Model
from settings import (
    EVICT_OFFLOAD_MAX_RAM_PERCENT,
    EVICT_OFFLOAD_TO_CPU,
    EVICT_MAX_WAIT_ATTEMPTS,
    EVICT_BLOCK_UNTIL_VRAM_FREE,
    ABORT_ON_OVERSIZED_MODEL,
)
from utils import free_vram_mb, total_vram_mb, ram_offload_limit_mb

logger = get_logger("model_pool")


# ── enums ─────────────────────────────────────────────────────────────────────

class ModelTypes(enum.Enum):
    QWEN_TTS_06B_CUSTOM = "Qwen3-TTS-12Hz-0.6B-CustomVoice"
    EXAMPLE_50MB_A      = "Example-50MB-A"
    EXAMPLE_50MB_B      = "Example-50MB-B"
    EXAMPLE_100MB       = "Example-100MB"
    EXAMPLE_500MB_A     = "Example-500MB-A"
    EXAMPLE_500MB_B     = "Example-500MB-B"
    EXAMPLE_900MB       = "Example-900MB"
    EXAMPLE_1500MB      = "Example-1500MB"
    EXAMPLE_2000MB      = "Example-2000MB"
    EXAMPLE_3000MB      = "Example-3000MB"
    GIGANTE             = "Example-9999MB"
    EXAMPLE_FAILED      = "Example-FAILED"
    Infinity            = "Infinity"


class LoadPriority(enum.IntEnum):
    CRITICAL = 0
    HIGH     = 1
    MEDIUM   = 2
    LOW      = 3


class ModelStatus(enum.Enum):
    PENDING   = "pending"
    LOADING   = "loading"
    LOADED    = "loaded"
    OFFLOADED = "offloaded"  # instância na CPU, pronta para restaurar
    UNLOADED  = "unloaded"
    FAILED    = "failed"


# ── dataclass ─────────────────────────────────────────────────────────────────

@dataclass
class ModelEntry:
    model_class: type
    priority:    LoadPriority  = LoadPriority.MEDIUM
    vram_mb:     int           = 0
    lazy:        bool          = False
    status:      ModelStatus   = ModelStatus.PENDING
    instance:    Model         = None
    last_used:   float         = field(default_factory=time.time)
    waiters:     int           = 0
    event:       asyncio.Event = field(default_factory=asyncio.Event)

    # ── campos do planner ─────────────────────────────────────────────
    # Tempo de carregamento do disco → GPU, medido na primeira carga.
    # Usado no score enquanto restore_time_sec ainda não foi medido
    # (ou seja, antes do modelo ir para CPU pela primeira vez).
    load_time_sec: float = 0.0

    # Tempo de restauração CPU→GPU medido empiricamente.
    # Atualizado a cada restore. Quando presente, substitui load_time_sec
    # no score — é o tempo mais relevante para decisões de evicção.
    restore_time_sec: float = 0.0

    # Total de requisições atendidas desde que o processo iniciou.
    # Incrementado em get_model após cada uso bem-sucedido.
    # Nota: contexto perdido entre reinicializações (API on-demand) —
    # para persistência futura, salve/restaure este campo externamente.
    number_of_requests: int = 0


# ── pool ──────────────────────────────────────────────────────────────────────

class ModelPool:
    def __init__(self, planner: GPUEvictionPlanner | None = None):
        self._registry:  Dict[str, ModelEntry] = {}
        self._load_lock: asyncio.Lock          = asyncio.Lock()
        # Permite injetar um planner customizado (útil para testes)
        self._planner: GPUEvictionPlanner = planner or GPUEvictionPlanner()

    # ── metadata ──────────────────────────────────────────────────────────────

    def get_model_meta(self, name: str | ModelTypes) -> type:
        if isinstance(name, ModelTypes):
            name = name.value
        self._assert_registered(name)
        return self._registry[name].model_class

    def register(
        self,
        name:        str | ModelTypes,
        model_class: type,
        priority:    LoadPriority = LoadPriority.MEDIUM,
        lazy:        bool         = False,
        vram_mb:     int          = 0,
    ):
        if isinstance(name, ModelTypes):
            name = name.value
        if name in self._registry:
            logger.warning(
                f"Model '{name}' was already registered and is being overwritten. "
                f"This may indicate a configuration issue."
            )
        self._registry[name] = ModelEntry(
            model_class=model_class,
            priority=priority,
            lazy=lazy,
            vram_mb=vram_mb,
        )
        logger.debug(
            f"Model '{name}' registered with priority={priority.name}, "
            f"lazy={lazy}, estimated vram={vram_mb}MB."
        )

    # ── guards ────────────────────────────────────────────────────────────────

    def _assert_registered(self, name: str):
        if name not in self._registry:
            raise KeyError(f"Model '{name}' not registered.")

    def _assert_loadable(self, name: str):
        if self._registry[name].status == ModelStatus.FAILED:
            raise RuntimeError(f"Model '{name}' is marked as FAILED — check logs.")

    # ── internal helpers ──────────────────────────────────────────────────────

    def _evictable_models(self, status: ModelStatus) -> list[tuple[str, ModelEntry]]:
        """Modelos elegíveis para evicção — sem waiters, com status correspondente."""
        return [
            (name, entry) for name, entry in self._registry.items()
            if entry.status == status and entry.waiters == 0
        ]

    def _ram_used_by_offloads(self) -> int:
        return sum(
            entry.vram_mb for entry in self._registry.values()
            if entry.status == ModelStatus.OFFLOADED
        )

    def _can_offload(self, required_mb: float) -> bool:
        return (
            EVICT_OFFLOAD_TO_CPU
            and self._ram_used_by_offloads() + required_mb
                <= ram_offload_limit_mb(EVICT_OFFLOAD_MAX_RAM_PERCENT)
        )

    def _destroy(self, entry: ModelEntry):
        model          = entry.instance
        entry.instance = None
        entry.status   = ModelStatus.UNLOADED
        del model
        gc.collect()
        torch.cuda.empty_cache()

    def _evict_cpu_until_fits(self, required_mb: int, priority: LoadPriority):
        """
        Libera RAM de offloads se necessário, usando o planner para
        escolher o conjunto ótimo de offloads a destruir.
        """
        if self._can_offload(required_mb):
            return

        candidates = [
            (name, entry)
            for name, entry in self._evictable_models(ModelStatus.OFFLOADED)
            if entry.priority > priority  # só remove prioridades piores
        ]

        total_removable = sum(e.vram_mb for _, e in candidates)
        needed_to_free = required_mb - (
            ram_offload_limit_mb(EVICT_OFFLOAD_MAX_RAM_PERCENT)
            - self._ram_used_by_offloads()
        )

        if needed_to_free > total_removable:
            logger.warning(
                f"Not enough RAM to offload the incoming model even after removing all "
                f"lower-priority offloaded models. Need {required_mb}MB but can only "
                f"free {total_removable}MB. The model will be destroyed from VRAM instead."
            )
            return

        try:
            to_destroy = self._planner.select_eviction_candidates(
                candidates=candidates,
                required_vram_mb=needed_to_free,
            )
        except ValueError:
            logger.warning(
                "Planner could not find a valid set to free RAM for offload. "
                "Skipping CPU eviction — model will be destroyed instead."
            )
            return

        for name, entry in to_destroy:
            if self._can_offload(required_mb):
                break
            logger.info(
                f"Removing '{name}' from RAM offload cache to make room "
                f"for a higher-priority model."
            )
            self._destroy(entry)

    def _release(self, entry: ModelEntry):
        if entry.instance is None:
            return
        try:
            if EVICT_OFFLOAD_TO_CPU:
                self._evict_cpu_until_fits(entry.vram_mb, entry.priority)

            if self._can_offload(entry.vram_mb):
                t0 = time.time()
                entry.instance.to("cpu")
                t_transfer = time.time() - t0
                t1 = time.time()
                gc.collect()
                torch.cuda.empty_cache()
                t_cleanup = time.time() - t1
                entry.status = ModelStatus.OFFLOADED
                logger.info(
                    f"Model moved from VRAM to RAM successfully. "
                    f"Transfer took {t_transfer:.2f}s, cleanup took {t_cleanup:.2f}s "
                    f"(total {t_transfer + t_cleanup:.2f}s). "
                    f"{entry.vram_mb}MB of VRAM freed."
                )
            else:
                t0 = time.time()
                self._destroy(entry)
                logger.info(
                    f"Model destroyed and removed from memory. "
                    f"Cleanup took {time.time() - t0:.2f}s. "
                    f"{entry.vram_mb}MB of VRAM freed."
                )
        except Exception as e:
            logger.error(
                f"An error occurred while trying to release the model: {e}. "
                f"Forcing destruction to avoid memory leak.",
                exc_info=True,
            )
            self._destroy(entry)

    def _evict_until_fits(self, required_mb: int):
        """
        Loop de evicção com o planner como motor de seleção.

        Fluxo por iteração:
          1. Verifica se já há VRAM suficiente → sai.
          2. Coleta todos os candidatos LOADED elegíveis.
          3. Roda o planner para encontrar o conjunto ótimo de uma vez.
          4. Evicta todos os selecionados.
          5. Verifica que VRAM foi de fato liberada (guarda contra leaks).
          6. Se não houver candidatos, aplica a lógica de espera configurada.
        """
        attempts = 0

        while free_vram_mb() < required_mb:
            candidates = self._evictable_models(ModelStatus.LOADED)

            if not candidates:
                if EVICT_BLOCK_UNTIL_VRAM_FREE and attempts < EVICT_MAX_WAIT_ATTEMPTS:
                    attempts += 1
                    time.sleep(0.1)
                    continue
                raise NoEvictCandidateError(required_mb, free_vram_mb())

            needed = required_mb - free_vram_mb()

            try:
                to_evict = self._planner.select_eviction_candidates(
                    candidates=candidates,
                    required_vram_mb=needed,
                )
            except ValueError:
                # Candidatos existem mas VRAM total deles é insuficiente
                raise NoEvictCandidateError(required_mb, free_vram_mb())

            vram_before = free_vram_mb()

            names = [name for name, _ in to_evict]
            logger.info(
                f"Planner selected {len(to_evict)} model(s) to evict: {names}. "
                f"Need {needed}MB, candidates offer "
                f"{sum(e.vram_mb for _, e in to_evict)}MB."
            )

            for name, _ in to_evict:
                self._unload(name)

            vram_after = free_vram_mb()
            if vram_after <= vram_before:
                raise VramNotFreedAfterEviction("", vram_before, vram_after)

    # ── load / unload ─────────────────────────────────────────────────────────

    def _unload(self, name: str):
        entry = self._registry[name]
        if entry.status not in (ModelStatus.LOADED, ModelStatus.OFFLOADED):
            return
        if entry.waiters > 0:
            logger.warning(
                f"Cannot evict '{name}' — has {entry.waiters} active request(s). Skipping."
            )
            return
        t0 = time.time()
        self._release(entry)
        entry.event.clear()
        logger.info(f"'{name}' fully unloaded in {time.time() - t0:.2f}s.")

    def _load_sync(self, name: str):
        """Synchronous load — deve ser chamado via asyncio.to_thread."""
        entry = self._registry[name]

        if entry.vram_mb > total_vram_mb():
            raise RuntimeError(
                f"Model '{name}' requires {entry.vram_mb}MB but the GPU only has "
                f"{total_vram_mb()}MB total. This model can never be loaded on this hardware."
            )

        self._evict_until_fits(entry.vram_mb)

        is_offloaded = entry.status == ModelStatus.OFFLOADED and entry.instance is not None
        entry.status = ModelStatus.LOADING

        logger.info(f"Loading '{name}'...")
        torch.cuda.synchronize()
        vram_before = free_vram_mb()
        t0 = time.time()

        if is_offloaded:
            # ── Restauração CPU→GPU ────────────────────────────────────
            logger.info(f"'{name}' was previously offloaded to RAM. Restoring to VRAM.")
            entry.instance.to("cuda")
            restore_time = time.time() - t0

            # Salva o tempo medido para uso futuro no score do planner
            entry.restore_time_sec = restore_time
            logger.debug(
                f"'{name}' restored from RAM to VRAM in {restore_time:.2f}s "
                f"(restore_time_sec updated)."
            )
        else:
            # ── Carregamento do disco ─────────────────────────────────
            # Tempo de disco é ignorado no score — não salvo em restore_time_sec
            entry.instance = entry.model_class()
            entry.load_time_sec = time.time() - t0
            logger.debug(f"'{name}' loaded from disk in {entry.load_time_sec:.2f}s (load_time_sec updated).")

        torch.cuda.synchronize()
        entry.vram_mb = vram_before - free_vram_mb()
        entry.status  = ModelStatus.LOADED

        logger.info(
            f"'{name}' is ready. "
            f"Load time: {time.time() - t0:.2f}s. "
            f"VRAM used: {entry.vram_mb}MB."
        )

    async def load(self, name: str):
        self._assert_registered(name)
        self._assert_loadable(name)
        entry = self._registry[name]

        if entry.status == ModelStatus.PENDING:
            entry.event.clear()

        entry.waiters += 1
        try:
            if entry.status != ModelStatus.LOADED:
                async with self._load_lock:
                    if entry.status != ModelStatus.LOADED:  # double-check
                        try:
                            await asyncio.to_thread(self._load_sync, name)
                        except (VramNotFreedAfterEviction, NoEvictCandidateError):
                            entry.status = ModelStatus.PENDING
                            logger.warning(
                                f"'{name}' could not be loaded due to insufficient VRAM. "
                                f"It will be retried on the next request."
                            )
                            raise
                        except Exception:
                            entry.status = ModelStatus.FAILED
                            logger.error(
                                f"'{name}' encountered an unexpected error during loading "
                                f"and has been marked as FAILED.",
                                exc_info=True,
                            )
                            raise
                        finally:
                            entry.event.set()

            await entry.event.wait()
            if entry.status != ModelStatus.LOADED:
                raise RuntimeError(f"'{name}' load failed (status={entry.status.value}).")
        finally:
            entry.waiters -= 1

        return entry.instance

    async def load_all(self):
        """Carrega todos os modelos não-lazy sequencialmente no startup."""
        ordered = sorted(self._registry.items(), key=lambda x: x[1].priority)
        for name, entry in ordered:
            if entry.vram_mb > total_vram_mb():
                msg = (
                    f"Model '{name}' requires {entry.vram_mb}MB but the GPU only has "
                    f"{total_vram_mb()}MB total. This model can never run on this hardware."
                )
                if ABORT_ON_OVERSIZED_MODEL:
                    logger.critical(f"{msg} Aborting startup as configured.")
                    raise SystemExit(1)
                logger.error(f"{msg} Marking as FAILED and skipping.")
                entry.status = ModelStatus.FAILED
                continue

            if entry.lazy:
                logger.debug(
                    f"'{name}' is marked as lazy and will not be loaded at startup."
                )
                continue

            free_mb = free_vram_mb()
            if entry.vram_mb > free_mb:
                logger.warning(
                    f"'{name}' cannot be loaded at startup: requires {entry.vram_mb}MB "
                    f"but only {free_mb}MB available. Will load on demand."
                )
                continue

            try:
                await self.load(name)
            except Exception as e:
                logger.error(f"'{name}' failed to load during startup: {e}")

    # ── get ───────────────────────────────────────────────────────────────────

    @asynccontextmanager
    async def get_model(self, name: str):
        self._assert_registered(name)
        self._assert_loadable(name)
        entry = self._registry[name]
        entry.waiters += 1
        try:
            if entry.status != ModelStatus.LOADED:
                await self.load(name)
            if entry.instance is None:
                raise RuntimeError(
                    f"'{name}' reports as LOADED but has no instance — "
                    f"inconsistent state."
                )
            yield entry.instance
        finally:
            entry.waiters -= 1
            entry.last_used = time.time()
            entry.number_of_requests += 1


# ── singleton e decorator ─────────────────────────────────────────────────────

model_pool = ModelPool()


def register_model(
    name:     str | ModelTypes,
    priority: LoadPriority = LoadPriority.MEDIUM,
    lazy:     bool         = False,
    vram_mb:  int          = 0,
):
    def decorator(model_class: type):
        model_pool.register(name, model_class, priority=priority, lazy=lazy, vram_mb=vram_mb)
        return model_class
    return decorator