import gc
import os
import time
import enum
from contextlib import asynccontextmanager
from typing import Dict
from dataclasses import dataclass, field

import torch

from exceptions import VramNotFreedAfterEviction, NoEvictCandidateError
from models import  Model
import asyncio
from utils import free_vram_mb, total_vram_mb, ram_offload_limit_mb

ABORT_ON_OVERSIZED_MODEL = False

EVICT_BLOCK_UNTIL_VRAM_FREE  =True  #os.getenv("EVICT_BLOCK_UNTIL_VRAM_FREE", "true").lower() == "true"
EVICT_MAX_WAIT_ATTEMPTS      = 35  # int(os.getenv("EVICT_MAX_WAIT_ATTEMPTS", "35")) # 35 * 0.1 = 35 seg
EVICT_OFFLOAD_TO_CPU = True # os.getenv("EVICT_OFFLOAD_TO_CPU", "true").lower() == "true"
EVICT_OFFLOAD_MAX_RAM_PERCENT = 50 # float(os.getenv("EVICT_OFFLOAD_MAX_RAM_PERCENT", "50"))



class ModelTypes(enum.Enum):
    QWEN_TTS_06B_CUSTOM = "Qwen3-TTS-12Hz-0.6B-CustomVoice"
    EXAMPLE_50MB_A   = "Example-50MB-A"
    EXAMPLE_50MB_B   = "Example-50MB-B"
    EXAMPLE_100MB    = "Example-100MB"
    EXAMPLE_500MB_A  = "Example-500MB-A"
    EXAMPLE_500MB_B  = "Example-500MB-B"
    EXAMPLE_900MB    = "Example-900MB"
    EXAMPLE_1500MB   = "Example-1500MB"
    EXAMPLE_2000MB   = "Example-2000MB"
    EXAMPLE_3000MB   = "Example-3000MB"
    GIGANTE          = "Example-9999MB"
    EXAMPLE_FAILED = "Example-FAILED"
    Infinity = "Infinity"



class LoadPriority(enum.IntEnum):
    CRITICAL = 0
    HIGH     = 1
    MEDIUM   = 2
    LOW      = 3

class ModelStatus(enum.Enum):
    PENDING  = "pending"
    LOADING  = "loading"
    LOADED   = "loaded"
    UNLOADED = "unloaded"
    OFFLOADED = "offloaded"
    FAILED   = "failed"

@dataclass
class ModelEntry:
    model_class: type
    priority:   LoadPriority  = LoadPriority.MEDIUM
    vram_mb:    int           = 0
    lazy:       bool          = False
    status:     ModelStatus   = ModelStatus.PENDING
    instance:   Model         = None
    last_used:  float         = field(default_factory=time.time)
    waiters:    int           = 0
    event:      asyncio.Event = field(default_factory=asyncio.Event)


class ModelPool:
    def __init__(self):
        self._registry: Dict[str, ModelEntry] = {}
        self._load_lock: asyncio.Lock = asyncio.Lock()


    def get_model_meta(self, name: str) -> type:
        self._assert_registered(name)
        return self._registry[name].model_class

    def register(self, name: str, model_class: type, priority: LoadPriority = LoadPriority.MEDIUM, lazy: bool = False,  vram_mb=0):
        if name in self._registry:
            print(f"Modelo '{name}' já registrado — sobrescrevendo.")
        self._registry[name] = ModelEntry(model_class=model_class, priority=priority, lazy=lazy, vram_mb=vram_mb)


    def _assert_registered(self, name: str):
        if name not in self._registry:
            raise KeyError(f"Modelo '{name}' não registrado.")

    def _assert_loadable(self, name: str):
        if self._registry[name].status == ModelStatus.FAILED:
            raise RuntimeError(f"Modelo '{name}' está marcado como FAILED — verifique os logs.")


    def _loaded_models(self) -> list:
        """Retorna apenas modelos elegíveis para evict — sem waiters e não carregando."""
        return [
            (name, entry) for name, entry in self._registry.items()
            if entry.instance is not None
            and entry.waiters == 0
            and entry.status == ModelStatus.LOADED
        ]

    def _evict_score(self, entry: ModelEntry) -> float:
        time_idle = time.time() - entry.last_used
        return entry.priority + (time_idle / 3600)

    def _ram_used_by_offloads(self) -> int:
        return sum(
            entry.vram_mb for entry in self._registry.values()
            if entry.status == ModelStatus.OFFLOADED
        )

    def _release(self, entry: ModelEntry):
        model = entry.instance

        if model is not None:
            if EVICT_OFFLOAD_TO_CPU and self._ram_used_by_offloads() + entry.vram_mb <= ram_offload_limit_mb(
                    EVICT_OFFLOAD_MAX_RAM_PERCENT):
                try:
                    entry.instance = model.to("cpu")  # ← fica em instance, só muda de device
                    entry.status = ModelStatus.OFFLOADED
                    print(f"📦 '{entry}' movido para CPU — {entry.vram_mb}MB liberados da VRAM.")
                except Exception:
                    entry.instance = None
                    del model
                    entry.status = ModelStatus.UNLOADED
            else:
                entry.instance = None
                del model
                entry.status = ModelStatus.UNLOADED

        gc.collect()
        torch.cuda.empty_cache()a\

    def _evict_until_fits(self, required_mb: int):
        attempts = 0
        while free_vram_mb() < required_mb:
            loaded = self._loaded_models()
            if not loaded:
                if EVICT_BLOCK_UNTIL_VRAM_FREE and attempts < EVICT_MAX_WAIT_ATTEMPTS:
                        attempts += 1
                        time.sleep(0.1)
                        continue
                raise NoEvictCandidateError(required_mb, free_vram_mb())
                # raise RuntimeError("Sem modelos elegíveis para evict e VRAM insuficiente.")

            vram_before = free_vram_mb()
            candidate, _ = max(loaded, key=lambda x: self._evict_score(x[1]))
            print(f"⚠️ descarregando '{candidate}' para liberar VRAM...")
            self._unload(candidate)
            vram_later = free_vram_mb()
            if vram_later <= vram_before:
                raise VramNotFreedAfterEviction(vram_before, vram_later)
    # ── load / unload ─────────────────────────────────────────────────────────

    def _unload(self, name: str):
        entry = self._registry[name]
        if entry.instance is None:
            return
        if entry.waiters > 0 or entry.status == ModelStatus.LOADING:
            print(f"'{name}' tem waiters ou está carregando — pulando evict.")
            return
        self._release(entry)
        entry.event.clear()
        print(f"🗑️ '{name}' descarregado")

    async def load_all(self):
        """Carrega todos os modelos não-lazy sequencialmente."""
        ordered = sorted(self._registry.items(), key=lambda x: x[1].priority)
        for name, entry in ordered:
            if entry.lazy:
                print(f"💤 '{name}' ignorado no startup — marcado como lazy.")
                continue

            if entry.vram_mb > total_vram_mb():
                msg = (
                    f"🚨 '{name}' excede a VRAM total da GPU — "
                    f"precisa de {entry.vram_mb}MB mas a GPU tem apenas {total_vram_mb()}MB."
                )
                if ABORT_ON_OVERSIZED_MODEL:
                    print(f"💀 {msg} Encerrando o programa.")
                    raise SystemExit(1)
                print(f"⚠️ {msg} Modelo marcado como FAILED.")
                entry.status = ModelStatus.FAILED
                continue
            if entry.vram_mb > free_vram_mb():
                print(
                    f"💤 '{name}' ignorado no startup — "
                    f"precisa de {entry.vram_mb}MB mas só há {free_vram_mb()}MB livres. "
                    f"Será carregado sob demanda."
                )
                continue
            try:
                await self.load(name)
            except Exception as e:
                print(f"❌ '{name}' falhou ao carregar: {e}")

    def _load_sync(self, name: str):
        """Carregamento síncrono — deve ser chamado via asyncio.to_thread exceto no load_all."""
        entry = self._registry[name]


        if entry.vram_mb > total_vram_mb():
            raise RuntimeError(
                f"Modelo precisa de {entry.vram_mb}MB mas a GPU tem apenas {total_vram_mb()}MB total."
            )

        self._evict_until_fits(entry.vram_mb)

        entry.status = ModelStatus.LOADING
        print(f"⏳ carregando '{name}'...")
        torch.cuda.synchronize()
        vram_before = free_vram_mb()
        if entry.status == ModelStatus.OFFLOADED:
            print(f"⚡ '{name}' restaurando da CPU...")
            entry.instance = entry.instance.to("cuda")
        else:
            entry.instance = entry.model_class()

        torch.cuda.synchronize()
        vram_after = free_vram_mb()

        # Mesmo que o tamanho da memória tenha incorreto na inicialização, o tamanho será corrigido automaticamente:
        entry.vram_mb = vram_before - vram_after

        entry.status   = ModelStatus.LOADED
        entry.event.set()
        print(f"✅ '{name}' carregado — usou {entry.vram_mb}MB de VRAM")


    #TODO: verificar se o modelo não excede o tamanho total

    # ── get ───────────────────────────────────────────────────────────────────
    async def load(self, name: str):
        self._assert_registered(name)
        self._assert_loadable(name)
        entry = self._registry[name]
        entry.waiters += 1

        try:
            if not entry.event.is_set():
                async with self._load_lock:  # ← único lock necessário
                    if entry.instance is None:  # ← double-check substitui entry.lock
                        try:
                            await asyncio.to_thread(self._load_sync, name)
                        except VramNotFreedAfterEviction:
                            entry.status = ModelStatus.PENDING
                            raise
                        except Exception:
                            entry.status = ModelStatus.FAILED
                            raise
                        finally:
                            entry.event.set()

            await entry.event.wait()

            if entry.instance is None:
                raise RuntimeError(
                    f"'{name}' falhou ao carregar (status={entry.status.value})."
                )

        finally:
            entry.waiters -= 1

        return entry.instance



    @asynccontextmanager
    async def get_model(self, name: str):
        self._assert_registered(name)
        self._assert_loadable(name)

        entry = self._registry[name]
        instance = entry.instance
        if entry.status != ModelStatus.LOADED or instance is None:
            instance = await self.load(name)

        entry.waiters += 1
        try:
            yield instance
        finally:
            entry.waiters -= 1
            entry.last_used = time.time()



model_pool = ModelPool()