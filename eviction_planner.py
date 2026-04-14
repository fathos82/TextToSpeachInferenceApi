"""
eviction_planner.py

Planejador de evicção baseado em Knapsack (OR-Tools CP-SAT).
Fecebe uma lista de candidatos e retorna o conjunto ótimo a evictar.

Instalação:
    pip install ortools
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, List, Tuple

from ortools.sat.python import cp_model

if TYPE_CHECKING:
    # Evita import circular — ModelEntry é resolvido em tempo de checagem apenas
    from model_pool import ModelEntry, LoadPriority

logger = logging.getLogger("eviction_planner")


class GPUEvictionPlanner:
    """
    Seleciona o conjunto ótimo de modelos a evictar da GPU usando
    programação por restrições (CP-SAT).

    Objetivo
    --------
    Maximizar o score total dos evictados (piores candidatos primeiro),
    garantindo que a soma de VRAM liberada >= required_vram_mb.

    Score de descartabilidade — sempre em [0.0, 1.0]
    -------------------------------------------------
    Três fatores normalizados, sem dominância por escala:

    idle_score      → tempo ocioso desde last_used, saturado em idle_saturation_h
    priority_score  → baseado em LoadPriority (CRITICAL=0.0 … LOW=1.0)
    reload_score    → inverso do restore_time_sec (CPU→GPU)
                      restore_time_sec=0 (nunca offloaded) → sem penalidade
                      restore_time longo → penaliza evicção

    Pesos (devem somar 1.0):
        w_idle     = 0.40  (mais importante: modelo parado é candidato)
        w_priority = 0.40  (igual: prioridade config é critério forte)
        w_reload   = 0.20  (menor: custo de restauração como desempate)

    Saturações:
        idle_saturation_h   = 2.0   (idle > 2h → score máximo nesse fator)
        reload_saturation_s = 120.0 (restore > 2min → penalidade máxima)

    Fallback
    --------
    Se o solver CP-SAT não encontrar solução dentro de time_limit_ms,
    aplica greedy O(n log n) por score decrescente como garantia de resposta.
    """

    _MAX_PRIORITY_VALUE: int = 3  # LoadPriority.LOW.value

    def __init__(
        self,
        time_limit_ms: float = 50.0,
        scale_factor: int = 1_000,
        # Pesos — devem somar 1.0
        w_requests: float = 0.35,
        w_idle: float = 0.25,
        w_priority: float = 0.30,
        w_reload: float = 0.10,
        # Saturações
        idle_saturation_h: float = 2.0,
        reload_saturation_s: float = 120.0,
        # Saturação de requests — configurável pois o contexto é perdido
        # entre reinicializações (API on-demand). Valor baixo por padrão;
        # persista number_of_requests externamente e ajuste conforme o uso.
        requests_saturation: int = 70,
    ):
        assert abs(w_requests + w_idle + w_priority + w_reload - 1.0) < 1e-6, (
            "Pesos devem somar 1.0"
        )
        self.time_limit_ms = time_limit_ms
        self.scale_factor = scale_factor
        self.w_requests = w_requests
        self.w_idle = w_idle
        self.w_priority = w_priority
        self.w_reload = w_reload
        self.idle_saturation_h = idle_saturation_h
        self.reload_saturation_s = reload_saturation_s
        self.requests_saturation = requests_saturation

    # ------------------------------------------------------------------
    # Ajuste em tempo de execução
    # ------------------------------------------------------------------

    def set_weights(
        self,
        w_requests: float | None = None,
        w_idle: float | None = None,
        w_priority: float | None = None,
        w_reload: float | None = None,
    ) -> None:
        """
        Ajusta os pesos do score em tempo de execução.
        Apenas os pesos informados são alterados — os demais permanecem.
        Os quatro pesos (após a atualização) devem somar 1.0.

        Exemplos
        --------
        # Dar mais peso à prioridade, reduzir idle
        planner.set_weights(w_priority=0.45, w_idle=0.15)

        # Zerar custo de reload redistribuindo entre os outros
        planner.set_weights(w_reload=0.0, w_requests=0.40, w_idle=0.30, w_priority=0.30)
        """
        w_requests = w_requests if w_requests is not None else self.w_requests
        w_idle     = w_idle     if w_idle     is not None else self.w_idle
        w_priority = w_priority if w_priority is not None else self.w_priority
        w_reload   = w_reload   if w_reload   is not None else self.w_reload

        total = w_requests + w_idle + w_priority + w_reload
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Pesos devem somar 1.0 — soma atual: {total:.6f}. "
                f"(w_requests={w_requests}, w_idle={w_idle}, "
                f"w_priority={w_priority}, w_reload={w_reload})"
            )

        self.w_requests = w_requests
        self.w_idle     = w_idle
        self.w_priority = w_priority
        self.w_reload   = w_reload

        logger.info(
            f"Pesos atualizados → requests={w_requests}, idle={w_idle}, "
            f"priority={w_priority}, reload={w_reload}."
        )

    def set_saturations(
        self,
        requests_saturation: int | None = None,
        idle_saturation_h: float | None = None,
        reload_saturation_s: float | None = None,
    ) -> None:
        """
        Ajusta as saturações em tempo de execução.
        Apenas os valores informados são alterados.

        Exemplos
        --------
        # API cresceu — aumentar saturação de requests
        planner.set_saturations(requests_saturation=200)

        # Modelos grandes levam mais tempo para restaurar
        planner.set_saturations(reload_saturation_s=300.0)
        """
        if requests_saturation is not None:
            if requests_saturation <= 0:
                raise ValueError("requests_saturation deve ser > 0.")
            self.requests_saturation = requests_saturation

        if idle_saturation_h is not None:
            if idle_saturation_h <= 0:
                raise ValueError("idle_saturation_h deve ser > 0.")
            self.idle_saturation_h = idle_saturation_h

        if reload_saturation_s is not None:
            if reload_saturation_s <= 0:
                raise ValueError("reload_saturation_s deve ser > 0.")
            self.reload_saturation_s = reload_saturation_s

        logger.info(
            f"Saturações atualizadas → requests={self.requests_saturation}, "
            f"idle={self.idle_saturation_h}h, reload={self.reload_saturation_s}s."
        )

    # ------------------------------------------------------------------
    # Score público
    # ------------------------------------------------------------------

    def get_score(self, entry: "ModelEntry") -> float:
        """
        Retorna a descartabilidade do modelo em [0.0, 1.0].
        Quanto maior, mais candidato a evicção.

        Fatores e pesos
        ---------------
        requests (0.35) → invertido: muitas requisições = menos descartável.
                          Saturado em requests_saturation (configurável).
                          Contexto perdido entre reinicializações on-demand —
                          persista number_of_requests externamente se necessário.
        priority (0.30) → CRITICAL=0.0 … LOW=1.0
        idle     (0.25) → tempo sem uso, saturado em idle_saturation_h
        reload   (0.10) → penaliza evictar modelos lentos de restaurar (CPU→GPU)
        """
        now = time.time()

        # Fator 1: volume de requisições (invertido — mais uso = menos descartável)
        # 0 req  → requests_score=1.0 (nunca foi usado, muito descartável)
        # N>=sat → requests_score=0.0 (muito requisitado, fica na GPU)
        requests_score = 1.0 - min(
            entry.number_of_requests / self.requests_saturation, 1.0
        )

        # Fator 2: prioridade invertida e normalizada
        # CRITICAL=0 → 0.0 (nunca evictar)
        # LOW=3      → 1.0 (candidato ideal)
        priority_score = entry.priority.value / self._MAX_PRIORITY_VALUE

        # Fator 3: tempo ocioso com saturação
        idle_h = (now - entry.last_used) / 3600
        idle_score = min(idle_h / self.idle_saturation_h, 1.0)

        # Fator 4: penalidade de tempo de carga
        # Prioridade: restore_time_sec (CPU→GPU) > load_time_sec (disco) > 0
        #   - restore medido → usa restore (mais relevante para evicção)
        #   - só load medido → usa load como proxy até primeiro offload
        #   - nenhum medido  → sem penalidade (modelo novo, sem histórico)
        effective_load_time = (
            entry.restore_time_sec if entry.restore_time_sec > 0.0
            else entry.load_time_sec
        )
        reload_penalty = min(
            effective_load_time / self.reload_saturation_s, 1.0
        )

        return (
            self.w_requests * requests_score
            + self.w_priority * priority_score
            + self.w_idle     * idle_score
            + self.w_reload   * (1.0 - reload_penalty)
        )

    # ------------------------------------------------------------------
    # Interface principal
    # ------------------------------------------------------------------

    def select_eviction_candidates(
        self,
        candidates: List[Tuple[str, "ModelEntry"]],
        required_vram_mb: int,
    ) -> List[Tuple[str, "ModelEntry"]]:
        """
        Retorna o conjunto ótimo de modelos a evictar.

        Parâmetros
        ----------
        candidates : list[(name, ModelEntry)]
            Candidatos elegíveis (já filtrados: sem waiters, status correto).
        required_vram_mb : int
            VRAM mínima a liberar.

        Retorna
        -------
        list[(name, ModelEntry)]
            Conjunto que maximiza score total com Σ vram >= required_vram_mb.

        Raises
        ------
        ValueError
            Se a VRAM total dos candidatos for insuficiente.
        """
        if not candidates:
            raise ValueError("Nenhum candidato disponível para evicção.")

        total_available = sum(e.vram_mb for _, e in candidates)
        if total_available < required_vram_mb:
            raise ValueError(
                f"Impossível liberar {required_vram_mb}MB — "
                f"apenas {total_available}MB disponíveis nos candidatos."
            )

        # Caso trivial
        if total_available == required_vram_mb:
            return list(candidates)

        n = len(candidates)
        scores_int = [
            int(self.get_score(entry) * self.scale_factor)
            for _, entry in candidates
        ]

        # CP-SAT
        cp = cp_model.CpModel()
        x = [cp.new_bool_var(f"evict_{i}") for i in range(n)]

        cp.add(
            sum(candidates[i][1].vram_mb * x[i] for i in range(n))
            >= required_vram_mb
        )

        # Objetivo lexicográfico via peso:
        #   1. Minimizar VRAM total liberada (não evictar mais que o necessário)
        #   2. Desempate: preferir modelos com score mais alto (piores candidatos)
        #
        # scale_factor garante que VRAM domine o score no desempate:
        #   minimize( Σ vram[i]*x[i] * scale_factor  -  Σ score[i]*x[i] )
        #
        # Assim: entre dois conjuntos com mesma VRAM liberada, o de maior
        # score vence; mas nunca se adiciona um modelo só para aumentar score.
        vram_ints = [candidates[i][1].vram_mb for i in range(n)]
        cp.minimize(
            sum(vram_ints[i] * self.scale_factor * x[i] for i in range(n))
            - sum(scores_int[i] * x[i] for i in range(n))
        )

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit_ms / 1000.0

        status = solver.solve(cp)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            chosen = [candidates[i] for i in range(n) if solver.value(x[i])]
            freed  = sum(e.vram_mb for _, e in chosen)
            logger.debug(
                f"CP-SAT {'OPTIMAL' if status == cp_model.OPTIMAL else 'FEASIBLE'}: "
                f"{len(chosen)} modelo(s) selecionado(s), "
                f"{freed}MB liberados (necessário: {required_vram_mb}MB, "
                f"excesso: {freed - required_vram_mb}MB)."
            )
            return chosen

        # Fallback greedy
        logger.warning(
            "CP-SAT não encontrou solução no tempo limite. "
            "Usando greedy fallback."
        )
        return self._greedy_fallback(candidates, required_vram_mb)

    # ------------------------------------------------------------------
    # Fallback greedy O(n log n)
    # ------------------------------------------------------------------

    def _greedy_fallback(
        self,
        candidates: List[Tuple[str, "ModelEntry"]],
        required_mb: int,
    ) -> List[Tuple[str, "ModelEntry"]]:
        sorted_cands = sorted(
            candidates, key=lambda x: self.get_score(x[1]), reverse=True
        )
        selected, freed = [], 0
        for name, entry in sorted_cands:
            if freed >= required_mb:
                break
            selected.append((name, entry))
            freed += entry.vram_mb
        return selected