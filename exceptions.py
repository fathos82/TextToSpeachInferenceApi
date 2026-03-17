class VramNotFreedAfterEviction(Exception):
    """Eviction executado mas VRAM não foi liberada."""
    def __init__(self, before: int, after: int):
        super().__init__(
            f"Evict não liberou VRAM "
            f"(antes={before}MB, depois={after}MB)"
        )
class NoEvictCandidateError(RuntimeError):

    def __init__(self, required_mb: int, free_mb: int):
        self.required_mb = required_mb
        self.free_mb     = free_mb
        super().__init__(
            f"Não foi possível alocar {required_mb}MB de VRAM — "
            f"só há {free_mb}MB livres. "
            f"Não foi possível descarregar nenhum modelo pois todos estão em uso no momento."
        )