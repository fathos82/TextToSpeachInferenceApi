class DebuggableException(Exception):
    def __init__(self, message, debug_message):
        self.debug_message = debug_message



class VramNotFreedAfterEviction(DebuggableException):
    """Eviction executado mas VRAM não foi liberada."""
    def __init__(self, message, before: int, after: int):
        super().__init__(
            "O modelo não está disponível no instante, tente novamente em poucos minutos.",
            debug_message=f"Evict não liberou VRAM "
            f"(antes={before}MB, depois={after}MB)"
        )
class NoEvictCandidateError(DebuggableException):

    def __init__(self, required_mb: int, free_mb: int):
        self.required_mb = required_mb
        self.free_mb     = free_mb
        super().__init__(
            "O modelo não está disponível no instante, tente novamente em poucos minutos.",
            f"Não foi possível alocar {required_mb}MB de VRAM — "
            f"só há {free_mb}MB livres. "
            f"Não foi possível descarregar nenhum modelo pois todos estão em uso no momento."
        )


