from pydantic import BaseModel, Field, model_validator
from model_pool import model_pool, ModelTypes
from typing import Any, Literal


class SpeechRequest(BaseModel):
    model: ModelTypes = ModelTypes.EXAMPLE_50MB_A
    input: str = Field(min_length=1, max_length=4096)
    voice: str = Field(default=None)
    instructions: str = Field(default="", description="Instrução de estilo, ex: 'fale com raiva'")
    language: str = Field(default=None),
    response_format: Literal["wav"] = "wav"

    extra: dict = Field()

    @model_validator(mode="after")
    def validate_model_dependents(self):
        model_class = model_pool.get_model_meta(self.model)
        if model_class.languages is not None and len(model_class.languages) > 0:
            if self.language not in model_class.languages:
                raise ValueError(
                    f"Voz '{self.language}' inválida para '{self.model.value}'. "
                    f"Disponíveis: {model_class.languages}"
                )
        if model_class.voices is not None and len(model_class.voices) > 0:
            if self.voice not in model_class.voices:
                raise ValueError(
                    f"Voz '{self.voice}' inválida para '{self.model.value}'. "
                    f"Disponíveis: {model_class.voices}"
                )

        if model_class.extra is not None:
            extra_data = self.extra if isinstance(self.extra, dict) else self.extra.model_dump()
            self.extra = model_class.extra(**extra_data)

        return self