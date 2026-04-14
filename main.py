import asyncio
import io
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI
from starlette.responses import StreamingResponse, JSONResponse
import soundfile as sf

from exception_handler import register_exception_handlers
from models.example_models import ExampleModel, ExampleModel50MB, ExampleModel100MB, ExampleModel900MB, \
    ExampleModel2000MB, ExampleModel9999MB, ExampleModel1500MB, ExampleModel500MB, ExampleModel3000MB, ExampleFailed, \
    InfinityWaitModel
from model_pool import model_pool, ModelTypes, LoadPriority
from models.qwen_models import QwenCustomVoiceModel
from serializers import SpeechRequest

# sudo apt install sox
from contextlib import asynccontextmanager



@asynccontextmanager
async def lifespan(app: FastAPI):
    # CENARIO 01 - Demonstração de api funcionando quando os modelos estão carregando.
    # CENARIO 02 - Demonstração de prioridade
    model_pool.register(ModelTypes.EXAMPLE_3000MB,  ExampleModel3000MB, priority=LoadPriority.CRITICAL,   vram_mb=3000)
    # model_pool.register(ModelTypes.Infinity,  InfinityWaitModel,   priority=LoadPriority.LOW, vram_mb=1)


    # CENARIO 03 - Demonstração da POOL caso os modelos definidos na startup (SOMADOS) ultrapassem o limite de memória da gpu.
    # model_pool.register(ModelTypes.EXAMPLE_3000MB, ExampleModel3000MB, priority=LoadPriority.MEDIUM, vram_mb=3000)
    model_pool.register(ModelTypes.QWEN_TTS_06B_CUSTOM, QwenCustomVoiceModel, priority=LoadPriority.LOW, vram_mb=2184)

    # CENARIO 04 - Demonstração do comportamento POOL quando um usuário faz requisição, mas não existe candidatos para substituição.
    # caso 01  - configuração de espera por liberação de memória desativada.
    # caso 02  - quando ativada demonstrar quanto tempo uma requisição pode esperar pela liberação de memória. Objetivo: evitar looping infinito.
    # model_pool.register(ModelTypes.QWEN_TTS_06B_CUSTOM,  QwenCustomVoiceModel,   priority=LoadPriority.LOW, vram_mb=2184)
    # model_pool.register(ModelTypes.EXAMPLE_3000MB,  ExampleModel3000MB, priority=LoadPriority.MEDIUM,   vram_mb=3000, lazy=True)

    # CENARIO 05 - Demonstração do ganho de tempo de carregamento de modelo utilizando a estratégia de EVICT_OFFLOAD_TO_CPU.
    # model_pool.register(ModelTypes.QWEN_TTS_06B_CUSTOM,  QwenCustomVoiceModel,   priority=LoadPriority.LOW, vram_mb=2184)
    # model_pool.register(ModelTypes.EXAMPLE_3000MB,  ExampleModel3000MB, priority=LoadPriority.MEDIUM,   vram_mb=3000, lazy=True)

    # CENARIO 06 - Demonstração de como  a Model Pool escolhe o modelo para ser liberado da GPU.
    model_pool.register(ModelTypes.EXAMPLE_500MB_A,  ExampleModel500MB, priority=LoadPriority.LOW,   vram_mb=500)
    model_pool.register(ModelTypes.EXAMPLE_500MB_B,  ExampleModel500MB, priority=LoadPriority.LOW,   vram_mb=500)
    # model_pool.register(ModelTypes.EXAMPLE_3000MB,  ExampleModel3000MB, priority=LoadPriority.MEDIUM,   vram_mb=3000, lazy=True)

    # CENARIO 07 - Demonstração do comportamento POOL quando existe algum modelo com tamanho maior que o limite de memória da gpu.
    # model_pool.register(ModelTypes.GIGANTE, ExampleModel9999MB, priority=LoadPriority.CRITICAL, vram_mb=9999)


    asyncio.get_event_loop().create_task(model_pool.load_all())
    yield







app = FastAPI(lifespan=lifespan)
register_exception_handlers(app)


# TODO: tentar achar euristica para definir esse max worker, ou deixe configurável
# TODO: destacar motivo da sua existência
executor = ThreadPoolExecutor(max_workers=4)


@app.post("/v1/audio/speech")
async def create_speech(body: SpeechRequest):
    async with model_pool.get_model(body.model.value) as model:
        params = body.model_dump()
        params.update(params.pop("extra") or {})

        loop = asyncio.get_running_loop()
        wav, sr = await loop.run_in_executor(executor, lambda: model.speech(**params))

        buffer = io.BytesIO()
        sf.write(buffer, wav, sr, format="wav")
        buffer.seek(0)

        return StreamingResponse(buffer, media_type="audio/wav")
