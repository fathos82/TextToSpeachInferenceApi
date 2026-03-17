import asyncio
import io
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from io import BytesIO

from fastapi import FastAPI
from starlette.responses import StreamingResponse, JSONResponse
import soundfile as sf

from models import QwenCustomVoiceModel, ExampleModel, ExampleModel50MB, ExampleModel100MB, ExampleModel900MB, \
    ExampleModel2000MB, ExampleModel9999MB, ExampleModel1500MB, ExampleModel500MB, ExampleModel3000MB, ExampleFailed, \
    InfinityWaitModel
from model_pool import model_pool, ModelTypes, LoadPriority
from serializers import SpeechRequest


# sudo apt install sox
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    # # dois modelos pequenos CRITICAL — nunca devem ser evictados
    # model_pool.register(ModelTypes.EXAMPLE_50MB_A.name,  ExampleModel50MB,   priority=LoadPriority.CRITICAL, vram_mb=50)
    # model_pool.register(ModelTypes.EXAMPLE_50MB_B.name,  ExampleModel50MB,   priority=LoadPriority.CRITICAL, vram_mb=50)
    #
    # # médios com prioridades variadas
    # model_pool.register(ModelTypes.EXAMPLE_500MB_A.name, ExampleModel500MB,  priority=LoadPriority.HIGH,     vram_mb=500)
    # model_pool.register(ModelTypes.EXAMPLE_500MB_B.name, ExampleModel500MB,  priority=LoadPriority.LOW,      vram_mb=500)
    # model_pool.register(ModelTypes.EXAMPLE_900MB.name,   ExampleModel900MB,  priority=LoadPriority.MEDIUM,   vram_mb=900)
    # model_pool.register(ModelTypes.EXAMPLE_2000MB.name,  ExampleModel2000MB, priority=LoadPriority.MEDIUM,   vram_mb=2000)
    #
    # # lazy
    # model_pool.register(ModelTypes.EXAMPLE_100MB.name,   ExampleModel100MB,  priority=LoadPriority.HIGH,     vram_mb=100,  lazy=True)
    # model_pool.register(ModelTypes.EXAMPLE_1500MB.name,  ExampleModel1500MB, priority=LoadPriority.LOW,      vram_mb=1500, lazy=True)
    # model_pool.register(ModelTypes.EXAMPLE_3000MB.name,  ExampleModel3000MB, priority=LoadPriority.MEDIUM,   vram_mb=3000, lazy=True)
    #
    # # impossível
    # model_pool.register(ModelTypes.GIGANTE.name,         ExampleModel9999MB, priority=LoadPriority.LOW,      vram_mb=9999, lazy=True)
    # model_pool.register(ModelTypes.EXAMPLE_FAILED.name,         ExampleFailed, priority=LoadPriority.LOW,      vram_mb=9999, lazy=True)

    # CENARIO 01 - Demonstração de api funcionando quando os modelos estão carregando.
    # CENARIO 02 - Demonstração de prioridade
    # model_pool.register(ModelTypes.Infinity.name,  InfinityWaitModel,   priority=LoadPriority.CRITICAL, vram_mb=3000)
    # model_pool.register(ModelTypes.EXAMPLE_3000MB.name,  ExampleModel3000MB, priority=LoadPriority.MEDIUM,   vram_mb=3000, lazy=True)

    # CENARIO 03 - Demonstração da POOL caso os modelos definidos na startup ultrapassem o limite de memória da gpu.
    # model_pool.register(ModelTypes.QWEN_TTS_06B_CUSTOM.name, QwenCustomVoiceModel, priority=LoadPriority.LOW, vram_mb=True)
    # model_pool.register(ModelTypes.EXAMPLE_3000MB.name, ExampleModel3000MB, priority=LoadPriority.MEDIUM, vram_mb=3000,lazy=True)

    # CENARIO 04 - Demonstração do comportamento POOL quando existe algum modelo com tamanho maior que o limite de memória da gpu.
    # model_pool.register(ModelTypes.GIGANTE.name, ExampleModel9999MB, priority=LoadPriority.CRITICAL, vram_mb=9999)


    # CENARIO 04 - Demonstração do comportamento POOL quando um usuário faz requisição, mas não existe candidato para substituição.
    # caso 01  - configuração de espera por liberação de memoria desativada.
    # caso 02  - quando ativada demonstrar quanto tempo uma requisição pode esperar pela liberação de memória. Objetivo: evitar looping definitions.
    model_pool.register(ModelTypes.QWEN_TTS_06B_CUSTOM.name,  QwenCustomVoiceModel,   priority=LoadPriority.LOW, vram_mb=2184, lazy=True)
    model_pool.register(ModelTypes.EXAMPLE_3000MB.name,  ExampleModel3000MB, priority=LoadPriority.MEDIUM,   vram_mb=3000)


    # model_pool.register(ModelTypes.EXAMPLE_50MB_B.name,  ExampleModel50MB,   priority=LoadPriority.CRITICAL, vram_mb=50, lazy=True)
    # model_pool.register(ModelTypes.EXAMPLE_50MB_A.name,  ExampleModel50MB,   priority=LoadPriority.CRITICAL, vram_mb=50)

    asyncio.get_event_loop().create_task(model_pool.load_all())
    yield
    # cleanup se necessário

app = FastAPI(lifespan=lifespan)
#TODO: tentar achar euristica para definir esse max worker, ou deixe configurável
#TODO: destacar motivo da sua existência
executor = ThreadPoolExecutor(max_workers=4)

@app.post("/v1/audio/speech")
async def create_speech(body: SpeechRequest):
    try:
        async with model_pool.get_model(body.model.name) as model:
            # todo: considerar transferir thread_pool para model pool

            params = body.model_dump()
            params.update(params.pop("extra", {}))

            loop = asyncio.get_running_loop()
            wav, sr = await loop.run_in_executor(executor,lambda: model.speech(**params))

            buffer = io.BytesIO()
            sf.write(buffer, wav, sr, format="wav")

            # await asyncio.to_thread(sf.write, buffer, wav, sr, "WAV") todo: analisar

            buffer.seek(0)

            return StreamingResponse(buffer,media_type="audio/wav",)

        # TODO: tratar possíveis erros

    except Exception as e:
        return JSONResponse({"error": str(e)},status_code=HTTPStatus.INTERNAL_SERVER_ERROR)

# import torch
# import soundfile as sf
# from qwen_tts import Qwen3TTSModel
#
# model = Qwen3TTSModel.from_pretrained(
#     "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
#     device_map="cuda:0",
#     dtype=torch.bfloat16,
#     attn_implementation="flash_attention_2",
# )
#
# # single inference
# wavs, sr = model.generate_custom_voice(
#     text="其实我真的有发现，我是一个特别善于观察别人情绪的人。",
#     language="Chinese", # Pass `Auto` (or omit) for auto language adaptive; if the target language is known, set it explicitly.
#     speaker="Vivian",
#     instruct="用特别愤怒的语气说", # Omit if not needed.
# )
# sf.write("output_custom_voice.ewav", wavs[0], sr)
#
# # batch inference
# wavs, sr = model.generate_custom_voice(
#     text=[
#         "其实我真的有发现，我是一个特别善于观察别人情绪的人。",
#         "She said she would be here by noon."
#     ],
#     language=["Chinese", "English"],
#     speaker=["Vivian", "Ryan"],
#     instruct=["", "Very happy."]
# )
# sf.write("output_custom_voice_1.wav", wavs[0], sr)
# sf.write("output_custom_voice_2.wav", wavs[1], sr)