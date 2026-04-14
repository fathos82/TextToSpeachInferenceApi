# exception_handlers.py
from collections import defaultdict
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from http import HTTPStatus

from exceptions import DebuggableException
from logging_config import get_logger

# todo: replace this to settings.
DEBUG = True

logger = get_logger('api')

def register_exception_handlers(app: FastAPI):

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request, exc: RequestValidationError):
        errors = defaultdict(list)
        for error in exc.errors():
            errors[error["loc"][-1]].append(error["msg"])
        return JSONResponse(errors, status_code=422)

    @app.exception_handler(DebuggableException)
    async def debuggable_handler(request, exc: DebuggableException):
        status = HTTPStatus.INTERNAL_SERVER_ERROR
        if DEBUG:
            return JSONResponse({"debug_message": str(exc.debug_message)}, status_code=status)
        return JSONResponse({"details": str(exc)}, status_code=status)

    @app.exception_handler(Exception)
    async def generic_handler(request, exc: Exception):
        status = HTTPStatus.INTERNAL_SERVER_ERROR
        logger.error(f"Unexpect error: {Exception}", exc_info=True)
        if DEBUG:
            return JSONResponse({"debug_message": f"Erro Inesperado: {exc}"}, status_code=status)
        return JSONResponse({"details": "Erro interno do servidor."}, status_code=status)


