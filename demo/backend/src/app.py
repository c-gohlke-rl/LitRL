from __future__ import annotations

from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import cache
from threading import Lock
from typing import TYPE_CHECKING, Annotated, Any, AsyncGenerator, Generator

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from loguru import logger

from litrl.algo.mcts.agent import MCTSAgent
from litrl.env.typing import GymId, PettingZooId
from src.app_state import AppState, best_alphago, best_sac_agent
from src.huggingface.huggingface_client import HuggingFaceClient
from src.typing import BotResponseType, CpuConfig, GridResponseType, ObserveResponseType

if TYPE_CHECKING:
    from pathlib import Path


def stream_mp4(mp4_path: Path) -> StreamingResponse:
    def iter_file() -> Generator[bytes, Any, None]:
        with mp4_path.open(mode="rb") as env_file:
            yield from env_file

    return StreamingResponse(content=iter_file(), media_type="video/mp4")


MAX_GAMES = 64
GAME_ID_MAX_LENGTH = 64
_games: OrderedDict[str, AppState] = OrderedDict()
_games_lock = Lock()


def get_app_state(x_game_id: Annotated[str, Header(min_length=1, max_length=GAME_ID_MAX_LENGTH)]) -> AppState:
    """Return the game of the visitor named by the `X-Game-Id` header, starting one on their first request.

    Only the `MAX_GAMES` most recently played games are kept; an evicted visitor starts over on an empty board.
    """
    with _games_lock:
        if x_game_id in _games:
            _games.move_to_end(x_game_id)
        else:
            if len(_games) >= MAX_GAMES:
                evicted_id, _ = _games.popitem(last=False)
                logger.warning(f"{MAX_GAMES} games are in play, dropping the least recently played one: {evicted_id!r}")
            _games[x_game_id] = AppState(np.random.default_rng())
        return _games[x_game_id]


def exclusive_game(
    app_state: Annotated[AppState, Depends(dependency=get_app_state)],
) -> Generator[AppState, None, None]:
    """Hand out the visitor's game for one change at a time; a bot's search can hold it for seconds."""
    if not app_state.lock.acquire(blocking=False):
        raise HTTPException(status.HTTP_409_CONFLICT, "the game is busy with another move")
    try:
        yield app_state
    finally:
        app_state.lock.release()


@cache
def get_hf_client() -> HuggingFaceClient:
    """Build the client once: creating it lists the model repo and downloads every environment's video."""
    return HuggingFaceClient()


connect_four_router = APIRouter()


@connect_four_router.post(path="/connect_four/play", response_model=GridResponseType)
def endpoint_play(
    action: int,
    app_state: Annotated[AppState, Depends(dependency=exclusive_game)],
) -> GridResponseType:
    if app_state.is_over():
        raise HTTPException(status.HTTP_409_CONFLICT, "the game is over")
    if not app_state.is_humans_turn():
        raise HTTPException(status.HTTP_409_CONFLICT, "it is the bot's turn")
    if not app_state.is_legal(action):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"column {action} cannot be played")
    return app_state.step(action)


@connect_four_router.get(path="/connect_four/observe", response_model=ObserveResponseType)
def endpoint_observe(
    app_state: Annotated[AppState, Depends(dependency=get_app_state)],
) -> ObserveResponseType:
    busy = app_state.lock.locked()  # read before the board: once the game is free, the board holds the move
    response = app_state.observe()
    return ObserveResponseType(grid=response.grid, outcome=response.outcome, turn=response.turn, busy=busy)


@connect_four_router.post(path="/connect_four/bot_play", response_model=BotResponseType)
def endpoint_bot_play(
    cpu_config: CpuConfig,
    app_state: Annotated[AppState, Depends(dependency=exclusive_game)],
) -> BotResponseType:
    if app_state.is_over():
        raise HTTPException(status.HTTP_409_CONFLICT, "the game is over")
    if app_state.is_humans_turn():
        raise HTTPException(status.HTTP_409_CONFLICT, "it is the human's turn")
    app_state.set_config(cpu_config)
    action = app_state.get_action()
    response = app_state.step(action)
    return BotResponseType(
        grid=response.grid,
        outcome=response.outcome,
        turn=response.turn,
        action=action,
    )


@connect_four_router.get(path="/connect_four/bot_progress", response_model=float)
def endpoint_bot_progress(
    app_state: Annotated[AppState, Depends(dependency=get_app_state)],
) -> float:
    if isinstance(app_state.agent, MCTSAgent):
        if app_state.agent.mcts is None:
            return 1.0
        return float(app_state.agent.mcts.root.visits / app_state.agent.mcts.cfg.simulations)
    return 1.0


@connect_four_router.get(path="/connect_four/reset", response_model=GridResponseType)
def endpoint_reset(
    app_state: Annotated[AppState, Depends(dependency=exclusive_game)],
) -> GridResponseType:
    return app_state.reset()


videos_router = APIRouter()


@videos_router.get(path="/get_huggingface_video")
def endpoint_get_huggingface_video(
    env_id: GymId | PettingZooId,
    hf_client: Annotated[HuggingFaceClient, Depends(dependency=get_hf_client)],
) -> StreamingResponse:
    if env_id.value not in hf_client.mp4_paths:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"no video is published for {env_id.value}")
    return stream_mp4(mp4_path=hf_client.mp4_paths[env_id.value])


@videos_router.get(path="/video_environments", response_model=list[GymId])
def endpoint_video_environments(
    hf_client: Annotated[HuggingFaceClient, Depends(dependency=get_hf_client)],
) -> list[GymId]:
    """List the environments the demo shows as a video; Connect Four has one too, but the demo lets you play it."""
    return [GymId(env) for env in hf_client.mp4_paths if env in GymId]


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    """Build the Hub client and load the Connect Four models before the first request.

    If one fails, the first request that needs it builds it.
    """
    try:
        get_hf_client()
    except Exception:  # noqa: BLE001 pylint: disable=broad-exception-caught  # the game needs no Hub client
        logger.exception("Could not build the Hugging Face client at startup")
    try:
        best_sac_agent()
    except Exception:  # noqa: BLE001 pylint: disable=broad-exception-caught  # the other opponents need no policy
        logger.exception("Could not load the Connect Four policy at startup")
    try:
        best_alphago()
    except Exception:  # noqa: BLE001 pylint: disable=broad-exception-caught  # the other opponents need no networks
        logger.exception("Could not load the AlphaGo networks at startup")
    yield


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    async def redirect_to_docs() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.exception_handler(exc_class_or_status_code=RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        logger.debug(f"url: {request.url}")
        if hasattr(request, "_body"):
            logger.debug(f"body: {request._body.decode()}")  # noqa: SLF001
        logger.debug(f"header: {request.headers}")
        logger.error(f"{request}: {exc}")
        message = "; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors())
        return JSONResponse(content={"message": message}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)

    app.include_router(connect_four_router)
    app.include_router(videos_router)
    app.add_middleware(
        middleware_class=CORSMiddleware,
        allow_origins="*",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app
