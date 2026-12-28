"""可选的运营沙盘。仅在通过后台鉴权后加载实验，连续模拟按启动指令推进。"""
import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .common import Blocked


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    budget: int = Field(default=360, ge=0, le=2000)
    slots: int = Field(default=2, ge=0, le=8)
    online: bool = False


def sandbox_router(store, model):
    simulation = worker = wake = None

    def get_simulation():
        nonlocal simulation
        with store.lock:
            if simulation is None:
                from .continuous import Simulation
                simulation = Simulation(store, model)
            return simulation

    async def advance(sim, event):
        from .continuous import INTERVAL
        while sim.running:
            try:
                await asyncio.to_thread(sim.advance, True)
            except Blocked:
                pass  # 暂停或版本变化使进行中的计算失效
            except Exception as exc:
                await asyncio.to_thread(sim.control, "pause")
                sim.error = "模拟暂停，请检查服务日志"
                logging.getLogger(__name__).error("模拟失败 %s", type(exc).__name__)
            if sim.running:
                try:
                    await asyncio.wait_for(event.wait(), timeout=INTERVAL)
                except asyncio.TimeoutError:
                    pass
                event.clear()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            if simulation is not None and simulation.running:
                await asyncio.to_thread(simulation.control, "pause")
            if worker is not None and not worker.done():
                wake.set()
                await worker

    router = APIRouter(prefix="/api/operations", lifespan=lifespan)

    @router.post("/improvement/{action}")
    def replay(action: Literal["preview", "approve", "skip"]):
        from .improvement import run
        return run(action)

    @router.get("/continuous")
    def continuous():
        return get_simulation().snapshot()

    @router.post("/continuous/{command}")
    async def control(command: Literal["start", "pause", "step"], body: Controls):
        nonlocal worker, wake
        sim = await asyncio.to_thread(get_simulation)
        try:
            result = await asyncio.to_thread(sim.control, command, **body.model_dump())
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None
        if sim.running and (worker is None or worker.done()):
            wake = asyncio.Event()
            worker = asyncio.create_task(advance(sim, wake))
        elif wake is not None and command == "pause":
            wake.set()
        return result

    return router
