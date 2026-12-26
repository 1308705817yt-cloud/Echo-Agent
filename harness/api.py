"""本地演示 API。后台令牌只通过终端或环境变量提供。"""
import asyncio
import logging
from contextlib import asynccontextmanager
import hmac
import os
import secrets
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Depends, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .business import Blocked
from . import operations, learning, improvement
from .aftersales import transition
from .service import configured_service
from .common import dump
from .runtime import Conflict
from .continuous import INTERVAL, Simulation


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    budget: int = Field(default=360, ge=0, le=2000)
    slots: int = Field(default=2, ge=0, le=8)
    online: bool = False


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    question: str = Field(min_length=1, max_length=500)
    request_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_-]{1,64}$")


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    session_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    helpful: bool


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    note: str = Field(default="", max_length=160)


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    unnecessary: bool
    hint: Literal["", "photos", "receipt", "carrier", "policy"] = ""


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=0, strict=True)


def event(name, value):
    return f"event: {name}\ndata: {dump(value)}\n\n"


def create_app(service=None, admin_token=None):
    service = service or configured_service()
    store = service.store
    simulation = Simulation(store, service.model)
    admin_token = admin_token or os.getenv("HARNESS_ADMIN_TOKEN") or secrets.token_urlsafe(20)

    @asynccontextmanager
    async def lifespan(app):
        stop = asyncio.Event()

        async def patrol():
            while not stop.is_set():
                try:
                    await asyncio.to_thread(operations.scan, store)
                except Exception as exc:
                    logging.getLogger(__name__).error("巡检失败 %s", type(exc).__name__)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=60)
                except asyncio.TimeoutError:
                    pass

        async def simulate():
            while not stop.is_set():
                if simulation.running:
                    try:
                        await asyncio.to_thread(simulation.advance, True)
                    except Blocked:
                        pass
                    except Exception as exc:
                        simulation.control("pause")
                        simulation.error = "模拟暂停，请检查服务日志"
                        logging.getLogger(__name__).error("模拟失败 %s", type(exc).__name__)
                try:
                    await asyncio.wait_for(stop.wait(), timeout=INTERVAL if simulation.running else .5)
                except asyncio.TimeoutError:
                    pass

        tasks = [asyncio.create_task(worker()) for worker in (patrol, simulate)]
        try:
            yield
        finally:
            stop.set()
            if simulation.running:
                simulation.control("pause")
            await asyncio.gather(*tasks)

    app = FastAPI(title="Echo-Agent · 售后工作台", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    def admin(authorization: str = Header("")):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {admin_token}".encode()):
            raise HTTPException(403, "需要后台身份")

    staff = [Depends(admin)]
    customers = {owner: os.getenv("HARNESS_" + owner.upper() + "_TOKEN")
                 for owner in ("alice", "bob")}
    tokens = [v for v in customers.values() if v]
    if len(tokens) != len(set(tokens)) or admin_token in tokens:
        raise ValueError("客户和审批口令必须各自独立")

    def customer(x_customer_token: str = Header("")):
        if not tokens:
            return "alice"  # 仅本地演示
        for owner, token in customers.items():
            if token and hmac.compare_digest(token.encode(), x_customer_token.encode()):
                return owner
        raise HTTPException(401, "需要客户身份")

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.get("/api/runtime")
    def runtime():
        return {"model": "DeepSeek" if service.model is not None else
                ("仅查询与人工登记" if service.limited else "离线模拟"),
                "version": service.version, "customer_auth": bool(tokens),
                "autonomous": service.autonomous and not service.limited,
                "dialogue": service.dialogue and not service.limited,
                "ordered_retry": service.ordered_retry and not service.limited,
                "embedding": "BGE" if getattr(service.tools.kb.embed,"calibrated",False)
                else ("概念向量" if hasattr(service.tools.kb.embed,"__name__") else "本地向量服务")}

    @app.post("/api/chat")
    def chat(message: Message, owner: str = Depends(customer)):
        try:
            return service.chat(owner, message.session_id, message.question, request_id=message.request_id)
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/stream")
    async def stream(message: Message, owner: str = Depends(customer)):
        async def generate():
            queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def notify(label):
                loop.call_soon_threadsafe(queue.put_nowait, label)

            async def work():
                try:
                    return await asyncio.to_thread(service.chat, owner, message.session_id,
                                                   message.question, notify, request_id=message.request_id)
                finally:
                    queue.put_nowait(None)

            yield event("step", "收到提问")
            task = asyncio.create_task(work())
            while (label := await queue.get()) is not None:
                yield event("step", label)
            try:
                data = await task
            except Conflict as exc:
                yield event("error", str(exc))
                return
            except Exception:
                yield event("error", "服务暂不可用，请稍后再试。")
                return
            for i in range(0, len(data["answer"]), 8):
                yield event("delta", data["answer"][i:i+8])
                await asyncio.sleep(0)
            yield event("done", data)
        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/turns/{turn_id}")
    def trace(turn_id: str, session_id: str, owner: str = Depends(customer)):
        row = store.trace(turn_id)
        if not row or row["owner"] != owner or row["sid"] != session_id:
            raise HTTPException(404)
        return row

    @app.post("/api/turns/{turn_id}/feedback")
    def rate(turn_id: str, body: Feedback, owner: str = Depends(customer)):
        if not store.rate(owner, body.session_id, turn_id, body.helpful):
            raise HTTPException(404)
        return {"saved": True}

    @app.post("/api/operations/improvement/{action}", dependencies=staff)
    def replay(action: Literal["preview", "approve", "skip"]):
        # 每次重放从同一独立场景开始，不接收线上订单、客户或任意知识文本。
        return improvement.run(action)

    @app.get("/api/operations/continuous", dependencies=staff)
    def continuous():
        return simulation.snapshot()

    @app.post("/api/operations/continuous/{command}", dependencies=staff)
    def control(command: Literal["start", "pause", "step"], body: Controls):
        try:
            return simulation.control(command, **body.model_dump())
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/api/operations", dependencies=staff)
    def operations_queue():
        return operations.dashboard(store)

    @app.post("/api/operations/scan", dependencies=staff)
    def scan():
        return operations.scan(store)

    @app.post("/api/tickets/{ticket}/claim", dependencies=staff)
    def claim(ticket: str):
        try:
            return operations.claim(store, ticket)
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/api/operations/interruptions", dependencies=staff)
    def interruptions():
        return store.rows("""SELECT i.turn_id,i.node,i.attempt,i.error,i.created,r.status
            FROM interruptions i JOIN runs r ON i.turn_id=r.turn_id
            ORDER BY i.created DESC LIMIT 30""")

    @app.get("/api/stats", dependencies=staff)
    def stats():
        return store.stats()

    @app.get("/api/tickets", dependencies=staff)
    def tickets():
        return store.tickets()

    @app.get("/api/notifications", dependencies=staff)
    def notices(after: int = 0):
        return store.rows("SELECT * FROM notifications WHERE id>? ORDER BY id LIMIT 100", after)

    @app.get("/api/refunds", dependencies=staff)
    def refunds():
        return store.refunds()

    @app.post("/api/refunds/{order_id}/{action}", dependencies=staff)
    def receipt(order_id: str, action: Literal["settle", "fail", "retry"], body: Receipt):
        try:
            return transition(store, order_id, action, body.version)
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/assessments/{ticket}", dependencies=staff)
    def assess(ticket: str, body: Assessment):
        try:
            learning.assess(store, ticket, body.unnecessary, body.hint)
            return {"saved": True}
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/tickets/{ticket}/{decision}", dependencies=staff)
    def resolve(ticket: str, decision: Literal["approve", "reject", "close"], body: Review | None = None):
        try:
            return service.tools.resolve(ticket, decision, body.note if body else "")
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    return app
