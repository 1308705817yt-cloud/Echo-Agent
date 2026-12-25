"""本地演示 API。后台令牌只通过终端或环境变量提供。"""
import asyncio
import logging
import sqlite3
from datetime import date
from functools import lru_cache
from contextlib import asynccontextmanager, closing, contextmanager
import hmac
import os
import secrets
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Depends, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .business import Blocked
from . import operations, learning
from .aftersales import transition
from .service import configured_service
from .store import dump
from .continuous import INTERVAL, Simulation
from . import csds, olist, olist_replay

OlistMode = Literal["arrived","due"]


class Controls(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    budget: int = Field(default=360, ge=0, le=2000)
    slots: int = Field(default=2, ge=0, le=8)
    online: bool = False


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    session_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    question: str = Field(min_length=1, max_length=500)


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


class Accounting(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cost_cents: int = Field(ge=0, le=10**10)
    benefit_cents: int = Field(ge=0, le=10**10)


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=0, strict=True)


def event(name, value):
    return f"event: {name}\ndata: {dump(value)}\n\n"


def create_app(service=None, admin_token=None, *, olist_path=olist.DATABASE, csds_root=csds.ROOT):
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

    app = FastAPI(title="回声 · 客服工作台", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    def admin(authorization: str = Header("")):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {admin_token}".encode()):
            raise HTTPException(403, "需要后台身份")

    staff = [Depends(admin)]

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).with_name("index.html"))

    @app.get("/api/runtime")
    def runtime():
        return {"model": "DeepSeek" if service.model is not None else "离线规则",
                "version": service.version,
                "embedding": "BGE" if getattr(service.tools.kb.embed,"calibrated",False)
                else ("概念向量" if hasattr(service.tools.kb.embed,"__name__") else "本地向量服务")}

    @app.post("/api/chat")
    def chat(message: Message):
        return service.chat("alice", message.session_id, message.question)

    @app.post("/api/stream")
    async def stream(message: Message):
        async def generate():
            queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def notify(label):
                loop.call_soon_threadsafe(queue.put_nowait, label)

            async def work():
                try:
                    return await asyncio.to_thread(service.chat, "alice", message.session_id,
                                                   message.question, notify)
                finally:
                    queue.put_nowait(None)

            yield event("step", "收到提问")
            task = asyncio.create_task(work())
            while (label := await queue.get()) is not None:
                yield event("step", label)
            try:
                data = await task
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
    def trace(turn_id: str, session_id: str):
        row = store.trace(turn_id)
        if not row or row["owner"] != "alice" or row["sid"] != session_id:
            raise HTTPException(404)
        return row

    @app.post("/api/turns/{turn_id}/feedback")
    def rate(turn_id: str, body: Feedback):
        if not store.rate("alice", body.session_id, turn_id, body.helpful):
            raise HTTPException(404)
        return {"saved": True}

    @app.get("/api/operations/continuous", dependencies=staff)
    def continuous():
        return simulation.snapshot()

    @contextmanager
    def historical():
        if not olist_path.is_file():
            raise HTTPException(404, "请先运行 python -m harness.olist import")
        try:
            with closing(olist.connect(olist_path)) as db:
                olist.metadata(db)
                yield db
        except (sqlite3.DatabaseError, ValueError, OSError):
            raise HTTPException(503, "请检查 Olist 数据库版本和完整性") from None

    @app.get("/api/operations/csds", dependencies=staff)
    def csds_overview(response: Response):
        response.headers["Cache-Control"] = "no-store"
        try:
            return csds.status(csds_root)
        except (sqlite3.Error, OSError, ValueError, KeyError):
            raise HTTPException(503, "请检查 CSDS 开发库与验证报告") from None

    @app.get("/api/operations/csds/{split}/{number}", dependencies=staff)
    def csds_case(split: Literal["train", "val"], number: int, response: Response):
        response.headers["Cache-Control"] = "no-store"
        try:
            return csds.preview(csds_root, split, number)
        except LookupError:
            raise HTTPException(404, "没有这条开发样本") from None
        except (sqlite3.Error, OSError, ValueError):
            raise HTTPException(503, "请检查 CSDS 开发库") from None

    @app.get("/api/operations/olist", dependencies=staff)
    def olist_overview(mode: OlistMode = "arrived"):
        if not olist_path.is_file():
            return dict(available=False)
        with historical() as db:
            return dict(available=True, model_available=service.model is not None,
                        **olist.metadata(db), mode=mode, summary=olist_replay.summary(db),
                        weeks=olist_replay.timeline(db,mode))

    def replay_week(mode, week, online):
        if week.weekday()!=0 or not 2<=week.year<=9998:
            raise HTTPException(422, "请选择有效周一日期")
        if online and service.model is None:
            raise HTTPException(409, "当前未启用在线模型")
        with historical() as db:
            return olist_replay.investigate_week(db,mode,week,service.model if online else None)

    @app.get("/api/operations/olist/week", dependencies=staff)
    def olist_week(week: date, mode: OlistMode = "arrived"):
        return replay_week(mode,week,False)

    @app.post("/api/operations/olist/investigate", dependencies=staff)
    def olist_investigation(week: date, mode: OlistMode = "arrived"):
        return replay_week(mode,week,True)

    @app.post("/api/operations/continuous/{command}", dependencies=staff)
    def control(command: Literal["start", "pause", "step"], body: Controls):
        try:
            return simulation.control(command, **body.model_dump())
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/api/operations/sandbox", dependencies=staff)
    @lru_cache(maxsize=8)
    def sandbox(agents: int = Query(3, ge=1, le=8)):
        from .sandbox import experiment
        return experiment(agents)

    @app.get("/api/operations/walkthrough", dependencies=staff)
    @lru_cache(maxsize=1)
    def walkthrough():
        from .lab import walkthrough as demo
        return demo()

    @app.post("/api/tickets/{ticket}/assign/{team}", dependencies=staff)
    def assign(ticket: str, team: Literal["一线","售后专员","主管"]):
        from .followup import assign
        try:
            return assign(store, ticket, team)
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.get("/api/operations", dependencies=staff)
    def operations_queue(agents: int = Query(3, ge=1, le=8)):
        return operations.dashboard(store, agents=agents)

    @app.get("/api/operations/replay", dependencies=staff)
    @lru_cache(maxsize=8)
    def operations_replay(agents: int = Query(3, ge=1, le=8)):
        from .simulation import compare
        return compare(agents=agents)

    @app.post("/api/operations/scan", dependencies=staff)
    def scan():
        return operations.scan(store)

    @app.post("/api/tickets/{ticket}/claim", dependencies=staff)
    def claim(ticket: str):
        try:
            return operations.claim(store, ticket)
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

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

    @app.post("/api/economics/{turn_id}", dependencies=staff)
    def account(turn_id: str, body: Accounting):
        try:
            learning.account(store, turn_id, body.cost_cents, body.benefit_cents)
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
