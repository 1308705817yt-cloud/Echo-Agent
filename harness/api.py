"""零售工作台 API。桌面便捷入口仅向本机同源页面开放。"""
import asyncio
import threading
import logging
from contextlib import asynccontextmanager
import hmac
import os
import secrets
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Depends, Header, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ConfigDict
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import retail_api, alerts, operations, learning
from .patrol_agent import Investigator
from .aftersales import transition
from .service import configured_service
from .common import Blocked, dump
from .dialogue import summary_interval
from .runtime import Conflict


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


class AlertAction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    action: Literal["confirm", "execute", "review", "dismiss"]
    version: int = Field(ge=1)
    owner: str = Field(min_length=1, max_length=40)
    note: str = Field(min_length=1, max_length=500)


class InvestigationBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    limit: int = Field(ge=0, le=120)


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=0, strict=True)


def event(name, value):
    return f"event: {name}\ndata: {dump(value)}\n\n"


def create_app(service=None, admin_token=None, *, local_test=False):
    service = service or configured_service()
    store = service.store
    sandbox = not store.retail and os.getenv("HARNESS_SANDBOX", "1") == "1"
    admin_token = admin_token or os.getenv("HARNESS_ADMIN_TOKEN")
    local_test = local_test and store.retail and not admin_token
    admin_token = admin_token or secrets.token_urlsafe(20)

    agent = Investigator(service, InvestigationBudget(limit=int(os.getenv("HARNESS_PATROL_DAILY_CALLS", "0"))).limit)
    scan_lock = threading.Lock()
    loop = scan_needed = research_needed = None

    def wake(signal=None):
        if loop is not None:
            loop.call_soon_threadsafe((signal or scan_needed).set)

    def run_scan():
        with scan_lock:
            report = operations.scan(store, kb=service.tools.kb)
        wake(research_needed)
        return report

    @asynccontextmanager
    async def lifespan(app):
        nonlocal loop, scan_needed, research_needed
        scan_needed, research_needed = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()
        stop = False

        async def worker(signal, job):
            while not stop:
                try:
                    await asyncio.wait_for(signal.wait(), timeout=60)
                except asyncio.TimeoutError:
                    pass
                if stop:
                    break
                signal.clear()
                try:
                    more = await asyncio.to_thread(job)
                    if signal is research_needed and more:
                        signal.set()
                except Exception as exc:
                    logging.getLogger(__name__).error("巡检失败 %s", type(exc).__name__)
                if signal is scan_needed:
                    await asyncio.sleep(.15)  # 合并突发事件，不阻塞客服请求。

        scan_needed.set()
        tasks = [asyncio.create_task(worker(scan_needed, run_scan)),
                 asyncio.create_task(worker(research_needed, agent.run_one))]
        try:
            yield
        finally:
            stop = True
            scan_needed.set()
            research_needed.set()
            await asyncio.gather(*tasks)
            loop = None

    app = FastAPI(title="Echo-Agent · 售后工作台", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    def local_page(request: Request):
        return bool(local_test and request.client and request.client.host == "127.0.0.1"
                    and request.url.hostname in {"127.0.0.1", "localhost"}
                    and request.headers.get("sec-fetch-site") == "same-origin"
                    and request.headers.get("origin", "") in ("", f"http://{request.url.netloc}"))

    def admin(request: Request, authorization: str = Header("")):
        if local_page(request) and request.headers.get("x-harness-local") == "1":
            return
        if not hmac.compare_digest(authorization.encode(), f"Bearer {admin_token}".encode()):
            raise HTTPException(403, "需要后台身份")

    staff = [Depends(admin)]
    customers = {} if store.retail else {owner: os.getenv("HARNESS_" + owner.upper() + "_TOKEN")
                 for owner in ("alice", "bob")}
    tokens = [v for v in customers.values() if v]
    if len(tokens) != len(set(tokens)) or admin_token in tokens:
        raise ValueError("客户和审批口令必须各自独立")

    if store.retail:
        retail_api.mount(app,store,staff,wake)

    def customer(x_customer_token: str = Header("")):
        if store.retail:
            return retail_api.session(store,x_customer_token)
        if not tokens:
            return "alice"  # 仅本地演示
        for owner, token in customers.items():
            if token and hmac.compare_digest(token.encode(), x_customer_token.encode()):
                return owner
        raise HTTPException(401, "需要客户身份")

    def for_session(owner,sid):
        if store.retail:
            if owner["sid"] != sid:
                raise HTTPException(403,"客户会话不匹配")
            return owner["owner"]
        return owner

    @app.get("/")
    def index():
        return FileResponse(Path(__file__).with_name("index.html"),
                            headers={"Content-Security-Policy": "frame-ancestors 'none'"})

    @app.get("/retail.js")
    def retail_script():
        return FileResponse(Path(__file__).with_name("retail.js"), media_type="application/javascript")

    @app.get("/api/runtime")
    def runtime(request: Request):
        return {"local_test": local_page(request),
                "model": "DeepSeek" if service.model is not None else
                ("仅查询与人工登记" if service.limited else "离线模拟"),
                "version": service.version, "customer_auth": store.retail or bool(tokens), "retail":store.retail,
                "routed": service.routed, "sandbox": sandbox,
                "workflow": "two_call" if service.routed else "local",
                "case_state": "v1" if service.routed else None,
                "answer_format": "natural" if service.routed else "local",
                "user_history": "session" if service.routed else "local",
                "query_history": service.routed,
                "summary_interval": summary_interval() if service.routed else 0,
                "embedding": "BGE" if getattr(service.tools.kb.embed,"calibrated",False)
                else ("概念向量" if hasattr(service.tools.kb.embed,"__name__") else "本地向量服务")}

    @app.post("/api/chat")
    def chat(message: Message, owner: str = Depends(customer)):
        owner = for_session(owner,message.session_id)
        try:
            answer = service.chat(owner, message.session_id, message.question, request_id=message.request_id)
            wake()
            return answer
        except Conflict as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/stream")
    async def stream(message: Message, owner: str = Depends(customer)):
        owner = for_session(owner,message.session_id)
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
                    wake()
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
        owner = for_session(owner,session_id)
        row = store.trace(turn_id)
        if not row or row["owner"] != owner or row["sid"] != session_id:
            raise HTTPException(404)
        return row

    @app.post("/api/turns/{turn_id}/feedback")
    def rate(turn_id: str, body: Feedback, owner: str = Depends(customer)):
        owner = for_session(owner,body.session_id)
        if not store.rate(owner, body.session_id, turn_id, body.helpful):
            raise HTTPException(404)
        wake()
        return {"saved": True}

    if sandbox:
        from .sandbox_api import sandbox_router
        app.include_router(sandbox_router(store, service.model), dependencies=staff)

    @app.get("/api/operations", dependencies=staff)
    def operations_queue():
        return operations.dashboard(store)

    @app.post("/api/operations/scan", dependencies=staff)
    def scan():
        return run_scan()

    @app.get("/api/operations/alerts", dependencies=staff)
    def center(offset: int = 0):
        return dict(alerts.page(store, max(0, offset)), budget=agent.usage())

    @app.post("/api/operations/investigation", dependencies=staff)
    def configure(body: InvestigationBudget):
        try:
            report = agent.configure(body.limit)
            wake(research_needed)
            return report
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/operations/alerts/{key}/retry", dependencies=staff)
    def retry(key: int, body: Receipt):
        try:
            agent.retry(key, body.version)
            wake(research_needed)
            return {"queued": True}
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/operations/alerts/{key}", dependencies=staff)
    def handle(key: int, body: AlertAction):
        try:
            record = alerts.act(store, key, **body.model_dump())
            wake()
            return record
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/tickets/{ticket}/reply", dependencies=staff)
    def reply(ticket: str, body: Review):
        try:
            result = operations.reply(store, ticket, body.note)
            wake()
            return result
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    @app.post("/api/tickets/{ticket}/claim", dependencies=staff)
    def claim(ticket: str):
        try:
            result = operations.claim(store, ticket)
            wake()
            return result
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
            result = transition(store, order_id, action, body.version)
            wake()
            return result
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
            result = service.tools.resolve(ticket, decision, body.note if body else "")
            wake()
            return result
        except Blocked as exc:
            raise HTTPException(409, str(exc)) from None

    return app
