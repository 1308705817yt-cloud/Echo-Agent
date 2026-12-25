"""独立研究 API，只在显式构建时启用。"""
import hmac
import sqlite3
from contextlib import closing, contextmanager
from datetime import date
from typing import Literal
from fastapi import FastAPI, Depends, Header, HTTPException, Response
from . import csds, olist, olist_replay

OlistMode = Literal["arrived", "due"]


def create_app(service, admin_token, *, olist_path=olist.DATABASE, csds_root=csds.ROOT):
    if not admin_token:
        raise ValueError("需要实验访问口令")
    app = FastAPI(title="Echo-Agent 实验")
    def admin(authorization: str = Header("")):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {admin_token}".encode()):
            raise HTTPException(403, "需要后台身份")

    staff = [Depends(admin)]

    @contextmanager
    def historical():
        if not olist_path.is_file():
            raise HTTPException(404, "请先运行 python -m experiments.olist import")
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

    return app
