import argparse
import os
import secrets

from .service import configured_service
from .store import uid


def main():
    parser = argparse.ArgumentParser(description="本地电商客服演示")
    parser.add_argument("--cli", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--live", action="store_true", help="启用真实模型，可能产生费用")
    parser.add_argument("--project-key", action="store_true", help="优先使用本项目 .env 的 DeepSeek 密钥")
    parser.add_argument("--bge", action="store_true", help="开启本机中文语义检索")
    parser.add_argument("--demo", action="store_true", help="内存沙盘，预置待跟进事项，退出即清空")
    args = parser.parse_args()
    if args.demo:
        os.environ["HARNESS_DB"] = ":memory:"
        os.environ.pop("REDIS_URL", None)
    if args.live:
        os.environ["HARNESS_LIVE"] = "1"
    if args.project_key:
        if not args.live:
            parser.error("--project-key 需要 --live")
        from .model import use_project_key
        use_project_key()
    if args.bge:
        os.environ["HARNESS_BGE"] = "1"
    service = configured_service()
    if args.demo:
        from .simulation import seed_demo
        seed_demo(service.store)
    print("模型模式" if service.model else "离线模拟模式")
    if args.cli:
        sid = uid()
        while True:
            try:
                q = input("你 > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q == "退出":
                break
            if 0 < len(q) <= 500:
                print(service.chat("alice", sid, q)["answer"])
    else:
        import uvicorn
        from .api import create_app
        token = os.getenv("HARNESS_ADMIN_TOKEN")
        if not token:
            token = secrets.token_urlsafe(18)
            print("本次本地演示后台口令", token, flush=True)
        uvicorn.run(create_app(service, token), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
