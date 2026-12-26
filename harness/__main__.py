import argparse
import os
import secrets

from .service import configured_service
from .common import uid


def configure_model(args):
    """仅在启动交互服务时自动选择模型。测试和批量评测各自显式开启。"""
    if args.offline or (not args.live and os.getenv("HARNESS_LIVE") == "0"):
        os.environ["HARNESS_LIVE"] = "0"
        return
    if args.project_key or not os.getenv("DEEPSEEK_API_KEY"):
        from .model import use_project_key
        use_project_key(required=args.project_key)
    os.environ["HARNESS_LIVE"] = "1" if os.getenv("DEEPSEEK_API_KEY") else "0"


def main():
    parser = argparse.ArgumentParser(description="本地电商客服演示")
    parser.add_argument("--cli", action="store_true")
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--autonomous", action="store_true", default=None, help="自主查询、补查和答复，在线默认启用")
    strategy.add_argument("--fixed", action="store_false", dest="autonomous", default=None, help="使用固定流程")
    strategy.add_argument("--ordered-retry", action="store_true", help="只读按序重试，不调用规划模型")
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="启用真实模型，可能产生费用")
    mode.add_argument("--offline", action="store_true", help="只使用离线规则，不读取项目密钥")
    parser.add_argument("--project-key", action="store_true", help="优先使用本项目 .env 的 DeepSeek 密钥")
    parser.add_argument("--bge", action="store_true", help="开启本机中文语义检索")
    parser.add_argument("--demo", action="store_true", help="内存沙盘，预置待跟进事项，退出即清空")
    args = parser.parse_args()
    if args.demo:
        os.environ["HARNESS_DB"] = ":memory:"
        os.environ.pop("REDIS_URL", None)
    if args.project_key and not args.live:
        parser.error("--project-key 需要 --live")
    configure_model(args)
    if args.bge:
        os.environ["HARNESS_BGE"] = "1"
    service = configured_service(simulation=args.offline or args.demo, autonomous=args.autonomous,
                                 ordered_retry=args.ordered_retry)
    if service.dialogue:
        print("模型按需查询、补查与自主答复已开启。可用 --fixed 切换到固定流程。")
    elif service.autonomous:
        print("只读自主规划已开启。" if not service.limited else "缺少模型，仅提供快捷查询。")
    if args.demo:
        from .simulation import seed_demo
        seed_demo(service.store)
    print(f"DeepSeek {service.version} · 客服问题、近期上下文和自主查询所需的证据摘要会脱敏后发送，按量计费。可用 --offline 关闭。"
          if service.model else "无模型 · 仅查询和人工登记" if service.limited else "离线模拟模式")
    if args.cli:
        sid = uid()
        while True:
            try:
                q = input("你 > ").removeprefix("\ufeff").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.casefold() in ("退出", "quit", "exit"):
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
        uvicorn.run(create_app(service, token), host=os.getenv("HARNESS_HOST", "127.0.0.1"), port=args.port, access_log=False)


if __name__ == "__main__":
    main()
