import argparse
import os
import secrets

from .service import configured_service
from .common import uid


def configure_model(args):
    """仅显式选择在线模式时读取密钥，--offline 始终优先。"""
    live = not args.offline and (args.live or os.getenv("HARNESS_LIVE") == "1")
    if live:
        from .model import use_project_key
        use_project_key(prefer_file=args.project_key)
    os.environ["HARNESS_LIVE"] = "1" if live else "0"


def main():
    parser = argparse.ArgumentParser(description="本地电商客服演示")
    parser.add_argument("--cli", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="启用真实模型，可能产生费用")
    mode.add_argument("--offline", action="store_true", help="只使用离线规则，不读取项目密钥")
    parser.add_argument("--project-key", action="store_true", help="优先使用本项目 .env 的 DeepSeek 密钥")
    parser.add_argument("--bge", action="store_true", help="开启本机中文语义检索")
    parser.add_argument("--demo", action="store_true", help="内存沙盘，加载 τ² 快照，退出即清空")
    parser.add_argument("--local-test", action="store_true", help="仅本机调试，自动打开浏览器并简化工作台登录")
    args = parser.parse_args()
    host = os.getenv("HARNESS_HOST", "127.0.0.1")
    if args.local_test and (host != "127.0.0.1" or args.cli):
        parser.error("--local-test 仅用于监听 127.0.0.1 的网页工作台")
    if args.demo:
        os.environ["HARNESS_DB"] = ":memory:"
        os.environ.pop("REDIS_URL", None)
    if args.project_key and not args.live:
        parser.error("--project-key 需要 --live")
    from .retail_data import SNAPSHOT, SOURCE
    if not os.getenv("HARNESS_REPLAY_DIR") and not (SNAPSHOT / SOURCE).is_file():
        parser.error("缺少零售数据。请在项目根目录运行 python -m harness.setup 后重试。")
    configure_model(args)
    if args.bge:
        os.environ["HARNESS_BGE"] = "1"
    service = configured_service(simulation=args.offline or args.demo)
    if service.routed:
        print("任务规划已开启。查询、业务、补查与答复质检。")
    token = os.getenv("HARNESS_ADMIN_TOKEN")
    quick_access = args.local_test and service.store.retail and not token
    if service.store.retail and not quick_access:
        from .retail_api import sample_customers
        print("τ² 中文零售模拟 · 请用下列测试邮箱之一核验，勿填写真实个人资料。")
        for row in sample_customers(service.store):
            print(row["email"],row["statuses"],flush=True)
    print(f"DeepSeek {service.version} · 客服问题、当前会话内的用户消息和自主查询所需的证据摘要会脱敏后发送，按量计费。可用 --offline 关闭。"
          if service.model else "无模型 · 仅查询和人工登记" if service.limited else "离线模拟模式")
    if args.cli:
        sid, owner = uid(), "alice"
        if service.store.retail:
            from .retail_api import Identity, authenticate, session
            credentials = authenticate(service.store, Identity(email=input("模拟客户邮箱 > ")))
            sid = credentials["session_id"]
            owner = session(service.store,credentials["token"])["owner"]
        while True:
            try:
                q = input("你 > ").removeprefix("\ufeff").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.casefold() in ("退出", "quit", "exit"):
                break
            if 0 < len(q) <= 500:
                result = service.chat(owner,sid,q)
                print(result["answer"])
                if service.routed and result.get("transaction_status") == "not_submitted":
                    print("本轮对话未提交交易，办理结果以系统回执为准。")
                if result.get("proposal"):
                    from .retail_actions import confirm
                    yes = input("确认执行以上模拟业务？输入 yes 确认 > ").strip()=="yes"
                    print(confirm(service.store,owner,sid,result["proposal"]["id"],yes)["message"])
    else:
        import uvicorn
        from .api import create_app
        if quick_access:
            print("本机调试 · 可直接选择模拟客户，巡检与审批免输口令。", flush=True)
        elif not token:
            token = secrets.token_urlsafe(18)
            print("本次本地演示后台口令", token, flush=True)
        app = create_app(service, token, local_test=args.local_test)
        if not args.local_test:
            uvicorn.run(app, host=host, port=args.port, access_log=False)
            return

        import webbrowser
        from threading import Thread

        class DesktopServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                port = self.servers[0].sockets[0].getsockname()[1]
                Thread(target=webbrowser.open, args=(f"http://{host}:{port}/",), daemon=True).start()

        config = uvicorn.Config(app, host=host, port=args.port, access_log=False, proxy_headers=False)
        try:
            DesktopServer(config).run()
        except KeyboardInterrupt:
            pass  # 按 Control+C 正常退出。


if __name__ == "__main__":
    main()
