"""初始化演示数据，不启动服务，不读取模型密钥或打开用户工作库。"""
import argparse
from pathlib import Path
import sqlite3
import sys
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tau-dir", type=Path, help="已锁定版本的 τ² 仓库根目录")
    parser.add_argument("--olist-zip", type=Path, help="Olist v2 原始 ZIP")
    parser.add_argument("--retail-only", action="store_true", help="只初始化零售工作台，跳过历史巡检数据")
    args = parser.parse_args()
    if args.retail_only and args.olist_zip:
        parser.error("--retail-only 与 --olist-zip 不能同时使用")
    if Path.cwd() != ROOT:
        parser.error("请从项目根目录运行 python -m harness.setup")
    if sys.version_info < (3, 11):
        parser.error("需要 Python 3.11 或更新版本")
    try:
        from experiments import external, tau_retail
        from .retail_validation import audit
    except ImportError as error:
        parser.error(f"依赖加载失败（{error.name}）。请运行 python -m pip install -r requirements.lock")
    try:
        print("正在准备 τ² 零售快照，首次使用可能需要下载。", flush=True)
        if args.retail_only:
            tau_retail.install(args.tau_dir)
        else:
            print("完整安装还会准备 Olist 和只读索引。", flush=True)
            result = external.install(args.tau_dir, args.olist_zip)
            print(f"Olist 历史订单 {result['orders']['olist']:,} 笔")
        result = audit()
        if result["failures"] or result["unexpected_refunds"]:
            parser.error("离线核验失败，运行 python -m harness.evaluation 查看详细结果")
    except (OSError, ValueError, sqlite3.Error, BadZipFile) as error:
        parser.error(f"数据初始化失败（{error}）。可使用 --tau-dir 和 --olist-zip 指定本地文件，"
                     "仅体验客服可用 --retail-only。详见 experiments/数据接入.md")
    print(f"零售核验通过，共 {result['total']:,} 笔。启动命令为 python -m harness --offline --demo --local-test")


if __name__ == "__main__":
    main()
