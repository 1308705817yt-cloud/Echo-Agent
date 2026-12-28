"""DeepSeek 适配器。任务规划与回答共用调用预算与审计。"""
import os
import time
from pathlib import Path
from .runtime import model_budget, request_size
from .common import dump

DEFAULT_VERSION = "v4"


PROJECT_ENV = Path(__file__).resolve().parents[1] / ".env"


def use_project_key(*, prefer_file=False):
    """在线入口只读取本项目密钥，不引入额外环境配置。"""
    if not prefer_file and os.getenv("DEEPSEEK_API_KEY", "").strip():
        return
    from dotenv import dotenv_values
    values = dotenv_values(PROJECT_ENV, encoding="utf-8-sig", interpolate=False)
    key = (values.get("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        raise SystemExit("在线模式需要 DEEPSEEK_API_KEY。请配置项目 .env 或改用离线模式。")
    os.environ["DEEPSEEK_API_KEY"] = key


class DeepSeek:
    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                            base_url="https://api.deepseek.com", timeout=10, max_retries=0)
        self.client = client
        self.unavailable = False

    def ask(self, prompt, data, *, turn, stage, on_trim=None, **options):
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": dump(data)}]
        history = data.get("历史用户消息")
        if history and turn is not None:
            # 只在单次请求无法容纳完整历史时按整条消息缩短，保留当前问题、证据与输出空间。
            available = turn.remaining() - options.get("max_tokens", 1024)
            if request_size(messages, options) > available:
                current = {k: v for k, v in data.items() if k != "历史用户消息"}
                current["更早的用户消息因预算已省略"] = True
                low, high = 0, len(history)
                while low < high:
                    n = (low + high + 1) // 2
                    messages[1]["content"] = dump({**current, "历史用户消息": history[-n:]})
                    if request_size(messages, options) <= available:
                        low = n
                    else:
                        high = n - 1
                if low:
                    current["历史用户消息"] = history[-low:]
                messages[1]["content"] = dump(current)
                if on_trim:
                    on_trim()
                turn.record(dict(stage="history_window", target=stage, total=len(history), sent=low))
        return self.complete(messages, turn=turn, stage=stage, **options)

    def complete(self, messages, *, turn, stage, **options):
        t = turn
        if self.unavailable:
            raise RuntimeError("模型授权不可用")
        start = time.perf_counter()
        model = options.pop("model", None) or os.getenv("HARNESS_MODEL", "deepseek-flash")
        reserved = model_budget(messages, options, remaining=t.remaining() if t is not None else None)
        event = {"stage": stage, "request": True, "model": model, "charged_tokens": reserved}
        try:
            response = self.client.chat.completions.create(
                model=model, temperature=0,
                extra_body={"thinking": {"type": "disabled"}},
                messages=messages, **options)
            usage = getattr(response, "usage", None)
            if usage is not None:
                event.update(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens,
                             charged_tokens=usage.prompt_tokens + usage.completion_tokens)
            if getattr(response.choices[0], "finish_reason", None) == "length":
                raise ValueError("模型输出不完整")
            return response.choices[0].message
        except Exception as error:
            event["error"] = type(error).__name__
            if isinstance(getattr(error, "status_code", None), int):
                event["http_status"] = error.status_code
                if error.status_code in (401, 402, 403):
                    self.unavailable = True
            raise
        finally:
            event["ms"] = round((time.perf_counter()-start)*1000, 2)
            if t is not None:
                t.charge(event["charged_tokens"], event.get("input_tokens", 0) + event.get("output_tokens", 0))
                t.record(event)
