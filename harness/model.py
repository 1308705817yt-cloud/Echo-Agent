"""DeepSeek 适配器。自主模式共享同一套模型计量与请求边界。"""
import os
import time
from .state import ClassificationInput, Understanding
from .planning import segments_for
from .runtime import model_budget
from .common import dump

DEFAULT_VERSION = "v4"
PROMPT = """调用一次 understand，只做售后语义理解，不能授权、操作订单或输出答案。
以最新一句为准，历史只用于指代。分清当前请求、否定、纠正、过去的经历和仍适用的条件。
intent 为主要诉求。order 查单或金额，logistics 查物流，faq 咨询政策/商品，
exchange 换货，refund_status 查询已经发生的申请，ticket_status 查工单，options 比较方案。
refund 仅用于现在要求发起退款。通用退货条件和材料属于咨询，选退款条件。
退款去向、原路、时效属于退款到账；待确认报价并不表示已提交。
human、complaint 必须是现在要求人工或投诉；profile 查偏好；chat 问候；不明确选 unknown。
topics 是所有当前需要的只读事实，不限于主诉求。按语义选择，不抄写原句，不含任何被否定的任务。
实付与物流分开，退换货邮费和普通配送运费分开。换色、换尺码、换货材料选换货。
订单只表示查商品和状态，实付表示查金额。缺少适合的知识主题选其他，超过六项选 too_many。
excluded 仅列明确拒绝的操作或查询。没收到货是事实，不等于拒绝物流查询。
对输入中编号的 parts 逐项给出 segments，part 从 0 开始。判断请求、背景、否定或补充条件。
只读请求均须对应 topics，申请退款本身不产生只读主题，无法支持的请求标为其他，不能因已有可回答的主题而略去。人工与投诉也要提取业务主题。
用户问具体订单能否退款时选择退款资格。仅询问退款要多久选退款到账，不能选 refund。
比较退货重买与保留订单时 intent 为 options，主题为方案比较。询问签收天数选订单，剩余可退天数选退款资格。
若用户反悔或拒绝退款，将退款加入 excluded。物流细节 fields 可多选单号、承运商和预计送达。
新商品的独立提问不要沿用历史订单，reference 选不涉及。reference 仅指用户要查的订单。前一笔指最近一笔之前的订单，无法确定选不明，不得猜编号。"""


def use_project_key(*, required=True):
    """仅仅读取本项目的 DeepSeek 密钥，不把其他 .env 变量导入进程。"""
    from dotenv import dotenv_values
    key = dotenv_values(".env", encoding="utf-8-sig", interpolate=False).get("DEEPSEEK_API_KEY")
    if not key and not required:
        return
    if not key:
        raise SystemExit("当前项目 .env 未配置 DEEPSEEK_API_KEY")
    os.environ["DEEPSEEK_API_KEY"] = key


class DeepSeek:
    dialogue = True

    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                            base_url="https://api.deepseek.com", timeout=10, max_retries=1)
        self.client = client
        self.unavailable = False

    def complete(self, messages, t, stage, **options):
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

    def ask(self, prompt, data, *, turn, stage, **options):
        return self.complete([{"role": "system", "content": prompt},
                             {"role": "user", "content": dump(data)}],
                             turn, stage, **options)

    def classify(self, t: ClassificationInput) -> Understanding:
        primary = os.getenv("HARNESS_MODEL", "deepseek-flash")
        backup = os.getenv("HARNESS_BACKUP_MODEL", "").strip()
        try:
            return self._classify(t, primary)
        except Exception as exc:
            # 同一服务商和密钥。鉴权、余额错误不用重复请求。
            if self.unavailable or not backup or backup == primary:
                raise
            t.context.record(dict(stage="backup", error=type(exc).__name__, model=backup))
            return self._classify(t, backup)

    def _classify(self, t, model):
        tool = {"type":"function", "function":{"name":"understand",
                "description":"识别当前请求及全部只读主题", "parameters":Understanding.model_json_schema()}}
        parts = segments_for(t.question)
        data = dict(parts=parts[:12], history=t.history, pending_quote=t.pending_quote, question=t.question)
        msg = self.ask(PROMPT, data, turn=t.context, stage="routing", model=model, tools=[tool],
                       tool_choice={"type":"function","function":{"name":"understand"}})
        call, = msg.tool_calls
        if call.function.name != "understand":
            raise ValueError("无效的语义工具")
        choice = Understanding.model_validate_json(call.function.arguments)
        if (choice.intent in {"order", "logistics", "faq", "refund_status", "exchange"}
                and choice.confidence >= .6 and not choice.topics and not choice.excluded
                and not any(s.topics for s in choice.segments if s.role == "请求")
                and choice.reference != "不明"):
            raise ValueError("只读计划没有主题")
        return choice
