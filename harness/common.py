import json
import uuid


def dump(value):
    return json.dumps(value, ensure_ascii=False)


def uid():
    return uuid.uuid4().hex


class Blocked(Exception):
    """仅返回预定义的业务错误。"""
