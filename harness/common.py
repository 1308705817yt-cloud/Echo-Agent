from enum import Enum
import json
import uuid


def dump(value):
    return json.dumps(value, ensure_ascii=False)


def uid():
    return uuid.uuid4().hex


class ToolStatus(str, Enum):
    SUCCESS = "SUCCESS"
    ACCESS_DENIED = "ACCESS_DENIED"
    FIELD_MISSING = "FIELD_MISSING"
    TOOL_ERROR = "TOOL_ERROR"
    BLOCKED = "BLOCKED"


class Blocked(Exception):
    """业务拒绝仅针对本次操作。公开描述不能暴露数据源的内部异常。"""
    status = ToolStatus.BLOCKED
    public = "查询不可用"


class AccessDenied(Blocked):
    """当前客户无权读取该订单或订单不存在，两者对外不可区分。"""
    status = ToolStatus.ACCESS_DENIED
    public = "记录不可访问"


class FieldMissing(Blocked):
    status = ToolStatus.FIELD_MISSING
    public = "字段缺失"


class ToolError(Blocked):
    status = ToolStatus.TOOL_ERROR
    public = "工具异常"
