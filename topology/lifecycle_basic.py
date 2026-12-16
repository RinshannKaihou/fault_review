"""Project the two catalog descriptions independently, without asserting edges."""

# Exact normalize/vocab.yaml labels only. An object can span several modules
# (e.g. RL训练回路, 权重/检查点, 训练信号). Leave those objects unassigned.
_CAUSE_MODULES = {
    "硬件": "hardware",
    "算子/内核": "kernel",
    "编译器": "compiler",
    "运行时/执行": "runtime",
    "集合通信": "runtime",
    "KV缓存": "kv",
    "调度/服务": "schedule",
    "输出解析": "output",
    "解码/采样": "decode",
    "量化": "quant",
    "位置编码": "forward",
    "分词/模板": "input",
    "模型定义": "forward",
    "数据管线": "batch",
    "优化器": "optim",
    "损失计算": "loss",
    "MoE路由": "forward",
    "配置/参数": "config",
    "构建/发布": "config",
}
_EFFECT_MODULES = {
    "隐状态": "forward",
    "输出内容": "output",
    "KV状态": "kv",
    "输入编码": "input",
    "梯度": "grad",
    "优化器状态": "optim",
    "训练样本流": "batch",
    "指标/日志": "metric",
    "测试判定": "gate",
}
_PLACEHOLDERS = {"", "待定", "未知", "不适用", "n/a", "源文档未给出该字段"}


def _section(y, name):
    value = y.get(name)
    return value if isinstance(value, dict) else {}


def _side(y, name, primary, fallback, mapping):
    section = _section(y, name)
    for group, key in ((name, primary), ("original", fallback)):
        text = _section(y, group).get(key)
        if isinstance(text, str) and text.strip().rstrip("。.").casefold() not in _PLACEHOLDERS:
            break
    else:
        return {"field": "", "text": "", "objects": [], "modules": []}

    # Keep each catalog object in order, including repeated and unknown labels.
    # Module filters need only the first occurrence of each mapped module.
    objects = []
    raw = section.get("objects")
    if isinstance(raw, list):
        for item in raw:
            if name == "cause":
                item = item.get("subsystem") if isinstance(item, dict) else None
            if isinstance(item, str) and item.strip():
                objects.append(item.strip())
    modules = list(dict.fromkeys(mapping[obj] for obj in objects if obj in mapping))
    return {"field": f"{group}.{key}", "text": text, "objects": objects, "modules": modules}


def project(y):
    """Return verbatim descriptions. Completeness concerns text availability only."""
    cause = _side(y, "cause", "behavior", "mechanism", _CAUSE_MODULES)
    effect = _side(y, "effect", "detail", "behavior", _EFFECT_MODULES)
    return {"cause": cause, "effect": effect, "complete": bool(cause["text"] and effect["text"])}
