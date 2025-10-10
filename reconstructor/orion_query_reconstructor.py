# filename: query_reconstructor.py
from __future__ import annotations
import re
import json
from typing import List, Dict, Tuple, Optional, Callable
from collections import Counter
from dataclasses import dataclass, field

# --------------------------
# 数据类与类型定义
# --------------------------
@dataclass
class IntentPrediction:
    intent: str
    score: float
    slots: Dict[str, str] = field(default_factory=dict)

@dataclass
class ReconstructResult:
    original: str
    normalized: str
    predicted_intents: List[IntentPrediction]
    reconstructed_queries: List[str]
    clarifying_question: Optional[str] = None

# --------------------------
# 可插拔意图模型接口
# --------------------------
class IntentModel:
    """
    抽象意图模型接口：实现 predict(text: str, top_k: int) -> List[IntentPrediction]
    用户应把 LlamaFactory 微调后模型做成该接口的实现并注入。
    """
    def predict(self, text: str, top_k: int = 5) -> List[IntentPrediction]:
        raise NotImplementedError


# --------------------------
# 示例占位模型（用于测试和展示）
# --------------------------
class StubIntentModel(IntentModel):
    """
    一个极简的规则/统计占位模型，用于本地测试。
    它使用简单的关键词匹配返回可能意图和score。
    """
    def __init__(self, intent_keywords: Optional[Dict[str, List[str]]] = None):
        # 默认意图-关键字映射（可替换为更丰富的数据）
        self.intent_keywords = intent_keywords or {
            "养老权益": ["养老院", "养老社区", "住养老", "养老"],
            "快返收益": ["快返", "返现", "返还", "返利", "生存金"],
            "投保条件": ["年龄", "70岁", "投保条件", "能买"],
            "保障范围": ["保障", "保不保", "理赔", "癌", "重大疾病"],
        }

    def predict(self, text: str, top_k: int = 5) -> List[IntentPrediction]:
        text_low = text.lower()
        scores = []
        for intent, kws in self.intent_keywords.items():
            cnt = sum(1 for kw in kws if kw in text_low)
            if cnt:
                scores.append((intent, float(cnt)))
        # fallback: if none matched, add generic '未知意图'
        if not scores:
            scores = [("未知意图", 0.5)]
        # normalize scores to probabilities
        total = sum(s for _, s in scores)
        preds = []
        for intent, s in sorted(scores, key=lambda x: -x[1])[:top_k]:
            preds.append(IntentPrediction(intent=intent, score=s / total, slots={}))
        return preds

# --------------------------
# 本体库（示例）
# --------------------------
DEFAULT_ONTOLOGY = {
    # 概念 -> 规范术语列表（优先级从前到后）
    "养老权益": ["CCRC资格权益", "养老社区入住保障"],
    "快返收益": ["生存金5年内返还的寿险条款", "生存金返还周期短(≤5年)"],
    "投保条件": ["投保年龄限制", "健康告知与职业限制"],
    "保障范围": ["重大疾病保障责任", "癌症保障责任"],
    # 若需要更多细粒度映射可以扩展
}

# 映射规则示例（可基于属性/槽位进行更复杂的决策）
MAPPING_RULES = [
    # (intent_predicate, mapping_fn)
    # 简单示例：匹配意图名称直接映射到本体
    (lambda intent, slots: intent in DEFAULT_ONTOLOGY, lambda intent, slots: DEFAULT_ONTOLOGY.get(intent, []))
]

# --------------------------
# 查询重构核心类
# --------------------------
class QueryReconstructor:
    def __init__(self, model: IntentModel, ontology: Optional[Dict[str, List[str]]] = None):
        self.model = model
        self.ontology = ontology or DEFAULT_ONTOLOGY

    # 预处理：清洗、归一化、小写、繁简转换（此处未包含繁简库）、去除停用符号
    def preprocess(self, text: str) -> str:
        if not text:
            return ""
        s = text.strip()
        # 去除多余空白
        s = re.sub(r"\s+", " ", s)
        # 全角->半角（简单实现）
        s = ''.join(chr(ord(c) - 0xFEE0) if 0xFF01 <= ord(c) <= 0xFF5E else c for c in s)
        # 移除特殊符号，但保留中文、英文字母、数字和常见标点
        s = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9\s\-\_]", "", s)
        s = s.lower()
        return s

    # 意图预测（返回top_k个意图）
    def predict_intents(self, text: str, top_k: int = 5) -> List[IntentPrediction]:
        return self.model.predict(text, top_k=top_k)

    # 基于本体和规则将意图映射到规范术语列表
    def map_to_terminology(self, preds: List[IntentPrediction]) -> Dict[str, List[str]]:
        mapped = {}
        for p in preds:
            mapped_terms = self.ontology.get(p.intent, [])
            # 规则引擎扩展点（可加入更复杂映射）
            for cond, fn in MAPPING_RULES:
                try:
                    if cond(p.intent, p.slots):
                        mapped_terms = fn(p.intent, p.slots) or mapped_terms
                except Exception:
                    pass
            mapped[p.intent] = mapped_terms
        return mapped

    # 生成重构的规范查询（可返回多条候选）
    def reconstruct_query(self, text: str, top_k_intent: int = 5, top_k_terms: int = 3) -> ReconstructResult:
        normalized = self.preprocess(text)
        preds = self.predict_intents(normalized, top_k=top_k_intent)
        mapped = self.map_to_terminology(preds)

        reconstructed = []
        for p in preds:
            terms = mapped.get(p.intent, [])
            # 若没有直接术语映射，用意图名作为兜底
            if not terms:
                terms = [p.intent]
            # 生成组合查询：意图 + 术语 + 常见修饰
            for term in terms[:top_k_terms]:
                q = f"{term}"
                # 根据需要可以拼接槽位/属性，这里简化
                reconstructed.append(q)

        # 去重，保持顺序
        seen = set()
        reconstructed = [x for x in reconstructed if not (x in seen or seen.add(x))]

        # 若系统不够确定或候选较少，生成追问（简单策略）
        clarifying = None
        top_score = preds[0].score if preds else 0.0
        if top_score < 0.5 or len(reconstructed) == 0 or preds[0].intent == "未知意图":
            clarifying = self.generate_clarifying_question(normalized, preds)

        return ReconstructResult(
            original=text,
            normalized=normalized,
            predicted_intents=preds,
            reconstructed_queries=reconstructed,
            clarifying_question=clarifying
        )

    # 简单追问生成：基于最有可能的几类意图生成候选追问
    def generate_clarifying_question(self, normalized_text: str, preds: List[IntentPrediction]) -> Optional[str]:
        if not preds:
            return "请问您是想了解产品的哪些方面？（例如：养老权益/返还周期/投保条件/保障范围）"
        top_intents = [p.intent for p in preds[:2]]
        # 如果是未知，给一个开放式引导
        if preds[0].intent == "未知意图":
            return "您的问题有点模糊，您是想了解“产品功能、投保条件”还是“收益/返还”呢？"
        # 否则生成针对性追问
        if "养老" in normalized_text or "养老院" in normalized_text or "养老社区" in normalized_text:
            return "请问您指的是“入住养老社区/养老院的资格权益”还是“养老相关保障责任”？"
        if "返" in normalized_text or "返现" in normalized_text:
            return "请问您关注的是返还周期（例如5年内返还）还是返还金额/比例？"
        # 兜底
        return f"您是想了解关于“{top_intents[0]}”的具体哪一项？（例如：条款定义/资格/限制）"

# --------------------------
# 简单示例（可直接运行）
# --------------------------
def _example_run():
    model = StubIntentModel()
    recon = QueryReconstructor(model=model)

    cases = [
        "能住养老院的保险",
        "这款产品多久返现",
        "70岁可以买保险吗",
        "保不保癌症啊",
        "我想要收益快一点的产品"
    ]
    for c in cases:
        res = recon.reconstruct_query(c, top_k_intent=3, top_k_terms=2)
        print("原始:", res.original)
        print("规范候选:", res.reconstructed_queries)
        if res.clarifying_question:
            print("追问:", res.clarifying_question)
        print("-" * 40)

# --------------------------
# 简单单元断言（若直接运行文件则执行）
# --------------------------
if __name__ == "__main__":
    _example_run()

    # 单元级别的简单断言
    model = StubIntentModel()
    recon = QueryReconstructor(model=model)

    r = recon.reconstruct_query("能住养老院的保险")
    assert "CCRC资格权益" in r.reconstructed_queries or any("养老" in q for q in r.reconstructed_queries), "养老映射失败"

    r2 = recon.reconstruct_query("返现多快")
    assert any("返" in q or "生存" in q for q in r2.reconstructed_queries), "返现映射失败"

    print("Basic assertions passed.")


class LlamaFactoryIntentModel(IntentModel):
    def __init__(self, llm_client):
        self.client = llm_client

    def predict(self, text: str, top_k: int = 5) -> List[IntentPrediction]:
        # 使用你训练好的 Llama 模型做推理（指令微调使其返回结构化JSON）
        # prompt 模板示例：
        prompt = f"将查询映射到意图，返回 JSON: {{'intent':'...', 'score':0.0, 'slots':{{}}}}。\nQuery: {text}"
        resp = self.client.generate(prompt)  # 伪API
        # 解析 resp -> intents
        # 返回 IntentPrediction 列表
