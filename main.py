"""
如尼符文 AI 解读后端
FastAPI + DeepSeek
"""
import os
from datetime import date
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import httpx

from fastapi.staticfiles import StaticFiles

load_dotenv()

app = FastAPI(title="Rune AI Backend", version="0.1.0")

# 静态壁纸文件
app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


# ─── 数据模型 ────────────────────────────────────────

class InterpretRequest(BaseModel):
    rune_id: int
    rune_name: str          # 中文名
    symbol: str             # 符文符号 Unicode
    name_en: str            # 英文名
    is_reversed: bool = False
    date_str: str = ""      # "2026-05-13"
    context: str = "daily"  # daily | divination_* | personal_rune
    keywords: list[str] = []
    element: str = ""
    deity: str = ""
    extra: str = ""         # method name for personal_rune, etc.


class InterpretResponse(BaseModel):
    interpretation: str
    rune_name: str
    symbol: str
    is_reversed: bool
    date_str: str
    model: str

class ComprehensiveRequest(BaseModel):
    question: str = ""
    spread: list[dict] = []  # [{"position":"自身天赋","rune_name":"菲胡","symbol":"ᚠ","is_reversed":false,"interpretation":"..."}]

class ComprehensiveResponse(BaseModel):
    comprehensive: str
    model: str


# ─── Prompt 模板 ─────────────────────────────────────

DAILY_PROMPT = """你是北欧如尼符文的文化研究者，精通 Elder Futhark 24 符文的解读。请以温和平实的口吻，为今日的符文撰写一段生活启发。

今日日期：{date_str}
符文：{rune_name} ({name_en}) {symbol}
正逆位：{orientation}
关键词：{keywords}
元素：{element}  守护神：{deity}

要求：
1. 200字左右，语言优美、神秘但不浮夸
2. 结合今日日期和季节氛围
3. 给出具体的行动建议或提醒
4. 如果逆位，语气是温和的警示而非恐吓
5. 纯文本，不用 markdown

请直接输出解读内容：
6. 避免使用"命运""注定""预言""能量场""宇宙能量""魔法""神力"等词汇

请直接输出内容：

"""

DIVINATION_PROMPT = """你是北欧如尼符文的文化研究者。请为一次符文探索中的单枚符文撰写针对性解读。

探索位置：{position}
符文：{rune_name} ({name_en}) {symbol}
正逆位：{orientation}
关键词：{keywords}
元素：{element}  守护神：{deity}

要求：
1. 120字左右，语言温暖有深度
2. 紧扣「{position}」这个具体含义进行解读，而非泛泛而谈符文本身
3. 正位时给出积极方向，逆位时温和提示需注意之处
4. 纯文本，不用 markdown
5. 避免使用"命运""注定""预言""能量""魔法""神力""占卜"等词汇

请直接输出解读内容：

"""
PERSONAL_RUNE_PROMPT = """你是北欧如尼符文的文化研究者。用户通过{method}找到了自己的代表符文——一枚与ta灵魂纹路天然呼应的符文。请为ta撰写一段深度的个人符文解读。

符文：{rune_name} ({name_en}) {symbol}
关键词：{keywords}
元素：{element}  守护神：{deity}

要求：
1. 220字左右，语言温暖深邃，有洞察力
2. 说明这枚符文与用户性格/人生轨迹的深层关联——它为什么是"ta的符文"
3. 给出2-3条具体的人生建议，把这枚符文的力量融入日常生活
4. 语调如同一位睿智的长者在对你说关于你自己的真相
5. 纯文本，不用 markdown
6. 避免使用"命运""注定""预言""能量""魔法""神力""占卜"等词汇

请直接输出解读内容：

"""

COMPREHENSIVE_PROMPT = """你是北欧如尼符文的文化研究者。以下是用户一次完整的符文探索结果，请给出综合分析与建议。

用户问题：{question}

各位置符文解读：
{spread_text}

要求：
1. 200字左右
2. 先简要总结各符文之间的关联与呼应
3. 再针对用户的问题给出具体可行的建议，用"1. ""2. ""3. "编号排列
4. 语言温暖平实，有洞察力但不故弄玄虚
5. 纯文本，不用 markdown
6. 避免使用"命运""注定""预言""能量""魔法""神力""占卜"等词汇

请直接输出综合解读：

"""


# ─── API ─────────────────────────────────────────────

@app.get("/")
def root():
    return {"service": "Rune AI Backend", "status": "ok"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": DEEPSEEK_MODEL,
        "key_configured": bool(DEEPSEEK_API_KEY and DEEPSEEK_API_KEY != "sk-your-key-here"),
    }


@app.post("/api/interpret", response_model=InterpretResponse)
async def interpret(req: InterpretRequest):
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "sk-your-key-here":
        raise HTTPException(status_code=503, detail="DeepSeek API Key 未配置")

    orientation = "逆位（能量向内/受阻）" if req.is_reversed else "正位（能量向外/通畅）"
    date_str = req.date_str or date.today().isoformat()
    keywords_str = "、".join(req.keywords) if req.keywords else "无特定"

    if req.context == "personal_rune":
        method_map = {
            "birthday": "生日推算",
            "name": "姓名推算",
            "intuition": "直觉选择",
            "zodiac": "星象对应",
        }
        method_name = method_map.get(req.extra, "神秘感应")
        prompt = PERSONAL_RUNE_PROMPT.format(
            method=method_name,
            rune_name=req.rune_name,
            name_en=req.name_en,
            symbol=req.symbol,
            keywords=keywords_str,
            element=req.element,
            deity=req.deity,
        )
    elif req.context.startswith("divination"):
        positions = {
            # 三符文阵
            "divination_past": "过去（根源与影响）",
            "divination_present": "现在（当前状态）",
            "divination_future": "未来（趋势与可能）",
            # 五符文阵
            "divination_event": "当前事件",
            "divination_influence": "事件带来的影响",
            "divination_factor": "事件的关键因素",
            "divination_outcome": "事件的最终结果",
            "divination_guidance": "符文给予的指引",
            # 二选一陣
            "divination_situation": "当前的两难局面",
            "divination_choice_a": "选择方案A",
            "divination_result_a": "选择A的可能结果",
            "divination_choice_b": "选择方案B",
            "divination_result_b": "选择B的可能结果",
            # 奥丁九符文阵
            "divination_hidden_past": "隐藏的过去影响",
            "divination_attitude_past": "你对过去的态度",
            "divination_hidden_present": "隐藏的现在影响",
            "divination_attitude_present": "你对现在的态度",
            "divination_obstacle": "隐藏的障碍与延迟",
            "divination_response": "你对结果的回应",
            "divination_power_past": "克服过去所需力量",
            "divination_power_present": "克服现在所需力量",
            "divination_power_outcome": "面对结果所需力量",
            # 九宫抉择阵（盖娅Uni课程）
            "divination_self_state": "自身目前状态",
            "divination_environment": "所处环境",
            "divination_challenge": "面临挑战",
            "divination_talent": "自身天赋",
            "divination_howto": "如何发挥与应对",
            "divination_crossover": "跨越现状",
            "divination_maintain": "维持现状",
            "divination_after_cross": "跨越后的状况",
            "divination_after_maintain": "维持后的状况",
            # 九宫关系阵（盖娅Uni课程）
            "divination_self_mind": "当事人的心态",
            "divination_impact_self": "对当事人的影响",
            "divination_other_mind": "对方的心态",
            "divination_impact_other": "对对方的影响",
            "divination_barrier": "面对的障碍与挑战",
            "divination_self_view": "当事人对障碍的观点",
            "divination_other_view": "对方对障碍的观点",
            "divination_final_outcome": "最终结果",
            "divination_divine_view": "深层启示（底牌）",
        }
        position = positions.get(req.context, "未知位置")
        prompt = DIVINATION_PROMPT.format(
            position=position,
            rune_name=req.rune_name,
            name_en=req.name_en,
            symbol=req.symbol,
            orientation=orientation,
            keywords=keywords_str,
            element=req.element,
            deity=req.deity,
        )
    else:
        prompt = DAILY_PROMPT.format(
            date_str=date_str,
            rune_name=req.rune_name,
            name_en=req.name_en,
            symbol=req.symbol,
            orientation=orientation,
            keywords=keywords_str,
            element=req.element,
            deity=req.deity,
        )

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{DEEPSEEK_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": DEEPSEEK_MODEL,
                    "messages": [
                        {"role": "system", "content": "你是北欧符文文化研究者，解读风格温暖、平实、有思考深度。避免使用命运、预言、魔法等词汇。"},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.85,
                    "max_tokens": 500,
                },
            )

        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"DeepSeek API 错误: {resp.text[:200]}")

        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()

        return InterpretResponse(
            interpretation=content,
            rune_name=req.rune_name,
            symbol=req.symbol,
            is_reversed=req.is_reversed,
            date_str=date_str,
            model=DEEPSEEK_MODEL,
        )

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="DeepSeek API 超时")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/comprehensive", response_model=ComprehensiveResponse)
async def comprehensive(req: ComprehensiveRequest):
    if not DEEPSEEK_API_KEY or DEEPSEEK_API_KEY == "***":
        raise HTTPException(status_code=503, detail="DeepSeek API Key 未配置")

    # Build spread text
    spread_lines = []
    for item in req.spread:
        pos = item.get("position", "")
        name = item.get("rune_name", "")
        symbol = item.get("symbol", "")
        rev = "逆位" if item.get("is_reversed") else "正位"
        interp = item.get("interpretation", "")
        spread_lines.append(f"【{pos}】{symbol} {name} ({rev})：{interp}")

    spread_text = "\n".join(spread_lines)
    prompt = COMPREHENSIVE_PROMPT.format(
        question=req.question or "（用户未写具体问题）",
        spread_text=spread_text,
    )

    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{DEEPSEEK_BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": DEEPSEEK_MODEL,
                    "messages": [
                        {"role": "system", "content": "你是北欧符文文化研究者，擅长综合分析与生活建议。避免使用命运、预言、魔法等词汇。"},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.85,
                    "max_tokens": 600,
                },
            )

        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"DeepSeek API 错误: {resp.text[:200]}")

        data = resp.json()
        content = data["choices"][0]["message"]["content"].strip()

        return ComprehensiveResponse(
            comprehensive=content,
            model=DEEPSEEK_MODEL,
        )

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="DeepSeek API 超时")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─── 启动 ────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
