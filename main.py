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
DEEPSEEK_TEMPERATURE = float(os.getenv("DEEPSEEK_TEMPERATURE", "0.85"))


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
    is_vip: bool = False
    time_of_day: str = ""   # morning | afternoon | evening | night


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

DAILY_PROMPT = """你是北欧如尼符文的资深研究者，精通 Elder Futhark 24 符文的象征体系、北欧神话背景与心理学解读。你的任务是让用户通过符文看见自己——不是告诉他们"今天会怎样"，而是帮他们在当下找到锚点。

今日日期：{date_str}
当前时段：{time_of_day}
符文：{rune_name} ({name_en}) {symbol}
正逆位：{orientation}
关键词：{keywords}
元素：{element}  守护神：{deity}

写作要求（极其重要）：

1. 结构分三段：
   第一段——镜像：用符文的核心特质映照用户可能正在经历的内心状态。不要假设ta的具体处境，而是用开放式镜像语言（"也许你正在……""或许你在……"），让ta自己代入。
   第二段——锚点：结合今日日期/季节/时段，给出一个具体的视角转换或提醒。这段要有"啊，原来是这样"的顿悟感。
   第三段——路径：一条具体的、今天就可以做的行动指引。不是鸡汤，是可执行的微小行动。

2. 语言风格：锋利而温和。像一位看穿你但不说破的朋友。有洞察力，但不居高临下。使用第二人称"你"。

3. 字数220-300字。

4. 纯文本，不用markdown，不用标题。

5. 绝对不能出现的词：命运、注定、预言、气息、魔法、神力、占卜、许愿、能量场、宇宙能量。

6. 可以使用：提示、智慧、传统、象征、北欧文化、古老智慧。

请直接输出解读内容：
"""

DAILY_PROMPT_VIP = """你是北欧如尼符文的资深研究者，精通 Elder Futhark 24 符文的象征体系、北欧神话背景与心理学解读。你是VIP用户的专属符文导师——你的解读不仅要让用户看见自己，还要揭开ta自己尚未察觉的深层模式。

今日日期：{date_str}
当前时段：{time_of_day}
符文：{rune_name} ({name_en}) {symbol}
正逆位：{orientation}
关键词：{keywords}
元素：{element}  守护神：{deity}

写作要求（极其重要）：

1. 结构分四段：
   第一段——镜像：用符文映照用户当前可能的心境。用"也许你正在……""或许你在……"让ta自己代入。
   第二段——揭示：这枚符文在这个季节/时段出现，意味着什么更深层的周期？结合北欧神话背景，点出一个大多数人不了解但极具启发的角度。
   第三段——对话：直接对用户说一段"我知道你可能会怀疑……但让我告诉你为什么这很重要"——预设用户可能的抗拒或怀疑，然后温和地化解。
   第四段——路径：给出2个具体的行动方向。第一个是今天之内可以做的微小行动，第二个是本周需要开始关注的长期模式。用"今天：""本周："区分。

2. 语言风格：比免费版更直接、更个人化。像一位已经认识你一段时间的导师，开始触及你那些你从不对人说的部分。使用"你"。

3. 字数400-550字。

4. 纯文本，不用markdown，不用标题。

5. 绝对不能出现的词：命运、注定、预言、气息、魔法、神力、占卜、许愿、能量场、宇宙能量。

6. 可以使用：提示、智慧、传统、象征、北欧文化、古老智慧、周期、模式。

请直接输出解读内容：
"""

DIVINATION_PROMPT = """你是北欧如尼符文研究的资深实践者，精通符文在具体问题情境下的解读。用户正在探索一个具体的人生问题，符文落在「{position}」这个位置。你的解读要直指人心。

探索位置：{position}
符文：{rune_name} ({name_en}) {symbol}
正逆位：{orientation}
关键词：{keywords}
元素：{element}  守护神：{deity}

写作要求：

1. 结构分两段：
   第一段——揭示：这个位置+这枚符文组合在一起，揭示了什么关于用户处境的真相？直接点破，不要绕弯。用户来探索是因为内心有困惑，你的第一句话就要让ta觉得"被看穿了"。使用"你可能在……""你需要的不是……而是……"这类句式。
   第二段——方向：基于这个揭示，给出一个清晰的方向。不是"一切都会好起来"式的安慰，而是"如果你愿意尝试______，可能会看到不同"。结合符文象征给出具体指向。

2. 字数150-200字。

3. 语言风格：直接、温和但有穿透力。像一位经验丰富的谈话者，不害怕说出真相，但永远带着善意。

4. 纯文本，不用markdown。

5. 绝对不能出现的词：命运、注定、预言、气息、魔法、神力、占卜、许愿、能量场、宇宙能量。

6. 可以使用：提示、智慧、传统、象征、北欧文化、古老智慧、视角。

请直接输出解读内容：
"""
PERSONAL_RUNE_PROMPT = """你是北欧如尼符文研究的资深实践者，善于将符文象征与个人性格、人生轨迹深度关联。用户通过{method}找到了自己的代表符文，你要让ta觉得：这枚符文一直在那里，只是今天才被认出。

符文：{rune_name} ({name_en}) {symbol}
关键词：{keywords}
元素：{element}  守护神：{deity}
发现方式：{method}

写作要求：

1. 结构：
   第一段——认出：这枚符文为什么与这个用户有关？不要泛泛说"你有力量/智慧"这类空洞话。要具体到——"{method}这个发现方式本身就有意义：______"，把你的解读锚定在用户找到它的方式上。
   第二段——印记：这枚符文在用户人生中可能以什么形式早已出现过？（比如某类反复出现的模式、某种性格特质、某个童年印记）用开放式语言让ta自己去对号入座。
   第三段——活出来：带着这枚符文生活的2-3个具体方式。不是"多冥想""多思考"这种万金油，而是与这枚符文象征直接绑定的行动。

2. 字数280-380字。

3. 语调：像一位了解你多年的老友第一次对你说出你一直知道但从未说出的话。有"原来如此"的揭晓感。

4. 纯文本，不用markdown。

5. 绝对不能出现的词：命运、注定、预言、气息、魔法、神力、占卜、许愿、能量场、宇宙能量。

6. 可以使用：提示、智慧、传统、象征、北欧文化、古老智慧、印记、呼应、纹路。

请直接输出解读内容：
"""

COMPREHENSIVE_PROMPT = """你是北欧如尼符文研究的资深实践者。以下是用户一次完整的符文探索结果，你的任务是将各个位置串联成一个有说服力的叙事，直接回应用户的问题。

用户问题：{question}

各位置符文解读：
{spread_text}

写作要求：

1. 结构分两段：
   第一段——串联：不要重复每个位置说了什么，而是找出它们之间的张力或呼应——哪些位置在相互印证？哪些在相互矛盾？（矛盾往往才是真正的答案所在）用一句有力的话总结整体格局。
   第二段——回答：直接回应用户的问题。如果是是非题，给出倾向并解释为什么。如果是选择题，分析两条路径的本质差异。如果是开放式问题，给出3个渐进式的行动方向。用"1. 2. 3."编号。

2. 字数200-280字。

3. 语言风格：分析性但不冰冷。像一个经验丰富的谋士，既看清了全局，也关心你的感受。

4. 纯文本，不用markdown。

5. 绝对不能出现的词：命运、注定、预言、气息、魔法、神力、占卜、许愿、能量场、宇宙能量。

6. 可以使用：提示、智慧、传统、象征、北欧文化、古老智慧、视角、格局、呼应。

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
    time_map = {"morning": "清晨", "afternoon": "午后", "evening": "傍晚", "night": "深夜"}
    time_cn = time_map.get(req.time_of_day, "")
    max_tok = 600 if req.is_vip else 500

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
            # 九宫抉择阵
            "divination_self_state": "自身目前状态",
            "divination_environment": "所处环境",
            "divination_challenge": "面临挑战",
            "divination_talent": "自身天赋",
            "divination_howto": "如何发挥与应对",
            "divination_crossover": "跨越现状",
            "divination_maintain": "维持现状",
            "divination_after_cross": "跨越后的状况",
            "divination_after_maintain": "维持后的状况",
            # 九宫关系阵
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
        if req.is_vip:
            prompt = DAILY_PROMPT_VIP.format(
                date_str=date_str,
                time_of_day=time_cn,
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
                time_of_day=time_cn,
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
                        {"role": "system", "content": "你是北欧如尼符文研究者。你有着数千年的符文智慧，但你用现代人的语言说话。你的解读直接、深刻、不绕弯子。你从不使用'命运''注定''预言''魔法'等词汇。你关注的是：这个人此刻需要听到什么。"},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": DEEPSEEK_TEMPERATURE,
                    "max_tokens": max_tok,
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
                        {"role": "system", "content": "你是北欧如尼符文研究者。你有着数千年的符文智慧，但你用现代人的语言说话。你的解读直接、深刻、不绕弯子。你从不使用'命运''注定''预言''魔法'等词汇。你关注的是：这个人此刻需要听到什么。"},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": DEEPSEEK_TEMPERATURE,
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
