import json
import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

app = FastAPI(title="EnStudy API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
)


def chat(system_prompt: str, user_prompt: str) -> str:
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,
    )
    return response.choices[0].message.content.strip()


# ---- Models ----

class TranslateRequest(BaseModel):
    text: str


class TranslateResponse(BaseModel):
    chinese: str
    english: str


class ScenarioResponse(BaseModel):
    scenarios: list[str]


class SentenceRequest(BaseModel):
    scenario: str


class SentencePair(BaseModel):
    chinese: str
    english: str


class SentenceResponse(BaseModel):
    sentences: list[SentencePair]


# ---- Endpoints ----

@app.post("/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text cannot be empty")

    system_prompt = (
        "你是一个专业的中英翻译助手。用户会输入中文，你只需要返回对应的英文翻译，"
        "不要添加任何解释或额外内容。只返回英文翻译结果。"
    )
    english = chat(system_prompt, req.text.strip())
    return TranslateResponse(chinese=req.text.strip(), english=english)


@app.post("/scenarios", response_model=ScenarioResponse)
async def scenarios():
    system_prompt = (
        "你是一个英语学习助手。请生成8-10个日常生活中常见的场景名称（中文），"
        "这些场景适合英语初学者练习口语。"
        "只返回一个JSON数组，格式如：[\"餐厅点餐\", \"机场出行\", ...]"
        "不要返回任何其他内容，只返回JSON数组。"
    )
    raw = chat(system_prompt, "请生成常见生活场景列表")

    try:
        # Remove possible markdown code block wrapper
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]
        scenario_list = json.loads(cleaned.strip())
    except (json.JSONDecodeError, IndexError):
        raise HTTPException(status_code=500, detail=f"Failed to parse scenarios: {raw}")

    return ScenarioResponse(scenarios=scenario_list)


@app.post("/sentences", response_model=SentenceResponse)
async def sentences(req: SentenceRequest):
    if not req.scenario.strip():
        raise HTTPException(status_code=400, detail="scenario cannot be empty")

    system_prompt = (
        "你是一个英语学习助手。用户会告诉你一个生活场景，"
        "请生成5-8句该场景下最常用的句子，同时提供中文和英文。"
        "只返回一个JSON数组，格式如：\n"
        '[{"chinese": "你好", "english": "Hello"}, ...]\n'
        "不要返回任何其他内容，只返回JSON数组。"
    )
    raw = chat(system_prompt, f"场景：{req.scenario.strip()}")

    try:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]
        sentence_list = json.loads(cleaned.strip())
    except (json.JSONDecodeError, IndexError):
        raise HTTPException(status_code=500, detail=f"Failed to parse sentences: {raw}")

    return SentenceResponse(
        sentences=[SentencePair(**s) for s in sentence_list]
    )


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
