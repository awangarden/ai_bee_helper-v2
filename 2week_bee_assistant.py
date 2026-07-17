import asyncio
import json
import os

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncOpenAI,
    RateLimitError,
)
from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient
from sentence_transformers import SentenceTransformer

# openrouter https://openrouter.ai/api/v1 api_key=os.getenv("OPENROUTER_API_KEY")
embedder = SentenceTransformer("intfloat/multilingual-e5-large")
async_qdrant = AsyncQdrantClient(url="http://localhost:6333")
COLLECTION = "bee_knowledge"


class BeeAnswer(BaseModel):
    answer: str
    confidence: float
    sources: list[str]
    vet_needed: bool


async def search(query: str, top_k: int = 5) -> list[dict]:
    query_vector = await asyncio.to_thread(embedder.encode, f"query: {query}")
    query_vector = query_vector.tolist()
    response = await async_qdrant.query_points(
        collection_name=COLLECTION, query=query_vector, limit=top_k
    )
    results = []
    for p in response.points:
        if p.payload is None:
            continue
        results.append(
            {"text": p.payload["text"], "source": p.payload["source"], "score": p.score}
        )
    return results


async def _safe_chat_complition_attempt(messages: list, **kwargs):
    try:
        resp = await async_client.chat.completions.create(messages=messages, **kwargs)

        if resp is None or resp.choices is None or len(resp.choices) == 0:
            print("Модель вернула пустой ответ (choices=None)")
            print(f"Полное тело ответа: {resp}")
            return None

        content = resp.choices[0].message.content
        if content is None or content.strip() == "":
            print("Модель вернула пустой message.content")
            return None

        return resp
    except RateLimitError as e:
        print(f"Rate limit {e}. Ждём 5 секунд...")
        await asyncio.sleep(5)
        return None
    except (APIConnectionError, APIError, APIStatusError) as e:
        print(f"Ошибка API: {type(e).__name__}: {e}\n")
        return None
    except Exception as e:
        print(f"Неожиданная ошибка {type(e).__name__}: {e}\n")
        return None


async def safe_chat_completion(messages: list, max_retries: int = 3, **kwargs):
    for attempt in range(max_retries + 1):
        resp = await _safe_chat_complition_attempt(messages, **kwargs)
        if resp is not None:
            return resp
        print(f"Повтор {attempt + 1}/{max_retries}...")
        await asyncio.sleep((attempt + 1) * 1.5)
    return None


async def ask(question: str) -> str | None:
    system_promt = (
        "Ты помощник пчеловода. Стиль ответов формальный."
        "Ты не должен упустить ни одной детали, если она является ответом на вопрос."
        'Например, ты используешь какое-то перечисление: тебе запрещено писать первые несколько пунктов + "и др.".'
        "Ты должен написать все пункты. Ответ предоставляй в виде статьи, отвечающей на вопрос пользователя."
    )

    messages = [
        {"role": "system", "content": system_promt},
        {"role": "user", "content": question},
    ]
    resp = await safe_chat_completion(model=model, messages=messages)
    if resp is None:
        return None
    return resp.choices[0].message.content


async def bee_assistant_n_rag(question: str) -> BeeAnswer | None:
    rag_sources = await search(question)
    print("Найденные подходящие фрагменты:\n")
    for i in range(len(rag_sources)):
        print(
            f"{i + 1}. {rag_sources[i]['text'][:150]}...  {rag_sources[i]['source']}\n"
        )
    system_prompt = (
        "Ты помощник пчеловода. Стиль ответов формальный. Ты отвечаешь только по данному тебе в сообщении контексту."
        "Тебе строго запрещено генерировать/синтезировать ответ на основе своих знаний. "
        "Ты не должен упустить ни одной детали данной в контексте если она является ответом на вопрос."
        'Например, тебе в контексте даётся какое-то перечисление: тебе запрещено писать первые несколько пунктов + "и др.".'
        "Ты должен написать все пункты. Ответ предоставляй в виде статьи, отвечающей на вопрос пользователя."
        'Если в контексте нет информации для ответа ты должен ответить:"В моём контексте нет информации для ответа на этот вопрос"'
        "Отвечай СТРОГО в формате JSON с полями: answer (str), confidence (0-1) (float),"
        " sources (list[str]), vet_needed (bool) (Нужен ли специалист для более "
        "качественного ответа на вопрос). "
        "Никакого текста вне JSON."
    )

    user_promt = f"Контекст:\n{rag_sources}\n\nВопрос пользователя:\n{question}"
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_promt},
    ]
    resp = await safe_chat_completion(
        model=model, messages=messages, response_format={"type": "json_object"}
    )
    if resp is None:
        return None
    raw = resp.choices[0].message.content
    try:
        data = json.loads(raw)
        return BeeAnswer(**data)
    except json.JSONDecodeError as e:
        print(f"Модель вернула невалидный ответ: {e}\nСырой ответ: {raw}")
        return None


async def proccess_question(question: str):
    task_regular = asyncio.create_task(ask(question))
    task_with_rag = asyncio.create_task(bee_assistant_n_rag(question))

    regular_answer, with_rag_answer = await asyncio.gather(task_regular, task_with_rag)
    if regular_answer is None:
        print("Ответ модели без RAG не пришёл... :(")
    else:
        print("=== Без RAG ===\n")
        print(regular_answer, "\n\n")
    if with_rag_answer is None:
        print("Ответ модели с RAG не пришёл... :(")
    else:
        print("=== С RAG ===")
        print(with_rag_answer.answer)
        print("\nИсточники:")
        if len(with_rag_answer.sources) != 0:
            for source in with_rag_answer.sources:
                print(f"\n- {source.strip()}")
        print(f"\n\nУверенность в ответе: {with_rag_answer.confidence}")
        if with_rag_answer.vet_needed:
            print(
                "\nВам стоит дополнительно обратиться с этим вопросом к специалисту по мнению нейросети\n"
            )
        else:
            print(
                "\nНейросеть считает что дала вам достаточно ёмкий ответ чтобы вы могли не обращаться к спецалисту\n"
            )


async def main():
    global model
    global async_client
    if (
        input(
            "Вы хотите использовать локально запущенную модель (1) или OpenRouterAPI (2): "
        )
        == "1"
    ):
        model = "qwen3-1.7b-q6k"
        async_client = AsyncOpenAI(
            base_url="http://localhost:11434/v1", api_key="ollama"
        )
    else:
        model = "nvidia/nemotron-3-ultra-550b-a55b:free"
        load_dotenv()

        async_client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
        )

    while True:
        user_question = input(
            'Введите свой вопрос на тему пчеловодства.\nВ базу данных загружены источники по пчеловодству.\nЧтобы закончить введите "0":\n'
        )
        if user_question == "0":
            break
        await proccess_question(user_question)


if __name__ == "__main__":
    asyncio.run(main())
