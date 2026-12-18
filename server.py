#!/usr/bin/env python3
"""Локальный сервер UK Visa Pack: статика + прокси к z.ai (ключ не светится в браузере)."""

from __future__ import annotations

import json
import os
import ssl
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV_PATH = ROOT / ".env"
RAG_PATH = ROOT / "rag" / "knowledge.json"


def load_env() -> None:
    if not ENV_PATH.exists():
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()

API_KEY = os.getenv("ZHIPUAI_API_KEY", "").strip()
BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://api.z.ai/api/paas/v4").rstrip("/")
TEXT_MODEL = os.getenv("ZHIPU_MODEL", "glm-4.5-air").strip() or "glm-4.5-air"
VISION_MODEL = os.getenv("ZHIPU_VISION_MODEL", "glm-4.5v").strip() or "glm-4.5v"
PORT = int(os.getenv("PORT", "5173"))
HOST = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
CHAT_URL = f"{BASE_URL}/chat/completions"


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        try:
            return ssl.create_default_context()
        except Exception:
            return ssl._create_unverified_context()


def call_zhipu(model: str, messages: list, max_tokens: int = 1200) -> dict:
    if not API_KEY:
        raise RuntimeError("Нет ZHIPUAI_API_KEY в .env")

    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.25,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "Accept-Language": "en-US,en",
    }
    data = json.dumps(body).encode("utf-8")
    ctx = ssl_context()

    def post(payload: bytes) -> dict:
        req = urllib.request.Request(CHAT_URL, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90, context=ctx) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            if err.code == 400 and "thinking" in raw.lower():
                body_no = json.loads(payload.decode("utf-8"))
                body_no.pop("thinking", None)
                req2 = urllib.request.Request(
                    CHAT_URL,
                    data=json.dumps(body_no).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=90, context=ctx) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            raise RuntimeError(f"z.ai HTTP {err.code}: {raw[:400]}") from err
        except ssl.SSLError:
            req = urllib.request.Request(CHAT_URL, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(
                req, timeout=90, context=ssl._create_unverified_context()
            ) as resp:
                return json.loads(resp.read().decode("utf-8"))

    return post(data)


def extract_text(payload: dict) -> str:
    try:
        content = payload["choices"][0]["message"]["content"]
    except Exception as exc:
        raise RuntimeError("Пустой ответ модели") from exc
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text") or "")
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _fix_json_control_chars(blob: str) -> str:
    """Экранирует сырые \\n/\\r/\\t внутри JSON-строк — GLM часто так ломает parse."""
    out: list[str] = []
    in_str = False
    escape = False
    for ch in blob:
        if in_str:
            if escape:
                out.append(ch)
                escape = False
            elif ch == "\\":
                out.append(ch)
                escape = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                out.append("\\r")
            elif ch == "\t":
                out.append("\\t")
            elif ord(ch) < 32:
                out.append(f"\\u{ord(ch):04x}")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    return "".join(out)


def parse_json_block(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("Модель не вернула JSON")
    blob = cleaned[start : end + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        return json.loads(_fix_json_control_chars(blob))


REVIEW_SYSTEM = """Ты — LLM-помощник UK Visa Pack для визы UK Standard Visitor.
Отвечай ТОЛЬКО валидным JSON без markdown и без пояснений вне JSON.
Схема:
{
  "status": "ok" | "warn" | "fail",
  "comments": ["краткий пункт на русском", "..."],
  "packComment": "одна фраза: что уже есть и чего не хватает в пакете",
  "advice": ["практический совет 1", "совет 2"],
  "ocrText": "распознанный текст с сохранением структуры документа или пустая строка",
  "translation": "английский черновик перевода С СОХРАНЕНИЕМ ФОРМАТА документа или пустая строка",
  "assistant": "короткий абзац помощи на русском: что загружено, чего нет, что сделать дальше"
}
Правила:
- Не выдавай юридическую гарантию и не обещай одобрение визы.
- Если видишь документ — оцени, похож ли он на заявленный тип.
- Если нужен перевод (needsTranslation=true) — дай полный черновик EN; иначе translation="".
- ФОРМАТ ПЕРЕВОДА (обязательно, не сплошной абзац):
  * Сохраняй структуру оригинала: шапка, блоки, подписи полей, строки таблицы, итоги, печати/подписи как пометки.
  * ocrText и translation — многострочный текст: переносы строк как в документе.
  * Таблицы передавай построчно, колонки разделяй " | " или выравнивай пробелами (моноширинно).
  * Подписи полей: "Label: value" на отдельных строках; пустые строки между секциями.
  * В начале translation добавь одну строку: "TRANSLATION DRAFT — layout preserved (not certified)".
  * Не схлопывай документ в один абзац и не пересказывай своими словами — переводи содержимое по месту.
- comments: 2–5 пунктов. advice: 1–3 пункта.
- Пиши по-деловому, коротко, без эмодзи.
- JSON должен быть валидным: переносы строк внутри строк только как \\n, без сырых line-break."""


PACK_SYSTEM = """Ты — LLM-помощник UK Visa Pack (Standard Visitor).
Отвечай ТОЛЬКО валидным JSON:
{
  "assistant": "абзац на русском: что загружено, чего нет, советы",
  "uploaded": ["..."],
  "missingRequired": ["..."],
  "missingOptional": ["..."],
  "advice": ["совет 1", "совет 2"]
}
Пиши для человека: простые формулировки, без жаргона разработчика.
Запрещено в текстах для пользователя: RAG, JSON, required, needsTranslation, true/false, id полей, «согласно контексту/базе».
Без эмодзи. Без юридических гарантий."""

ASK_SYSTEM = """Ты — LLM-помощник UK Visa Pack по визе UK Standard Visitor.
Отвечай по-русски, коротко и по делу (до 2–4 абзацев или короткий нумерованный список).
Опирайся на справочные заметки ниже как на факты, но НИКОГДА не упоминай их источник:
запрещены слова и обороты: RAG, «согласно RAG», «согласно контексту», «согласно базе», JSON,
required, needsTranslation, true/false, id документа, «помечен как обязательный».
Говори естественно: «обычно помогают выписки за 3–6 месяцев», «этот пункт в вашем чеклисте обязателен», «нужен перевод на английский».
Учитывай состояние пакета пользователя (что уже загружено / чего нет).
Если в заметках нет ответа — скажи коротко, что точной нормы нет, и дай осторожный общий совет.
Не обещай одобрение визы. Не выдавай юридическую гарантию.
Черновик перевода ИИ не заменяет перевод, который Home Office сможет проверить.
В конце — 1–3 конкретных шага простым языком."""


def load_rag_docs() -> list[dict]:
    if not RAG_PATH.exists():
        return []
    try:
        data = json.loads(RAG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def tokenize(text: str) -> set[str]:
    raw = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in (text or ""))
    return {tok for tok in raw.split() if len(tok) > 2}


def retrieve_rag(question: str, pack: list | None = None, limit: int = 4) -> list[dict]:
    docs = load_rag_docs()
    if not docs:
        return []
    q_tokens = tokenize(question)
    for item in pack or []:
        q_tokens |= tokenize(str(item.get("title") or ""))
        if str(item.get("state") or "") in ("todo", "fail"):
            q_tokens |= tokenize(str(item.get("title") or ""))
    scored: list[tuple[int, dict]] = []
    for doc in docs:
        hay = " ".join(
            [
                str(doc.get("title") or ""),
                str(doc.get("text") or ""),
                " ".join(doc.get("tags") or []),
            ]
        )
        tokens = tokenize(hay)
        score = len(q_tokens & tokens)
        for tag in doc.get("tags") or []:
            if str(tag).lower() in (question or "").lower():
                score += 2
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:limit]]


def format_rag_blocks(chunks: list[dict]) -> str:
    if not chunks:
        return "Справочные заметки: релевантных фрагментов не найдено."
    parts = []
    for i, doc in enumerate(chunks, 1):
        parts.append(f"[{i}] {doc.get('title')}\n{doc.get('text')}")
    return (
        "Справочные заметки (для тебя; пользователю источник не называй):\n"
        + "\n\n".join(parts)
    )


def format_pack_for_llm(pack: list | None) -> str:
    """Человекочитаемое состояние пакета — без JSON-флагов в ответе модели."""
    if not pack:
        return "Пока ничего не загружено."
    lines = []
    for item in pack:
        title = str(item.get("title") or item.get("id") or "документ")
        required = "обязательный" if item.get("required") else "по ситуации"
        needs_tr = "нужен перевод" if item.get("needsTranslation") else "перевод не обязателен"
        state = str(item.get("state") or "todo")
        state_ru = {
            "done": "загружен",
            "warn": "загружен, нужна проверка",
            "fail": "ошибка загрузки",
            "todo": "ещё не загружен",
        }.get(state, state)
        lines.append(f"- {title}: {state_ru}; {required}; {needs_tr}")
    path = None
    for item in pack:
        if item.get("incomePath"):
            path = item.get("incomePath")
            break
    head = ""
    if path == "employed":
        head = "Путь дохода: найм (справка с работы).\n"
    elif path == "ip":
        head = "Путь дохода: ИП.\n"
    return head + "\n".join(lines)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def _json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] == "/api/health":
            self._json(
                200,
                {
                    "ok": True,
                    "hasKey": bool(API_KEY),
                    "textModel": TEXT_MODEL,
                    "visionModel": VISION_MODEL,
                    "ragDocs": len(load_rag_docs()),
                },
            )
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            if path == "/api/review":
                self._json(200, self.handle_review(self._read_json()))
                return
            if path == "/api/pack":
                self._json(200, self.handle_pack(self._read_json()))
                return
            if path == "/api/ask":
                self._json(200, self.handle_ask(self._read_json()))
                return
            self._json(404, {"ok": False, "error": "Unknown endpoint"})
        except Exception as exc:
            self._json(500, {"ok": False, "error": str(exc)})

    def handle_review(self, data: dict) -> dict:
        doc = data.get("doc") or {}
        prepared = data.get("prepared") or {}
        pack = data.get("pack") or []
        image_data_url = (data.get("imageDataUrl") or "").strip()

        needs_tr_flag = bool(doc.get("needsTranslation"))
        user_text = (
            "Проверь документ для UK Standard Visitor.\n"
            f"Пункт чеклиста: {doc.get('title')} (id={doc.get('id')})\n"
            f"Обязательный: {bool(doc.get('required'))}\n"
            f"Нужен перевод: {needs_tr_flag}\n"
            f"Подсказка пункта: {doc.get('hint')}\n"
            f"Имя файла: {prepared.get('fileName')}\n"
            f"Размер: {prepared.get('finalSize')} байт, сжато: {prepared.get('compressed')}, "
            f"сверх лимита 2МБ: {prepared.get('overLimit')}\n"
            f"Состояние пакета: {json.dumps(pack, ensure_ascii=False)}\n"
        )
        if needs_tr_flag:
            user_text += (
                "Перевод обязателен: в поле translation верни EN с сохранением макета "
                "(шапка, поля, строки таблицы через | , итоги) — не одним абзацем.\n"
            )
        user_text += "Верни JSON по схеме."
        review_tokens = 2200 if needs_tr_flag else 1400

        content: list | str
        model = TEXT_MODEL
        if image_data_url.startswith("data:image/"):
            model = VISION_MODEL
            content = [
                {"type": "image_url", "image_url": {"url": image_data_url}},
                {"type": "text", "text": user_text},
            ]
        else:
            content = user_text + (
                "\nИзображение недоступно (PDF или нет превью). "
                "Оцени по имени файла и состоянию пакета; ocrText оставь пустым."
            )

        vision_used = model == VISION_MODEL
        raw_text = ""
        try:
            raw = call_zhipu(
                model,
                [
                    {"role": "system", "content": REVIEW_SYSTEM},
                    {"role": "user", "content": content},
                ],
                max_tokens=review_tokens,
            )
            raw_text = extract_text(raw)
            parsed = parse_json_block(raw_text)
        except Exception as first_err:
            # Если vision уже «увидела» документ, но JSON кривой — не уходим в text-only
            # без картинки (иначе пустой OCR и фраза «нет изображения»).
            if vision_used and raw_text:
                raise RuntimeError(
                    f"Vision ответила, но JSON не разобран: {first_err}. Фрагмент: {raw_text[:240]}"
                ) from first_err
            if model != TEXT_MODEL:
                raw = call_zhipu(
                    TEXT_MODEL,
                    [
                        {"role": "system", "content": REVIEW_SYSTEM},
                        {
                            "role": "user",
                            "content": user_text
                            + f"\nVision model failed: {first_err}. Работай без изображения.",
                        },
                    ],
                    max_tokens=review_tokens,
                )
                raw_text = extract_text(raw)
                parsed = parse_json_block(raw_text)
            else:
                raise

        status = parsed.get("status") if parsed.get("status") in ("ok", "warn", "fail") else "warn"
        comments = [str(x).strip() for x in (parsed.get("comments") or []) if str(x).strip()]
        advice = [str(x).strip() for x in (parsed.get("advice") or []) if str(x).strip()]
        translation_raw = parsed.get("translation")
        if isinstance(translation_raw, dict):
            translation_text = str(
                translation_raw.get("english")
                or translation_raw.get("text")
                or translation_raw.get("draft")
                or ""
            ).strip()
        else:
            translation_text = str(translation_raw or "").strip()
        ocr_text = str(parsed.get("ocrText") or "").strip()
        needs_tr = bool(doc.get("needsTranslation"))

        # Если vision отработала, но перевод пустой — доберём отдельным текстовым шагом по OCR
        if needs_tr and vision_used and ocr_text and not translation_text:
            try:
                tr_raw = call_zhipu(
                    TEXT_MODEL,
                    [
                        {
                            "role": "system",
                            "content": (
                                "Ты переводчик визовых документов RU→EN. "
                                "Сохрани структуру (поля, строки таблицы через |). "
                                "Ответь ТОЛЬКО текстом перевода на английском, без JSON и без пояснений. "
                                "Первая строка: TRANSLATION DRAFT — layout preserved (not certified)"
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Тип документа: {doc.get('title')}\n\n"
                                f"Распознанный текст:\n{ocr_text}"
                            ),
                        },
                    ],
                    max_tokens=1800,
                )
                translation_text = extract_text(tr_raw).strip()
            except Exception:
                pass

        return {
            "ok": True,
            "source": "z.ai",
            "model": model,
            "status": status,
            "comments": comments or ["Модель ответила без подробных комментариев."],
            "packComment": str(parsed.get("packComment") or "").strip(),
            "advice": advice,
            "assistant": str(parsed.get("assistant") or "").strip(),
            "ocrText": ocr_text,
            "translation": {
                "needed": needs_tr,
                "originalNote": (
                    "Черновик EN с сохранением структуры документа (шапка, поля, таблица). "
                    "Не заверенный перевод — макет приблизительный."
                    if needs_tr
                    else "Перевод не обязателен для этого пункта."
                ),
                "english": translation_text if needs_tr else "",
            },
        }

    def handle_pack(self, data: dict) -> dict:
        pack = data.get("pack") or []
        chunks = retrieve_rag(
            "что загружено чего не хватает документы финансы перевод",
            pack,
            limit=3,
        )
        raw = call_zhipu(
            TEXT_MODEL,
            [
                {"role": "system", "content": PACK_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        format_rag_blocks(chunks)
                        + "\n\nСостояние пакета:\n"
                        + format_pack_for_llm(pack)
                        + "\n\nСкажи простым языком, что загружено, чего нет, и дай советы. "
                        "Не упоминай RAG, JSON и технические поля."
                    ),
                },
            ],
            max_tokens=900,
        )
        parsed = parse_json_block(extract_text(raw))
        return {
            "ok": True,
            "source": "z.ai",
            "model": TEXT_MODEL,
            "assistant": str(parsed.get("assistant") or "").strip(),
            "uploaded": parsed.get("uploaded") or [],
            "missingRequired": parsed.get("missingRequired") or [],
            "missingOptional": parsed.get("missingOptional") or [],
            "advice": parsed.get("advice") or [],
            "rag": [{"id": c.get("id"), "title": c.get("title")} for c in chunks],
        }

    def handle_ask(self, data: dict) -> dict:
        question = str(data.get("question") or "").strip()
        if not question:
            raise ValueError("Пустой вопрос")
        pack = data.get("pack") or []
        history = data.get("history") or []
        chunks = retrieve_rag(question, pack, limit=4)

        messages = [{"role": "system", "content": ASK_SYSTEM}]
        for turn in history[-6:]:
            role = turn.get("role")
            content = str(turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content[:2000]})

        messages.append(
            {
                "role": "user",
                "content": (
                    format_rag_blocks(chunks)
                    + "\n\nСостояние пакета:\n"
                    + format_pack_for_llm(pack)
                    + "\n\nВопрос пользователя:\n"
                    + question
                    + "\n\nОтветь простым языком. Не упоминай RAG, JSON, required, needsTranslation."
                ),
            }
        )

        raw = call_zhipu(TEXT_MODEL, messages, max_tokens=1100)
        answer = extract_text(raw)
        return {
            "ok": True,
            "source": "z.ai+rag",
            "model": TEXT_MODEL,
            "answer": answer,
            "rag": [{"id": c.get("id"), "title": c.get("title")} for c in chunks],
        }

    def log_message(self, fmt: str, *args) -> None:
        print(f"[uk-visa-pack] {self.address_string()} {fmt % args}")


def main() -> None:
    if not API_KEY:
        print("WARNING: ZHIPUAI_API_KEY пуст — LLM-эндпоинты не заработают.")
    # На Railway/Render нужен 0.0.0.0; локально по умолчанию 127.0.0.1
    bind_host = (
        "0.0.0.0"
        if (os.getenv("RAILWAY_ENVIRONMENT") or os.getenv("RENDER") or HOST == "0.0.0.0")
        else HOST
    )
    server = ThreadingHTTPServer((bind_host, PORT), Handler)
    print(f"UK Visa Pack → http://{bind_host}:{PORT}")
    print(f"Модели: text={TEXT_MODEL}, vision={VISION_MODEL}")
    server.serve_forever()


if __name__ == "__main__":
    main()
