import asyncio
import re

from groq import AsyncGroq, RateLimitError


def _strip_think(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    # Also strip unclosed think blocks (truncated by max_tokens)
    think_start = cleaned.find("<think>")
    if think_start != -1:
        cleaned = cleaned[:think_start]
    return cleaned.strip()


class LLM:
    def __init__(self, api_key: str):
        self._client = AsyncGroq(api_key=api_key)

    async def _call_with_retry(self, model: str, messages: list[dict], temperature: float = 0.2, max_tokens: int = 1024) -> str:
        try:
            resp = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return _strip_think(resp.choices[0].message.content or "")
        except RateLimitError as exc:
            retry_after = float(exc.response.headers.get("retry-after", "5"))
            await asyncio.sleep(retry_after)
            resp = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return _strip_think(resp.choices[0].message.content or "")

    async def call(self, model: str, prompt: str, system: str = "", temperature: float = 0.2, max_tokens: int = 1024) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return await self._call_with_retry(model, messages, temperature, max_tokens)

    async def stream_answer(self, model: str, prompt: str, system: str = ""):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                temperature=0.2,
            )
            async for token in self._iter_stream(stream):
                yield token
        except RateLimitError as exc:
            retry_after = float(exc.response.headers.get("retry-after", "5"))
            await asyncio.sleep(retry_after)
            stream = await self._client.chat.completions.create(
                model=model,
                messages=messages,
                stream=True,
                temperature=0.2,
            )
            async for token in self._iter_stream(stream):
                yield token

    async def _iter_stream(self, stream):
        buf = ""
        in_think = False
        async for part in stream:
            delta = part.choices[0].delta.content
            if not delta:
                continue
            buf += delta
            while buf:
                if in_think:
                    end = buf.find("</think>")
                    if end == -1:
                        buf = ""
                        break
                    buf = buf[end + 7:]
                    in_think = False
                else:
                    start = buf.find("<think>")
                    if start == -1:
                        yield buf
                        buf = ""
                        break
                    else:
                        if start > 0:
                            yield buf[:start]
                        buf = buf[start + 6:]
                        in_think = True
        if buf and not in_think:
            yield buf
