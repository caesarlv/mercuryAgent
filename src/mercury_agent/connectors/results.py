"""本机临时工具结果。文件名不可由模型指定，引用绑定工作区、用户、Agent 和会话。"""

import codecs
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

from pydantic import BaseModel

RESULT_KEY = "mercury_result"
MAX_BYTES = 16 * 1024 * 1024
HEADER = 8  # 正文长度。artifact 仅供宿主保存，不能通过分页读到。


def _serialize(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError("unsupported tool result")


def _parts(message):
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), default=_serialize)
    if isinstance(message.content, str):
        yield False, message.content
    else:
        for part in encoder.iterencode(message.content):
            yield False, part
    if message.artifact is not None:
        for part in encoder.iterencode(message.artifact):
            yield True, part


class ResultStore:
    """一个工作区一个实例。落盘时限制单条及目录大小，按 UTF-8 字节偏移分页。"""

    def __init__(self, root: Path, ttl: int, quota: int):
        self.root = root / "tool-results"
        self.ttl = ttl
        self.quota = quota
        self.lock = threading.Lock()

    def _path(self, scope, result_id):
        if not re.fullmatch("[0-9a-f]{32}", result_id):
            raise ValueError("invalid result")
        digest = hashlib.sha256(json.dumps([*scope, result_id]).encode()).hexdigest()
        return self.root / (digest + ".result")

    def _collect(self, incoming=0):
        now = time.time()
        total = 0
        for path in self.root.glob("*.result"):
            info = path.stat()
            if now - info.st_mtime >= self.ttl:
                path.unlink(missing_ok=True)
            else:
                total += info.st_size
        if incoming and total + incoming > self.quota:
            raise ValueError("workspace quota exceeded")

    def cleanup(self):
        with self.lock:
            self._collect()

    def compact(self, message, scope, limit):
        # 最多缓存内联阈值的文本。大数组逐片落盘，不额外构建完整 JSON 字符串。
        parts = iter(_parts(message))
        prefix = []
        count = 0
        for private, part in parts:
            prefix.append((private, part))
            count += len(part)
            if count > limit:
                break
        else:
            if isinstance(message.artifact, dict) and RESULT_KEY in message.artifact:
                return message.model_copy(update={"artifact": None})
            return message

        if not scope or message.status == "error":
            raise ValueError("cannot persist result")
        result_id = secrets.token_hex(16)
        path = self._path(scope, result_id)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = None
        try:
            with self.lock, tempfile.NamedTemporaryFile(dir=self.root, delete=False) as stream:
                temp = Path(stream.name)
                size = HEADER
                public = chars = 0
                stream.write(bytes(HEADER))
                for group in (prefix, parts):
                    for private, part in group:
                        if not private:
                            chars += len(part)
                        for i in range(0, len(part), 65536):
                            block = part[i : i + 65536].encode()
                            size += len(block)
                            if not private:
                                public += len(block)
                            if size > min(MAX_BYTES, self.quota):
                                raise ValueError("oversize result")
                            stream.write(block)
                stream.seek(0)
                stream.write(public.to_bytes(HEADER, "big"))
                stream.flush()
                self._collect(size)
                os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        ref = {RESULT_KEY: result_id}
        if not public:
            return message.model_copy(update={"content": "工具未返回正文。", "artifact": ref})
        if chars <= limit:
            return message.model_copy(update={"content": message.content, "artifact": ref})
        preview = self.page(scope, result_id, 0, min(900, limit - 260))
        return message.model_copy(
            update={
                "content": f"正文共 {public} 字节，预览如下。用 read_result 续读。\n{preview}",
                "artifact": ref,
            }
        )

    def page(self, scope, result_id, offset, limit):
        if not 0 <= offset < MAX_BYTES or limit < 1:
            raise ValueError("invalid page")
        path = self._path(scope, result_id)
        with path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            public = int.from_bytes(stream.read(HEADER), "big")
            if (
                not offset < public <= info.st_size - HEADER
                or time.time() - info.st_mtime >= self.ttl
            ):
                raise ValueError("expired or out of range")
            stream.seek(HEADER + offset)
            # 多读至多四个字节/字符，丢弃末尾不完整字符。非法起点直接拒绝。
            raw = stream.read(min(limit * 4, public - offset))
            chunk = codecs.utf_8_decode(raw, "strict", False)[0][:limit]
        end = offset + len(chunk.encode())
        next_offset = end if end < public else "结束"
        return f"result_id={result_id} offset={offset} next_offset={next_offset}\n{chunk}"
