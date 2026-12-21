"""Single-worker admission and short-lived, client-owned scoring jobs."""
import asyncio
from collections import deque
from hashlib import sha256
import os
from secrets import token_hex
import time

import anyio
from anyio import to_process
from fastapi import HTTPException
from starlette.datastructures import Headers
from starlette.responses import JSONResponse

SYNC_ROWS = 512
JOB_ROWS = 2048
MAX_CALLS = 30
TIMEOUT = 20


class Limits:
    def __init__(self):
        keys = [key.strip() for key in os.getenv("SCORING_CLIENT_KEYS", "").split(",")]
        if not 1 <= len(keys) <= 32 or len(keys) != len(set(keys)) or any(
            not (32 <= len(key) <= 128 and key.isascii() and key.isalnum()) for key in keys
        ):
            raise RuntimeError("Set SCORING_CLIENT_KEYS to distinct 32-128 character alphanumeric keys")
        self.calls = {sha256(key.encode()).digest(): deque() for key in keys}
        self.active = set()
        self.jobs = {}
        self.tasks = set()
        self.uploads = set()

    def admit(self, headers):
        scheme, _, key = headers.get("authorization", "").partition(" ")
        owner = sha256(key.encode()).digest()
        if scheme.lower() != "bearer" or owner not in self.calls:
            raise HTTPException(401, "A client key is required")
        now = time.monotonic()
        calls = self.calls[owner]
        while calls and calls[0] <= now - 60:
            calls.popleft()
        if len(calls) >= MAX_CALLS:
            raise HTTPException(429, "Client request budget exhausted")
        calls.append(now)
        return owner

    def reserve(self, owner):
        if len(self.active) >= 2 or owner in self.active:
            raise HTTPException(429, "Scoring capacity is busy")
        self.active.add(owner)

    async def run(self, owner, fn, body):
        try:
            with anyio.fail_after(TIMEOUT):
                return await to_process.run_sync(fn, body, cancellable=True)
        except TimeoutError as exc:
            raise HTTPException(504, "Scoring time limit reached") from exc
        finally:
            self.active.discard(owner)

    def submit(self, owner, fn, body):
        self.reserve(owner)
        job_id = token_hex(16)
        record = {"status": "running"}
        self.jobs[owner] = job_id, record

        async def finish():
            try:
                result = await self.run(owner, fn, body)
                record.update(status="complete", result=result)
            except Exception:
                record.update(status="failed")
            finally:
                asyncio.get_running_loop().call_later(300, self.expire, owner, job_id)

        task = asyncio.create_task(finish())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return {"job_id": job_id}

    def expire(self, owner, job_id):
        if self.jobs.get(owner, (None,))[0] == job_id:
            del self.jobs[owner]


class Admission:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (scope["method"] != "POST" and not scope["path"].startswith("/jobs/")):
            return await self.app(scope, receive, send)
        limits = scope["app"].state.limits
        headers = Headers(scope=scope)
        try:
            owner = limits.admit(headers)
            scope.setdefault("state", {})["owner"] = owner
            if scope["method"] == "POST":
                if len(limits.uploads) >= 4 or owner in limits.uploads:
                    raise HTTPException(429, "Another request is being processed")
                limits.uploads.add(owner)
                try:
                    maximum = 1024 * 1024 if scope["path"].startswith("/jobs/") else 256 * 1024
                    if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                        raise HTTPException(415, "JSON required")
                    length = headers.get("content-length", "0")
                    if len(length) > 10 or not length.isascii() or not length.isdecimal() or int(length) > maximum:
                        raise HTTPException(413, "Request too large")
                    data = bytearray()
                    with anyio.fail_after(10):
                        while True:
                            message = await receive()
                            if message["type"] == "http.disconnect":
                                return
                            chunk = message.get("body", b"")
                            if len(data) + len(chunk) > maximum:
                                raise HTTPException(413, "Request too large")
                            data.extend(chunk)
                            if not message.get("more_body", False):
                                break
                finally:
                    limits.uploads.discard(owner)

                async def replay():
                    return {"type": "http.request", "body": bytes(data), "more_body": False}

                receive = replay
        except TimeoutError:
            return await JSONResponse({"detail": "Upload timed out"}, 408)(scope, receive, send)
        except HTTPException as exc:
            return await JSONResponse({"detail": exc.detail}, exc.status_code)(scope, receive, send)
        await self.app(scope, receive, send)
