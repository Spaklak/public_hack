"""Execute pandas code in a separate Python subprocess.

Безопасность не на production-уровне — это hack-MVP. Subprocess изолирует от
основного приложения по namespace и даёт timeout, но не ограничивает доступ
к файловой системе и не лимитирует память. См. лог проекта — RLIMIT/Docker
запланирован как следующая итерация.

Контракт с пользовательским кодом:
  - Перед `code` в namespace гарантированно есть переменная `df` (pandas.DataFrame).
  - Read-операции должны присвоить переменную `result` (что угодно сериализуемое).
  - Write-операции должны присвоить переменную `df_out` (новый DataFrame).
  - Можно и то и другое одновременно (например, вернуть превью + новый df).

Runner печатает в stdout одну JSON-строку с полями:
  status: "ok" | "error"
  result_repr:    str | None   — текстовое представление `result` (короткое)
  result_type:    str | None
  df_out_path:    str | None   — путь к parquet-файлу с новым df, если был
  df_out_shape:   [int,int] | None
  stdout:         str          — что пользовательский код напечатал
  error:          str | None
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import uuid
from dataclasses import dataclass


DEFAULT_TIMEOUT_S = 15.0
MAX_RESULT_REPR_CHARS = 4000


@dataclass
class SandboxResult:
    status: str  # "ok" | "error" | "timeout"
    result_repr: str | None
    result_type: str | None
    df_out_path: str | None
    df_out_shape: tuple[int, int] | None
    stdout: str
    error: str | None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "result_repr": self.result_repr,
            "result_type": self.result_type,
            "df_out_path": self.df_out_path,
            "df_out_shape": list(self.df_out_shape) if self.df_out_shape else None,
            "stdout": self.stdout,
            "error": self.error,
        }


_RUNNER_TEMPLATE = '''
import sys, json, io, contextlib, traceback
import pandas as pd
import numpy as np

INPUT_PARQUET = {input_parquet!r}
OUTPUT_PARQUET = {output_parquet!r}
MAX_REPR = {max_repr}

_buf = io.StringIO()
_payload = {{
    "status": "ok",
    "result_repr": None,
    "result_type": None,
    "df_out_path": None,
    "df_out_shape": None,
    "stdout": "",
    "error": None,
}}

try:
    df = pd.read_parquet(INPUT_PARQUET)
except Exception as e:
    _payload["status"] = "error"
    _payload["error"] = f"failed to load input parquet: {{e}}"
    print(json.dumps(_payload))
    sys.exit(0)

_locals = {{"df": df, "pd": pd, "np": np}}

try:
    with contextlib.redirect_stdout(_buf):
        exec({code!r}, _locals, _locals)
except Exception as e:
    _payload["status"] = "error"
    _payload["error"] = f"{{type(e).__name__}}: {{e}}"
    _payload["stdout"] = _buf.getvalue()[-MAX_REPR:]
    print(json.dumps(_payload))
    sys.exit(0)

_payload["stdout"] = _buf.getvalue()[-MAX_REPR:]

# Сериализуем result, если был выставлен.
if "result" in _locals:
    r = _locals["result"]
    _payload["result_type"] = type(r).__name__
    try:
        if isinstance(r, pd.DataFrame):
            text = r.head(50).to_string()
        elif isinstance(r, pd.Series):
            text = r.head(50).to_string()
        else:
            text = repr(r)
    except Exception as e:
        text = f"<repr failed: {{e}}>"
    _payload["result_repr"] = text[:MAX_REPR]

# Сохраняем df_out, если был выставлен.
if "df_out" in _locals:
    out = _locals["df_out"]
    if not isinstance(out, pd.DataFrame):
        _payload["status"] = "error"
        _payload["error"] = f"df_out must be a DataFrame, got {{type(out).__name__}}"
    else:
        try:
            out.to_parquet(OUTPUT_PARQUET, index=False)
            _payload["df_out_path"] = OUTPUT_PARQUET
            _payload["df_out_shape"] = [int(out.shape[0]), int(out.shape[1])]
        except Exception as e:
            _payload["status"] = "error"
            _payload["error"] = f"failed to save df_out: {{e}}"

print(json.dumps(_payload))
'''


def execute(
    *,
    input_parquet: str,
    code: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    workdir: str | None = None,
) -> SandboxResult:
    """Run user pandas-code with df preloaded from `input_parquet`.

    Returns SandboxResult. Never raises (errors are encoded in `status`).
    """
    workdir = workdir or tempfile.gettempdir()
    output_parquet = os.path.join(workdir, f"sandbox_out_{uuid.uuid4().hex}.parquet")

    runner = _RUNNER_TEMPLATE.format(
        input_parquet=input_parquet,
        output_parquet=output_parquet,
        max_repr=MAX_RESULT_REPR_CHARS,
        code=textwrap.dedent(code),
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(
            status="timeout",
            result_repr=None,
            result_type=None,
            df_out_path=None,
            df_out_shape=None,
            stdout="",
            error=f"execution exceeded {timeout_s}s",
        )

    raw = (proc.stdout or "").strip()
    if not raw:
        return SandboxResult(
            status="error",
            result_repr=None,
            result_type=None,
            df_out_path=None,
            df_out_shape=None,
            stdout="",
            error=(proc.stderr or "")[:MAX_RESULT_REPR_CHARS] or "empty output from sandbox",
        )

    # The runner is structured to always emit a single JSON object on stdout — even
    # on exceptions. If anything else slipped in (e.g. import errors before our
    # try/except), surface stderr.
    try:
        last_line = raw.splitlines()[-1]
        payload = json.loads(last_line)
    except (json.JSONDecodeError, IndexError) as e:
        return SandboxResult(
            status="error",
            result_repr=None,
            result_type=None,
            df_out_path=None,
            df_out_shape=None,
            stdout=raw[:MAX_RESULT_REPR_CHARS],
            error=f"runner output parse failed: {e}; stderr={proc.stderr[:500]!r}",
        )

    shape = tuple(payload["df_out_shape"]) if payload.get("df_out_shape") else None
    return SandboxResult(
        status=payload.get("status", "error"),
        result_repr=payload.get("result_repr"),
        result_type=payload.get("result_type"),
        df_out_path=payload.get("df_out_path"),
        df_out_shape=shape,  # type: ignore[arg-type]
        stdout=payload.get("stdout", ""),
        error=payload.get("error"),
    )
