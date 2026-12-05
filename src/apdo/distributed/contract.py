from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any


def callable_contract(value: Any, label: str) -> dict[str, Any]:
    if value is None:
        return {"label": label, "present": False}
    target = value
    if not callable(target):
        return {
            "label": label,
            "present": True,
            "callable": False,
            "type": f"{type(target).__module__}.{type(target).__qualname__}",
        }
    target_type = type(target)
    contract: dict[str, Any] = {
        "label": label,
        "present": True,
        "callable": True,
        "type": f"{target_type.__module__}.{target_type.__qualname__}",
        "module": str(getattr(target, "__module__", "")),
        "qualname": str(getattr(target, "__qualname__", getattr(target, "__name__", ""))),
    }
    code = getattr(target, "__code__", None)
    if code is None and not isinstance(target, type):
        code = getattr(target.__call__, "__code__", None)
    if code is not None:
        contract["code_sha256"] = _code_digest(code)
    defaults = getattr(target, "__defaults__", None)
    if defaults:
        contract["defaults"] = _bounded_repr(defaults)
    keywords = getattr(target, "__kwdefaults__", None)
    if keywords:
        contract["kwdefaults"] = _bounded_repr(keywords)
    wrapped = getattr(target, "func", None)
    if wrapped is not None:
        contract["wrapped"] = callable_contract(wrapped, f"{label}.func")
    return contract


def generator_contract(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    contract: dict[str, Any] = {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
    }
    get_state = getattr(value, "get_state", None)
    if callable(get_state):
        try:
            state = get_state()
            raw = state.numpy().tobytes() if hasattr(state, "numpy") else bytes(state)
            contract["state_sha256"] = hashlib.sha256(raw).hexdigest()
        except Exception as exc:
            contract["state_error"] = f"{type(exc).__name__}: {exc}"
    return contract


def normalize_contract(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        payload: Any = dict(value)
    else:
        payload = {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": _bounded_repr(value),
        }
    try:
        return json.loads(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"distributed contract is not JSON-serializable: {exc}") from exc


def contract_digest(contract: Mapping[str, Any]) -> str:
    payload = json.dumps(
        dict(contract),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def contract_differences(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> tuple[str, ...]:
    differences: list[str] = []
    _diff_values("", left, right, differences)
    return tuple(differences)


def _diff_values(
    prefix: str,
    left: Any,
    right: Any,
    differences: list[str],
) -> None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        keys = sorted(set(left) | set(right))
        for key in keys:
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left:
                differences.append(f"{path}: missing on this rank")
            elif key not in right:
                differences.append(f"{path}: missing on another rank")
            else:
                _diff_values(path, left[key], right[key], differences)
        return
    if left != right:
        differences.append(
            f"{prefix or '<contract>'}: local={_bounded_repr(left)} other={_bounded_repr(right)}"
        )


def _code_digest(code: Any) -> str:
    payload = "|".join(
        [
            str(getattr(code, "co_code", b"")),
            repr(getattr(code, "co_consts", ())),
            repr(getattr(code, "co_names", ())),
            repr(getattr(code, "co_varnames", ())),
            str(getattr(code, "co_argcount", 0)),
            str(getattr(code, "co_kwonlyargcount", 0)),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _bounded_repr(value: Any, limit: int = 300) -> str:
    try:
        rendered = repr(value)
    except Exception as exc:
        rendered = f"<repr failed: {type(exc).__name__}: {exc}>"
    if len(rendered) > limit:
        return rendered[:limit] + "..."
    return rendered
