from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import multiprocessing.context as mp_context
import re
import struct
import types
from collections.abc import Mapping
from typing import Any

import torch

_CODE_DIGEST_DOMAIN = b"apdo.code.v1\x00"
_ADDRESS_RE = re.compile(r" at 0x[0-9a-fA-F]+>")


def callable_contract(
    value: Any,
    label: str,
    *,
    _seen: frozenset[int] = frozenset(),
) -> dict[str, Any]:
    if value is None:
        return {"label": label, "present": False}
    target = value
    if not callable(target):
        return {
            "label": label,
            "present": True,
            "callable": False,
            "type": _type_name(target),
        }
    target_id = id(target)
    if target_id in _seen:
        return {
            "label": label,
            "present": True,
            "callable": True,
            "type": _type_name(target),
            "cycle": True,
        }
    next_seen = _seen | {target_id}
    contract: dict[str, Any] = {
        "label": label,
        "present": True,
        "callable": True,
        "type": _type_name(target),
        "module": str(getattr(target, "__module__", "")),
        "qualname": str(getattr(target, "__qualname__", getattr(target, "__name__", ""))),
    }
    if inspect.ismethod(target):
        contract["bound_self_type"] = _type_name(target.__self__)
    code_owner: Any = target
    code = getattr(target, "__code__", None)
    if code is None and not isinstance(target, type):
        call_attr = target.__call__
        code = getattr(call_attr, "__code__", None)
        if code is not None:
            code_owner = call_attr
    if code is not None:
        contract["code_sha256"] = _code_digest(code)
    defaults = getattr(code_owner, "__defaults__", None)
    if defaults:
        contract["defaults"] = _canonical_json_value(defaults, _seen=next_seen)
    keywords = getattr(code_owner, "__kwdefaults__", None)
    if keywords:
        contract["kwdefaults"] = _canonical_json_value(keywords, _seen=next_seen)
    wrapped = getattr(target, "func", None)
    if wrapped is not None:
        contract["wrapped"] = callable_contract(wrapped, f"{label}.func", _seen=next_seen)
    if isinstance(target, functools.partial):
        if target.args:
            contract["partial_args"] = _canonical_json_value(target.args, _seen=next_seen)
        if target.keywords:
            contract["partial_keywords"] = _canonical_json_value(target.keywords, _seen=next_seen)
    wrapped_target = getattr(target, "__wrapped__", None)
    if (
        wrapped_target is not None
        and wrapped_target is not target
        and wrapped_target is not wrapped
    ):
        contract["wrapped_target"] = callable_contract(
            wrapped_target,
            f"{label}.__wrapped__",
            _seen=next_seen,
        )
    return contract


def generator_contract(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    contract: dict[str, Any] = {
        "type": _type_name(value),
    }
    get_state = getattr(value, "get_state", None)
    if callable(get_state):
        try:
            state = get_state()
            raw = _state_bytes(state)
            contract["state_sha256"] = hashlib.sha256(raw).hexdigest()
        except Exception as exc:
            contract["state_error"] = f"{type(exc).__name__}: {exc}"
    return contract


def normalize_contract(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        payload: Any = value
    elif isinstance(value, mp_context.BaseContext):
        payload = {
            "type": _type_name(value),
            "start_method": value.get_start_method(),
        }
    elif isinstance(value, Mapping):
        payload = {str(key): _canonical_json_value(item) for key, item in value.items()}
    else:
        payload = {
            "type": _type_name(value),
            "value": _stable_repr(value),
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
    payload = _CODE_DIGEST_DOMAIN + _encode_code(code, seen=frozenset())
    return hashlib.sha256(payload).hexdigest()


def _frame(tag: bytes, data: bytes) -> bytes:
    return tag + struct.pack(">Q", len(data)) + data


def _encode_float(value: float) -> bytes:
    if math.isnan(value):
        return _frame(b"F", b"nan")
    return _frame(b"F", struct.pack(">d", value))


def _encode_code(code: Any, *, seen: frozenset[int]) -> bytes:
    code_id = id(code)
    if code_id in seen:
        return _frame(b"O", b"cycle")
    next_seen = seen | {code_id}
    parts = [
        _encode_value(bytes(getattr(code, "co_code", b"")), seen=next_seen),
        _encode_value(tuple(getattr(code, "co_consts", ())), seen=next_seen),
        _encode_value(tuple(getattr(code, "co_names", ())), seen=next_seen),
        _encode_value(tuple(getattr(code, "co_varnames", ())), seen=next_seen),
        _encode_value(tuple(getattr(code, "co_freevars", ())), seen=next_seen),
        _encode_value(tuple(getattr(code, "co_cellvars", ())), seen=next_seen),
        _encode_value(int(getattr(code, "co_argcount", 0)), seen=next_seen),
        _encode_value(int(getattr(code, "co_posonlyargcount", 0)), seen=next_seen),
        _encode_value(int(getattr(code, "co_kwonlyargcount", 0)), seen=next_seen),
        _encode_value(int(getattr(code, "co_flags", 0)), seen=next_seen),
        _encode_value(bytes(getattr(code, "co_exceptiontable", b"")), seen=next_seen),
    ]
    return _frame(b"O", b"".join(parts))


def _encode_value(value: Any, *, seen: frozenset[int]) -> bytes:
    if value is None:
        return _frame(b"N", b"")
    if value is Ellipsis:
        return _frame(b"E", b"")
    if isinstance(value, bool):
        return _frame(b"B", b"\x01" if value else b"\x00")
    if isinstance(value, int):
        return _frame(b"I", str(value).encode("ascii"))
    if isinstance(value, float):
        return _encode_float(value)
    if isinstance(value, complex):
        return _frame(b"C", _encode_float(value.real) + _encode_float(value.imag))
    if isinstance(value, str):
        return _frame(b"S", value.encode("utf-8"))
    if isinstance(value, bytes):
        return _frame(b"Y", value)
    if isinstance(value, (bytearray, memoryview)):
        return _frame(b"M", bytes(value))
    if isinstance(value, types.CodeType):
        return _encode_code(value, seen=seen)
    if isinstance(value, tuple):
        if id(value) in seen:
            return _frame(b"T", b"cycle")
        next_seen = seen | {id(value)}
        encoded = [_encode_value(item, seen=next_seen) for item in value]
        return _frame(b"T", struct.pack(">Q", len(encoded)) + b"".join(encoded))
    if isinstance(value, list):
        if id(value) in seen:
            return _frame(b"L", b"cycle")
        next_seen = seen | {id(value)}
        encoded = [_encode_value(item, seen=next_seen) for item in value]
        return _frame(b"L", struct.pack(">Q", len(encoded)) + b"".join(encoded))
    if isinstance(value, frozenset):
        if id(value) in seen:
            return _frame(b"Z", b"cycle")
        next_seen = seen | {id(value)}
        encoded = sorted(_encode_value(item, seen=next_seen) for item in value)
        return _frame(b"Z", struct.pack(">Q", len(encoded)) + b"".join(encoded))
    if isinstance(value, set):
        if id(value) in seen:
            return _frame(b"X", b"cycle")
        next_seen = seen | {id(value)}
        encoded = sorted(_encode_value(item, seen=next_seen) for item in value)
        return _frame(b"X", struct.pack(">Q", len(encoded)) + b"".join(encoded))
    if isinstance(value, Mapping):
        if id(value) in seen:
            return _frame(b"D", b"cycle")
        next_seen = seen | {id(value)}
        pairs = sorted(
            _encode_value(key, seen=next_seen) + _encode_value(item, seen=next_seen)
            for key, item in value.items()
        )
        return _frame(b"D", struct.pack(">Q", len(pairs)) + b"".join(pairs))
    if isinstance(value, slice):
        return _frame(
            b"K",
            _encode_value(value.start, seen=seen)
            + _encode_value(value.stop, seen=seen)
            + _encode_value(value.step, seen=seen),
        )
    if isinstance(value, type):
        return _frame(b"P", _class_name(value).encode("utf-8"))
    return _frame(
        b"R",
        _encode_value(_type_name(value), seen=seen) + _encode_value(_stable_repr(value), seen=seen),
    )


def _canonical_json_value(
    value: Any,
    *,
    _seen: frozenset[int] = frozenset(),
) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return {"__apdo_type__": "float", "value": "nan" if math.isnan(value) else str(value)}
    if value is Ellipsis:
        return {"__apdo_type__": "ellipsis"}
    if isinstance(value, complex):
        return {
            "__apdo_type__": "complex",
            "real": _canonical_json_value(value.real, _seen=_seen),
            "imag": _canonical_json_value(value.imag, _seen=_seen),
        }
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw = bytes(value)
        return {
            "__apdo_type__": type(value).__name__,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "length": len(raw),
        }
    if isinstance(value, types.CodeType):
        return {"__apdo_type__": "code", "code_sha256": _code_digest(value)}
    if isinstance(value, mp_context.BaseContext):
        return {
            "__apdo_type__": "multiprocessing_context",
            "type": _type_name(value),
            "start_method": value.get_start_method(),
        }
    if id(value) in _seen:
        return {"__apdo_type__": "cycle", "type": _type_name(value)}
    next_seen = _seen | {id(value)}
    if isinstance(value, tuple):
        return {
            "__apdo_type__": "tuple",
            "items": [_canonical_json_value(item, _seen=next_seen) for item in value],
        }
    if isinstance(value, list):
        return [_canonical_json_value(item, _seen=next_seen) for item in value]
    if isinstance(value, (frozenset, set)):
        items = [_canonical_json_value(item, _seen=next_seen) for item in value]
        items.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
        return {"__apdo_type__": type(value).__name__, "items": items}
    if isinstance(value, Mapping):
        entries = [
            {
                "key": _canonical_json_value(key, _seen=next_seen),
                "value": _canonical_json_value(item, _seen=next_seen),
            }
            for key, item in value.items()
        ]
        entries.sort(key=lambda entry: json.dumps(entry, sort_keys=True, separators=(",", ":")))
        return {"__apdo_type__": "mapping", "entries": entries}
    if isinstance(value, slice):
        return {
            "__apdo_type__": "slice",
            "start": _canonical_json_value(value.start, _seen=next_seen),
            "stop": _canonical_json_value(value.stop, _seen=next_seen),
            "step": _canonical_json_value(value.step, _seen=next_seen),
        }
    if isinstance(value, type):
        return {"__apdo_type__": "type", "name": _class_name(value)}
    if callable(value):
        return callable_contract(value, "<callable>", _seen=_seen)
    return {
        "__apdo_type__": "object",
        "type": _type_name(value),
        "repr": _stable_repr(value),
    }


def _state_bytes(state: Any) -> bytes:
    if isinstance(state, (bytes, bytearray, memoryview)):
        return bytes(state)
    if isinstance(state, torch.Tensor):
        flat = state.detach().cpu().contiguous().view(-1)
        if flat.dtype != torch.uint8:
            flat = flat.to(torch.uint8)
        return bytes(flat.tolist())
    if hasattr(state, "tolist"):
        return bytes(state.tolist())
    return bytes(state)


def _type_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _class_name(cls: type[Any]) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _stable_repr(value: Any, limit: int = 300) -> str:
    rendered = _bounded_repr(value, limit=limit)
    return _ADDRESS_RE.sub(">", rendered)


def _bounded_repr(value: Any, limit: int = 300) -> str:
    try:
        rendered = repr(value)
    except Exception as exc:
        rendered = f"<repr failed: {type(exc).__name__}: {exc}>"
    if len(rendered) > limit:
        return rendered[:limit] + "..."
    return rendered
