from __future__ import annotations

import functools
import json
import multiprocessing as mp
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from apdo.distributed.contract import (
    _code_digest,
    callable_contract,
    contract_digest,
    generator_contract,
    normalize_contract,
)
from apdo.distributed.protocol import DISTRIBUTED_PROTOCOL_VERSION, TrialSpec


def _simple_a(x: int) -> int:
    return x + 1


def _simple_b(x: int) -> int:
    return x + 1


def _nested_a():
    def step(batch):
        return batch * 2

    return step


def _nested_b():
    def step(batch):
        return batch * 2

    return step


def _nested_different():
    def step(batch):
        return batch * 3

    return step


def _deep_nested_a():
    def outer(scale):
        def inner(batch):
            return batch + scale

        return inner

    return outer


def _deep_nested_b():
    def outer(scale):
        def inner(batch):
            return batch + scale

        return inner

    return outer


def _comp_a(items):
    return [item * 2 for item in items if item > 0]


def _comp_b(items):
    return [item * 2 for item in items if item > 0]


def _gen_a(items):
    return sum(item + 1 for item in items)


def _gen_b(items):
    return sum(item + 1 for item in items)


def _lambda_a():
    return lambda x: x + 5


def _lambda_b():
    return lambda x: x + 5


def _literal_int():
    return 1


def _literal_bool():
    return True


def _literal_float():
    return 1.0


def _literal_str():
    return "1"


def _literal_neg_zero():
    return -0.0


def _literal_pos_zero():
    return 0.0


def _literal_ellipsis():
    return ...


def _literal_none():
    return None


def _literal_complex_a():
    return 1 + 2j


def _literal_complex_b():
    return 1 + 3j


def _literal_bytes():
    return b"abc"


def _args_standard(a, b):
    return a + b


def _args_posonly(a, /, b):
    return a + b


def _args_kwonly(a, *, b):
    return a + b


def _frozenset_a(x):
    return x in {1, 2, "alpha", (3, 4), None}


def _frozenset_b(x):
    return x in {1, 2, "alpha", (3, 4), None}


def _default_helper(x):
    return x + 10


def _other_default_helper(x):
    return x + 20


def _fn_with_defaults_a(x, fn=_default_helper, *, tags=frozenset({"a", "b"})):
    return fn(x), tags


def _fn_with_defaults_b(x, fn=_other_default_helper, *, tags=frozenset({"a", "b"})):
    return fn(x), tags


class _CallableStep:
    def __init__(self, scale: int = 2) -> None:
        self.scale = scale

    def __call__(self, batch):
        return batch * self.scale


class _OtherCallableStep:
    def __call__(self, batch):
        return batch + 1


class _OwnerA:
    def run(self, batch):
        return batch


class _OwnerB:
    def run(self, batch):
        return batch


def _decorator(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


@_decorator
def _wrapped_a(batch):
    return batch + 1


@_decorator
def _wrapped_b(batch):
    return batch + 2


def _spawn_contract_worker(queue) -> None:
    payload = {
        "nested_digest": _code_digest(_nested_a.__code__),
        "deep_digest": _code_digest(_deep_nested_a.__code__),
        "frozenset_digest": _code_digest(_frozenset_a.__code__),
        "callable_digest": contract_digest(callable_contract(_nested_a, "training_step_factory")),
        "defaults_digest": contract_digest(callable_contract(_fn_with_defaults_a, "fn")),
        "mp_context": normalize_contract(mp.get_context("spawn")),
    }
    queue.put(payload)


def _compile_fn(source: str, name: str, filename: str = "<test>"):
    namespace: dict[str, object] = {}
    exec(compile(source, filename, "exec"), namespace)
    return namespace[name]


def test_code_digest_equalities_and_differences() -> None:
    assert _code_digest(_simple_a.__code__) == _code_digest(_simple_b.__code__)

    nested_src = "def factory():\n    def step(batch):\n        return batch * 2\n    return step\n"
    nested_diff_src = (
        "def factory():\n    def step(batch):\n        return batch * 3\n    return step\n"
    )
    deep_src = (
        "def factory():\n"
        "    def outer(scale):\n"
        "        def inner(batch):\n"
        "            return batch + scale\n"
        "        return inner\n"
        "    return outer\n"
    )
    comp_src = "def fn(items):\n    return [item * 2 for item in items if item > 0]\n"
    gen_src = "def fn(items):\n    return sum(item + 1 for item in items)\n"
    lambda_src = "def fn():\n    return lambda x: x + 5\n"

    assert _code_digest(_compile_fn(nested_src, "factory", "/a.py").__code__) == _code_digest(
        _compile_fn(nested_src, "factory", "/b.py").__code__
    )
    assert _code_digest(_compile_fn(deep_src, "factory", "/a.py").__code__) == _code_digest(
        _compile_fn(deep_src, "factory", "/b.py").__code__
    )
    assert _code_digest(_compile_fn(comp_src, "fn", "/a.py").__code__) == _code_digest(
        _compile_fn(comp_src, "fn", "/b.py").__code__
    )
    assert _code_digest(_compile_fn(gen_src, "fn", "/a.py").__code__) == _code_digest(
        _compile_fn(gen_src, "fn", "/b.py").__code__
    )
    assert _code_digest(_compile_fn(lambda_src, "fn", "/a.py").__code__) == _code_digest(
        _compile_fn(lambda_src, "fn", "/b.py").__code__
    )
    assert _code_digest(_frozenset_a.__code__) == _code_digest(_frozenset_b.__code__)
    fs_first = _simple_a.__code__.replace(co_consts=(frozenset([1, 2, "alpha", (3, 4), None]),))
    fs_second = _simple_a.__code__.replace(co_consts=(frozenset([None, (3, 4), "alpha", 2, 1]),))
    assert _code_digest(fs_first) == _code_digest(fs_second)

    assert _code_digest(_compile_fn(nested_src, "factory").__code__) != _code_digest(
        _compile_fn(nested_diff_src, "factory").__code__
    )
    assert _code_digest(_nested_a.__code__) != _code_digest(_nested_different.__code__)
    assert _code_digest(_args_standard.__code__) != _code_digest(_args_posonly.__code__)
    assert _code_digest(_args_standard.__code__) != _code_digest(_args_kwonly.__code__)
    assert _code_digest(_args_posonly.__code__) != _code_digest(_args_kwonly.__code__)

    literal_digests = [
        _code_digest(fn.__code__)
        for fn in (
            _literal_int,
            _literal_bool,
            _literal_float,
            _literal_str,
            _literal_neg_zero,
            _literal_pos_zero,
            _literal_ellipsis,
            _literal_none,
            _literal_complex_a,
            _literal_complex_b,
            _literal_bytes,
        )
    ]
    assert len(set(literal_digests)) == len(literal_digests)


def test_code_digest_is_independent_of_source_path(tmp_path: Path) -> None:
    source = (
        "def factory():\n"
        "    def step(batch):\n"
        "        return batch in {1, 'a', (2, 3)}\n"
        "    return step\n"
    )
    path_a = tmp_path / "dir_one" / "alpha.py"
    path_b = tmp_path / "deep" / "nested" / "dir_two" / "beta.py"
    path_a.parent.mkdir(parents=True)
    path_b.parent.mkdir(parents=True)
    path_a.write_text(source, encoding="utf-8")
    path_b.write_text("\n\n\n" + source, encoding="utf-8")

    ns_a: dict[str, object] = {}
    ns_b: dict[str, object] = {}
    exec(compile(path_a.read_text(encoding="utf-8"), str(path_a), "exec"), ns_a)
    exec(compile(path_b.read_text(encoding="utf-8"), str(path_b), "exec"), ns_b)

    assert _code_digest(ns_a["factory"].__code__) == _code_digest(ns_b["factory"].__code__)


def test_callable_contract_handles_defaults_partials_methods_wrappers_and_instances() -> None:
    c_def_a = callable_contract(_fn_with_defaults_a, "fn")
    c_def_b = callable_contract(_fn_with_defaults_b, "fn")
    assert contract_digest(c_def_a) != contract_digest(c_def_b)
    assert "0x" not in json.dumps(c_def_a)

    p1 = functools.partial(_simple_a, 1)
    p2 = functools.partial(_simple_a, 2)
    assert contract_digest(callable_contract(p1, "p")) != contract_digest(
        callable_contract(p2, "p")
    )

    m1 = _OwnerA().run
    m2 = _OwnerB().run
    assert (
        callable_contract(m1, "m")["bound_self_type"]
        != callable_contract(m2, "m")["bound_self_type"]
    )

    w1 = callable_contract(_wrapped_a, "w")
    w2 = callable_contract(_wrapped_b, "w")
    assert w1["wrapped_target"]["code_sha256"] != w2["wrapped_target"]["code_sha256"]

    i1 = callable_contract(_CallableStep(), "step")
    i2 = callable_contract(_OtherCallableStep(), "step")
    assert i1["code_sha256"] != i2["code_sha256"]


def test_generator_contract_works_without_numpy(monkeypatch: pytest.MonkeyPatch) -> None:
    g = torch.Generator()
    g.manual_seed(42)
    with_numpy = generator_contract(g)
    assert with_numpy is not None
    assert "state_sha256" in with_numpy
    assert "state_error" not in with_numpy

    monkeypatch.setitem(sys.modules, "numpy", None)
    without_numpy = generator_contract(g)
    assert without_numpy == with_numpy


def test_code_digest_is_deterministic_across_subprocesses_and_hash_seeds() -> None:
    snippet = (
        "import json, multiprocessing as mp\n"
        "from apdo.distributed.contract import _code_digest, callable_contract, "
        "contract_digest, normalize_contract\n"
        "def factory():\n"
        "    def step(batch):\n"
        "        items = [x for x in batch if x in {1, 'a', (2, 3), None}]\n"
        "        gen = (x for x in items)\n"
        "        fn = lambda v: v\n"
        "        return fn(list(gen))\n"
        "    return step\n"
        "print(json.dumps({\n"
        "    'code': _code_digest(factory.__code__),\n"
        "    'contract': contract_digest(callable_contract(factory, 'training_step_factory')),\n"
        "    'mp_context': normalize_contract(mp.get_context('spawn')),\n"
        "}, sort_keys=True))\n"
    )
    results = []
    for seed in ("1", "42", "987654321"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        completed = subprocess.run(
            [sys.executable, "-c", snippet],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        results.append(json.loads(completed.stdout))

    assert results[0] == results[1] == results[2]
    assert results[0]["mp_context"]["start_method"] == "spawn"


def test_code_digest_is_deterministic_across_spawned_processes() -> None:
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_spawn_contract_worker, args=(queue,)) for _ in range(2)]
    for proc in processes:
        proc.start()
    results = [queue.get(timeout=60) for _ in range(2)]
    for proc in processes:
        proc.join(timeout=30)
    queue.close()
    queue.join_thread()

    assert all(proc.exitcode == 0 for proc in processes)
    assert results[0] == results[1]
    assert results[0]["mp_context"]["start_method"] == "spawn"


def test_trial_spec_rejects_protocol_1_4_and_1_5_peers() -> None:
    assert DISTRIBUTED_PROTOCOL_VERSION == "1.6"
    for legacy in ("1.4", "1.5"):
        with pytest.raises(ValueError, match="protocol mismatch"):
            TrialSpec.from_dict({"protocol_version": legacy})
