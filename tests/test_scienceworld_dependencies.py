from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

MODULE = Path(__file__).parents[1] / "python/memdist/benchmarks/scienceworld/dependencies.py"


def _module():
    spec = importlib.util.spec_from_file_location("scienceworld_dependencies", MODULE)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_resolves_expanded_py4j_wheel_layout(tmp_path, monkeypatch):
    module = _module()
    root = tmp_path / "expanded"
    (root / "py4j").mkdir(parents=True)
    data = root / "py4j-0.10.9.9.data/data/share/py4j"
    data.mkdir(parents=True)
    jar = data / "py4j0.10.9.9.jar"
    jar.write_bytes(b"jar")
    monkeypatch.setattr(module, "_version", lambda: "0.10.9.9")
    assert module.resolve_py4j_jar([root]) == jar.resolve()


def test_configure_py4j_does_not_copy_or_install(monkeypatch, tmp_path):
    module = _module()
    jar = tmp_path / "py4j0.10.9.9.jar"
    jar.write_bytes(b"jar")
    monkeypatch.setattr(module, "resolve_py4j_jar", lambda paths=(): jar)
    gateway = types.ModuleType("py4j.java_gateway")
    gateway.find_jar_path = lambda: ""
    py4j = types.ModuleType("py4j")
    py4j.java_gateway = gateway
    monkeypatch.setitem(sys.modules, "py4j", py4j)
    monkeypatch.setitem(sys.modules, "py4j.java_gateway", gateway)
    module.configure_py4j([tmp_path])
    assert Path(gateway.find_jar_path()) == jar
    assert list(tmp_path.iterdir()) == [jar]


def test_normal_java_gateway_keeps_its_own_jar(monkeypatch, tmp_path):
    module = _module()
    jar = tmp_path / "py4j.jar"
    jar.touch()
    gateway = types.SimpleNamespace(find_jar_path=lambda: str(jar))
    original = gateway.find_jar_path
    monkeypatch.setitem(sys.modules, "py4j", types.SimpleNamespace(java_gateway=gateway))
    assert module.configure_py4j() == jar
    assert gateway.find_jar_path is original
