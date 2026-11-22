"""节点名一致性负例校验（L1）：verify_trace 声明的节点必须与 build.py 的 @trace_node 一致。

背景：verify_trace.py 早期用自造节点名（route/rewrite/verify）却"验证通过"，
说明验证器对错误输入不敏感。本测试把 check_names_against_source 纳入 L1 绿层，
节点名漂移（无论 build.py 改了还是脚本改了）都会让 L1 变红。
"""
import importlib.util
import pathlib

import pytest

pytestmark = pytest.mark.L1

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_verify_trace():
    spec = importlib.util.spec_from_file_location("verify_trace_mod", ROOT / "evaluation" / "verify_trace.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trace_nodes_match_build_source():
    """正例：当前节点清单与 build.py 真实装饰器一致。"""
    mod = _load_verify_trace()
    assert mod.check_names_against_source() is True


def test_check_names_detects_drift(monkeypatch, capsys):
    """负例：篡改 NODES 后必须报 FAIL——验证器自身的严格性测试。"""
    mod = _load_verify_trace()
    original = mod.NODES
    try:
        monkeypatch.setattr(mod, "NODES", ("bogus_node",))
        assert mod.check_names_against_source() is False
        assert "FAIL" in capsys.readouterr().out
    finally:
        monkeypatch.setattr(mod, "NODES", original)
