"""Web 控制台单测：报告序列化 / 用例字段保真 / 临时文件清理 / HTTP 适配器配置。

之前 server.py 全靠手工 E2E，这里把最容易静默出错的部分补齐。
"""
import http.client
import json
import logging
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "agent_eval"))
sys.path.insert(0, str(ROOT / "webui"))

import pytest

import server
from harness import AgentAdapter, AgentRun, BatchRunner
from evalset import EvalCase


class StubAdapter(AgentAdapter):
    def run(self, query, context):
        return AgentRun(query=query, final_output="ok")


# ---------- 报告序列化 ----------

def test_serialize_report_exposes_status_and_skipped():
    c = EvalCase(case_id="c1", query="q", severity="major",
                 judge_criteria=["必须回答完整"])
    r = BatchRunner(StubAdapter()).run_all([c], level="L1")   # 无 judge → 跳过
    d = server.serialize_report(r, True, [], 1.0)
    a = [x for x in d["cases"][0]["assertions"] if x["kind"] == "semantic"][0]
    assert a["skipped"] is True and a["status"] == "skipped"
    assert d["semantic_stats"]["skipped"] == 1


def test_serialize_report_failed_semantic_status():
    from judge import SemanticJudge

    class C:
        def chat(self, system, user):
            return json.dumps({"verdict": "fail", "evidence": ["不达标"]},
                              ensure_ascii=False)

    j = SemanticJudge(client=C(), calibrated=True)
    c = EvalCase(case_id="c1", query="q", severity="major",
                 judge_criteria=["必须回答完整"])
    r = BatchRunner(StubAdapter(), judge=j).run_all([c], level="L1")
    d = server.serialize_report(r, False, [], 1.0)
    a = [x for x in d["cases"][0]["assertions"] if x["kind"] == "semantic"][0]
    assert a["ok"] is False and a["status"] == "failed"


# ---------- 用例 CRUD 字段保真 ----------

def test_save_evalset_keeps_unknown_fields(tmp_path):
    p = tmp_path / "e.json"
    p.write_text("[]", encoding="utf-8")
    case = {"id": "c1", "query": "q", "severity": "major",
            "judge_criteria": ["标准A"], "context_overrides": {"vip": True},
            "persona": "测试用户"}
    server.save_evalset_cases(p, [case])
    saved = json.loads(p.read_text(encoding="utf-8"))[0]
    assert saved["judge_criteria"] == ["标准A"]
    assert saved["context_overrides"] == {"vip": True}
    assert saved["persona"] == "测试用户"


def test_save_evalset_cleans_tmp_on_validation_failure(tmp_path):
    p = tmp_path / "e.json"
    p.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        server.save_evalset_cases(p, [{"id": "x", "query": "q"}])   # 缺 severity
    assert not (tmp_path / "e.json.tmp").exists(), "校验失败不能留临时文件"
    assert json.loads(p.read_text(encoding="utf-8")) == [], "原文件不能被破坏"


def test_validate_case_normalizes_judge_criteria_string():
    c = server._validate_case(
        {"id": "c1", "query": "q", "severity": "major",
         "judge_criteria": "标准一\n\n 标准二 \n"}, [])
    assert c["judge_criteria"] == ["标准一", "标准二"]


def test_validate_case_rejects_duplicate_id():
    with pytest.raises(ValueError, match="已存在"):
        server._validate_case({"id": "c1", "query": "q", "severity": "major"},
                              [{"id": "c1"}])


def test_resolve_evalset_path_rejects_unregistered(tmp_path):
    with pytest.raises(ValueError, match="未注册"):
        server.resolve_evalset_path(str(tmp_path / "evil.json"))


# ---------- 通用 HTTP 适配器 ----------

def test_generic_http_adapter_uses_configured_method():
    cfg = {"url": "http://127.0.0.1:9/x", "method": "PUT",
           "response_mapping": {"final_output": "data.answer"}}
    a = server.GenericHttpAdapter(cfg)
    assert a.method == "PUT"


def test_generic_http_adapter_default_method_post():
    a = server.GenericHttpAdapter({"url": "http://127.0.0.1:9/x"})
    assert a.method == "POST"


def test_generic_http_adapter_failure_becomes_agent_error():
    a = server.GenericHttpAdapter({"url": "http://127.0.0.1:9/x",
                                   "timeout": 1})
    run = a.run("q", {})
    assert run.error and "HTTP 调用失败" in run.error


def _fake_urlopen(payload):
    class Resp:
        def __init__(self, data):
            self._data = json.dumps(data, ensure_ascii=False).encode("utf-8")

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    return lambda req, timeout=None: Resp(payload)


def test_generic_http_adapter_maps_evidence_and_perf(monkeypatch):
    """HTTP 接入必须把工具返回值/成功态/召回/耗时/Token 映射进 AgentRun，
    否则 grounding 断言与 --compare 性能对比全部为空。"""
    payload = {"data": {
        "answer": "已查询到余额 100 元",
        "tool_calls": [
            {"name": "query_balance", "args": {"uid": 1},
             "result": {"balance": 100}, "ok": True},
            {"name": "send_notify", "args": {}, "result": None, "ok": False},
        ],
        "retrieved": ["doc-1", "doc-2"],
        "latency_ms": 123.5,
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
        "model": "demo-v1",
    }}
    monkeypatch.setattr(server.urllib.request, "urlopen", _fake_urlopen(payload))
    cfg = {"url": "http://127.0.0.1:9/x", "response_mapping": {
        "final_output": "data.answer",
        "tool_calls": "data.tool_calls",
        "versions": {"model": "data.model"},
        "retrieved": "data.retrieved",
        "latency_ms": "data.latency_ms",
        "token_usage": {"prompt": "data.usage.prompt_tokens",
                        "completion": "data.usage.completion_tokens",
                        "total": "data.usage.total_tokens"},
    }}
    run = server.GenericHttpAdapter(cfg).run("q", {})
    assert run.final_output == "已查询到余额 100 元"
    assert len(run.tool_calls) == 2
    assert run.tool_calls[0].result == {"balance": 100}
    assert run.tool_calls[0].ok is True
    assert run.tool_calls[1].ok is False
    assert run.retrieved == ["doc-1", "doc-2"]
    assert run.latency_ms == 123.5
    assert run.token_usage == {"prompt": 11, "completion": 7, "total": 18}
    assert run.versions["model"] == "demo-v1"


def test_generic_http_adapter_aligned_lists_and_latency_fallback(monkeypatch):
    """响应级 tool_results / tool_oks 按位置补齐；未上报耗时用客户端实测兜底。"""
    payload = {"answer": "ok", "calls": [{"name": "t1"}],
               "results": ["R1"], "oks": [False], "usage": {"total": 5}}
    monkeypatch.setattr(server.urllib.request, "urlopen", _fake_urlopen(payload))
    cfg = {"url": "http://127.0.0.1:9/x", "response_mapping": {
        "final_output": "answer", "tool_calls": "calls",
        "tool_results": "results", "tool_oks": "oks",
        "token_usage": "usage",
    }}
    run = server.GenericHttpAdapter(cfg).run("q", {})
    assert run.tool_calls[0].result == "R1" and run.tool_calls[0].ok is False
    assert run.latency_ms is not None and run.latency_ms >= 0
    assert run.token_usage == {"total": 5}


def test_parse_run_body_repeat_default_and_validation():
    base = {"evalset": "demo", "adapter": "demo"}
    assert server.parse_run_body(base)["repeat"] == 3
    assert server.parse_run_body({**base, "repeat": 1})["repeat"] == 1
    for bad in (0, 11, True, "3", 1.5):
        with pytest.raises(ValueError, match="repeat"):
            server.parse_run_body({**base, "repeat": bad})


def test_endpoint_run_honors_repeat(live_server, tmp_path, monkeypatch):
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)
    status, _, payload, _ = _http(
        httpd, "POST", "/api/run", token=token,
        body={"evalset": "demo", "adapter": "demo", "repeat": 1})
    assert status == 200 and payload["fingerprint"]["repeat"] == 1
    assert payload["cases"] and all(c["total_runs"] == 1 for c in payload["cases"])


def test_build_custom_adapter_rejects_empty_file():
    with pytest.raises(ValueError, match=r"\.py"):
        server.build_custom_adapter({"adapter_type": "python", "python": {"file": ""}})


def test_build_custom_adapter_rejects_non_py(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.py"):
        server.build_custom_adapter({"adapter_type": "python",
                                     "python": {"file": str(f)}})


# ---------- 覆盖账本公共接口 ----------

def test_ledger_units_is_public_readonly_view():
    from coverage import CoverageLedger
    from models import CoverageUnit, NotCoveredReason
    led = CoverageLedger()
    led.add(CoverageUnit(unit_id="U1", description="d", business_line="b",
                         not_covered_reason=NotCoveredReason.PENDING_DATA))
    units = led.units()
    assert len(units) == 1 and units[0].unit_id == "U1"
    units.clear()
    assert len(led.units()) == 1, "units() 返回副本，外部改不动账本"


# ---------- demo 并发竞态修复（ThreadingHTTPServer 下全局可变状态） ----------

def test_build_adapter_does_not_touch_globals():
    """构建红/绿两种 adapter 都不再改 agent.BUGS / NOTIFY_LOG 全局。"""
    import agent as demo_agent
    before_bugs = dict(demo_agent.BUGS)
    before_log_len = len(demo_agent.NOTIFY_LOG)
    server.build_adapter("demo", fixed=True)
    server.build_adapter("demo", fixed=False)
    assert demo_agent.BUGS == before_bugs
    assert len(demo_agent.NOTIFY_LOG) == before_log_len


def test_scoped_adapters_isolated_in_concurrent_batches():
    """红绿两个批次并发跑：BUGS 开关互不可见，结果各自稳定（回归竞态）。"""
    from concurrent.futures import ThreadPoolExecutor
    from evalset import load_evalset

    cases = load_evalset(str(server.DEMO_DIR / "evalset.json"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        red = pool.submit(lambda: server.BatchRunner(
            server.build_adapter("demo", fixed=False)).run_all(cases))
        green = pool.submit(lambda: server.BatchRunner(
            server.build_adapter("demo", fixed=True)).run_all(cases))
        red_r, green_r = red.result(), green.result()
    # 带缺陷批次保持拦截（成功率显著低于修复批次），且互不串扰
    assert green_r.success_rate == 1.0
    assert red_r.success_rate < green_r.success_rate


def test_demo_health_returns_true():
    """进程内 demo 探活恒绿（此前 .health() 直接 AttributeError）。"""
    assert server.build_adapter("demo", fixed=True).health() is True


# ---------- 数据飞轮增量：报告指纹 / 失败回流 / 数据集 ----------

def test_serialize_report_exposes_fingerprint_and_perf():
    from harness import ToolCallRecord
    class PerfAdapter(server.AgentAdapter):
        def run(self, query, context):
            return server.AgentRun(query=query, final_output="ok",
                                   latency_ms=100.0,
                                   token_usage={"total": 20},
                                   tool_calls=[ToolCallRecord("t", result="V1")])
    c = EvalCase(case_id="c1", query="q", severity="major", dataset="smoke")
    r = BatchRunner(PerfAdapter()).run_all([c], dataset="smoke", env="staging")
    d = server.serialize_report(r, True, [], 1.0)
    assert d["fingerprint"]["env"] == "staging"
    assert d["fingerprint"]["dataset"] == "smoke" and d["fingerprint"]["run_id"]
    assert d["perf"]["total_tokens"] == 20
    assert d["cases"][0]["tool_results"] == ["V1"]
    assert d["cases"][0]["dataset"] == "smoke"


def test_serialize_failures_are_candidates_not_answers():
    class BadAdapter(server.AgentAdapter):
        def run(self, query, context):
            return server.AgentRun(query=query, final_output="错误答案")
    c = EvalCase(case_id="c1", query="q", severity="blocker",
                 response_contains=["正确"])
    r = BatchRunner(BadAdapter()).run_all([c])
    from harness import collect_failures
    f = collect_failures(r)[0]
    assert f["suggested_case"]["id"] == "REG-c1"
    # 实际输出只进 actual（证据），绝不能变成新用例的 response_contains
    assert "错误答案" not in json.dumps(f["suggested_case"], ensure_ascii=False)


def test_safe_datasets_handles_bad_path():
    assert server._safe_datasets("/definitely/not/here.json") == {}


def test_promote_endpoint_rejects_unregistered_path(tmp_path):
    """回灌端点走评估集路径白名单，任意文件写入被拒绝。"""
    import harness
    fake = tmp_path / "f.json"
    src = tmp_path / "e.json"
    src.write_text("[]", encoding="utf-8")
    fake.write_text(json.dumps([{"case_id": "x", "suggested_case": {
        "id": "REG-x", "query": "q", "severity": "major",
        "response_contains": ["x"]}}], ensure_ascii=False),
        encoding="utf-8")
    with pytest.raises(ValueError, match="未注册"):
        server.resolve_evalset_path(str(src))
    # 直接调库函数仍可用（CLI 走这条），端点层才做白名单
    out, n = harness.promote_failures(fake, src)
    assert n == 1 and out.name == "e.promoted.json"


def test_validate_case_keeps_flywheel_fields():
    """用例编辑表单不能静默丢掉 dataset / 证据接地字段（历史上出过这个 bug）。"""
    c = server._validate_case({
        "id": "c1", "query": "q", "severity": "major",
        "dataset": "baseline",
        "tool_result_used": [{"tool": "t", "min_values": 1}],
        "output_grounded_in": {"min_values": 2},
    }, [])
    assert c["dataset"] == "baseline"
    assert c["tool_result_used"] == [{"tool": "t", "min_values": 1}]
    assert c["output_grounded_in"] == {"min_values": 2}


def test_serialize_report_exposes_undetermined():
    """报告序列化必须暴露 undetermined 口径，且保留全部旧键。"""
    c = EvalCase(case_id="b1", query="q", severity="blocker",
                 judge_criteria=["须回答完整"])
    r = BatchRunner(StubAdapter()).run_all([c], level="L1")   # 无 judge → 全 skipped
    d = server.serialize_report(r, True, [], 1.0)
    for key in ("total", "passed", "success_rate", "blockers_failed",
                "fingerprint", "perf", "semantic_stats", "cases"):
        assert key in d
    assert d["undetermined"] == 1 and d["undetermined_total"] == 1
    assert d["determined_total"] == 0
    assert d["undetermined_cases"] == ["b1"]
    assert d["blockers_undetermined"] == ["b1"]
    assert d["cases"][0]["case_status"] == "undetermined"


def test_demo_evalset_label_count():
    """注册表标签里的用例数必须与实际 evalset.json 一致。"""
    assert "9 条" in server.EVALSETS["demo"]["label"]


# ========== 第二批整改：HTTP 端点级安全负向测试 ==========
# 起一个临时端口的真实 ThreadingHTTPServer，走完整 do_* / _guard 链路。
# 端口由 OS 分配（port=0），与并行任务的 pytest 互不占用。

@pytest.fixture(scope="module")
def live_server():
    token = "webui-test-session-token"
    old = server._STARTUP_TOKEN
    server._STARTUP_TOKEN = token
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield httpd, token
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=3)
        server._STARTUP_TOKEN = old


def _http(httpd, method, path, *, body=None, token=None,
          extra_headers=None, raw_body=None):
    """返回 (status, lowercased headers, parsed json or None, raw bytes)。"""
    if raw_body is None and body is not None:
        raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = dict(extra_headers or {})
    if raw_body is not None:
        headers.setdefault("Content-Type", "application/json")
    if token:
        headers[server.TOKEN_HEADER] = token
    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1],
                                      timeout=10)
    try:
        conn.request(method, path, body=raw_body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        status = resp.status
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
    finally:
        conn.close()
    try:
        payload = json.loads(data.decode("utf-8"))
    except Exception:                                     # noqa: BLE001
        payload = None
    return status, hdrs, payload, data


def _redirect_runtime(monkeypatch, tmp_path):
    """把跑批的运行时落盘重定向到 pytest 临时目录，不污染仓库工作区。"""
    monkeypatch.setattr(server, "SNAPSHOTS_DIR", tmp_path / "snapshots")
    monkeypatch.setattr(server, "FAILURES_FILE", tmp_path / "failures.json")
    monkeypatch.setattr(server, "EVALSETS_DIR", tmp_path / "evalsets")


def test_endpoint_rejects_missing_or_wrong_token(live_server):
    """未授权：所有 /api/*（含 GET）与非 GET 都要求 Token。"""
    httpd, token = live_server
    status, hdrs, payload, _ = _http(
        httpd, "POST", "/api/run", body={"evalset": "demo", "adapter": "demo"})
    assert status == 401 and "Token" in payload["error"]
    assert hdrs.get("x-request-id"), "错误响应也要带 request_id"
    assert hdrs.get("x-content-type-options") == "nosniff"

    status, _, _, _ = _http(httpd, "GET", "/api/projects")
    assert status == 401, "GET /api/projects 不能无认证泄露项目配置"
    status, _, _, _ = _http(httpd, "POST", "/api/cases", body={"path": "x"},
                            extra_headers={server.TOKEN_HEADER: "wrong"})
    assert status == 401
    # 正确 Token 的合法本地示例仍可用
    status, _, payload, _ = _http(httpd, "GET", "/api/meta", token=token)
    assert status == 200 and "demo" in payload["evalsets"]


def test_endpoint_rejects_cross_origin(live_server):
    """跨源简单请求：Origin 不在 127.0.0.1/localhost + 实际端口白名单内一律拒绝。"""
    httpd, token = live_server
    port = httpd.server_address[1]
    for origin in ("http://evil.example", "null", f"http://127.0.0.1:{port + 1}",
                   "https://127.0.0.1"):
        status, _, payload, _ = _http(
            httpd, "POST", "/api/run", body={"evalset": "demo", "adapter": "demo"},
            token=token, extra_headers={"Origin": origin})
        assert status == 403 and "跨源" in payload["error"]
    status, _, _, _ = _http(httpd, "GET", "/api/meta", token=token,
                            extra_headers={"Origin": f"http://127.0.0.1:{port}"})
    assert status == 200, "同源 Origin 必须放行"


def test_endpoint_rejects_foreign_host(live_server):
    """Host 头白名单：DNS rebinding / 伪造 Host 一律拒绝。"""
    httpd, token = live_server
    for host in ("evil.example", "127.0.0.1:1", "localhost:9999"):
        status, _, _, _ = _http(httpd, "GET", "/api/meta", token=token,
                                extra_headers={"Host": host})
        assert status == 403


def test_endpoint_requires_json_content_type(live_server):
    """非 JSON Content-Type（表单/简单请求）必须拒绝。"""
    httpd, token = live_server
    for ctype in ("application/x-www-form-urlencoded", "text/plain", "multipart/form-data"):
        status, _, payload, _ = _http(
            httpd, "POST", "/api/cases", raw_body=b"path=/tmp/evil",
            token=token, extra_headers={"Content-Type": ctype})
        assert status == 415 and "application/json" in payload["error"]


def test_endpoint_rejects_oversize_body(live_server):
    """请求体超过 1MB 上限，读取前即拒绝（413）。"""
    httpd, token = live_server
    big = b"x" * (server.MAX_BODY_BYTES + 1)
    status, _, payload, _ = _http(httpd, "POST", "/api/run", raw_body=big,
                                  token=token,
                                  extra_headers={"Content-Type": "application/json"})
    assert status == 413 and "1" in payload["error"]


def test_endpoint_rejects_unknown_and_unregistered_paths(live_server, tmp_path):
    """未注册路径：任意评估集文件读写与不存在的端点都拒绝。"""
    httpd, token = live_server
    evil = str(tmp_path / "evil.json")
    status, _, payload, _ = _http(httpd, "GET", "/api/cases?path=" + quote(evil),
                                  token=token)
    assert status == 400 and "未注册" in payload["error"]
    status, _, payload, _ = _http(httpd, "POST", "/api/cases", token=token,
                                  body={"path": evil, "case": {}})
    assert status == 400 and "未注册" in payload["error"]
    assert not (tmp_path / "evil.json").exists(), "未注册路径不能被写入"
    status, _, _, _ = _http(httpd, "POST", "/api/nope", body={}, token=token)
    assert status == 404


def test_endpoint_rejects_arbitrary_py_adapter_path(live_server, tmp_path, monkeypatch):
    """任意目录的 .py 适配器：函数级 + 端点级都被专用目录白名单拒绝。"""
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)
    evil = tmp_path / "evil.py"
    evil.write_text("from harness import AgentAdapter\n", encoding="utf-8")
    cfg = {"adapter_type": "python", "python": {"file": str(evil), "class_name": "Evil"}}
    with pytest.raises(ValueError, match="不在允许目录内"):
        server.build_custom_adapter(cfg)
    status, _, payload, _ = _http(
        httpd, "POST", "/api/projects", token=token,
        body={"name": "evilproj", "adapter_type": "python",
              "python": {"file": str(evil), "class_name": "Evil"}, "evalset": ""})
    assert status == 400 and ("不在允许目录内" in payload["error"])


def test_python_adapter_only_loads_from_dedicated_dir(tmp_path, monkeypatch):
    """专用目录内的合法本地适配器仍可用，目录外的 .py 一律拒绝。"""
    d = tmp_path / "adapters"
    d.mkdir()
    good = d / "good_adapter.py"
    good.write_text(
        "from harness import AgentAdapter, AgentRun\n"
        "class Good(AgentAdapter):\n"
        "    def run(self, query, context):\n"
        "        return AgentRun(query=query, final_output='ok')\n",
        encoding="utf-8")
    monkeypatch.setattr(server, "ADAPTERS_DIR", d)
    a = server.build_custom_adapter(
        {"name": "good", "adapter_type": "python",
         "python": {"file": str(good), "class_name": "Good"}})
    assert isinstance(a, server.AgentAdapter)
    outside = tmp_path / "outside.py"
    outside.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="不在允许目录内"):
        server.build_custom_adapter(
            {"adapter_type": "python",
             "python": {"file": str(outside), "class_name": "X"}})


@pytest.mark.parametrize("baseline", [1.5, -0.1, 2, float("nan"), float("inf"),
                                      "NaN", "abc", None, True])
def test_endpoint_rejects_invalid_baseline(live_server, baseline, tmp_path, monkeypatch):
    """baseline 越界 / NaN / Inf / 布尔 / 非数一律 400，不能拿来关门禁。"""
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)
    status, _, payload, _ = _http(
        httpd, "POST", "/api/run", token=token,
        body={"evalset": "demo", "adapter": "demo", "baseline": baseline})
    assert status == 400 and "baseline" in payload["error"]


def test_endpoint_rejects_force_uncalibrated_in_ci(live_server, tmp_path, monkeypatch):
    """EVAL_ENV 非 local/demo 时，force_uncalibrated / no-strict-review 必须拒绝。"""
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)
    monkeypatch.setenv("EVAL_ENV", "ci")
    for key in ("force_uncalibrated", "no_strict_review"):
        status, _, payload, _ = _http(
            httpd, "POST", "/api/run", token=token,
            body={"evalset": "demo", "adapter": "demo", "baseline": 1.0, key: True})
        assert status == 400 and "危险开关" in payload["error"]
    # 本地/演示环境放行，且零漏审门禁由服务端策略强制开启（拒绝不了客户端关）
    monkeypatch.delenv("EVAL_ENV", raising=False)
    monkeypatch.delenv("EVAL_MODEL_URL", raising=False)
    monkeypatch.delenv("EVAL_MODEL_NAME", raising=False)
    monkeypatch.delenv("EVAL_MODEL_KEY", raising=False)
    status, _, payload, _ = _http(
        httpd, "POST", "/api/run", token=token,
        body={"evalset": "demo", "adapter": "demo", "fixed": True,
              "baseline": 1.0, "level": "L1", "no_strict_review": True})
    assert status == 200
    assert any("零漏审" in r for r in payload["gate_reasons"]), \
        "服务端策略必须保持 strict_review=True"


def test_endpoint_rejects_client_supplied_review_metrics(live_server, tmp_path, monkeypatch):
    """review_history 只收原始历史数组；客户端直接塞汇总指标一律拒绝。"""
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)
    status, _, payload, _ = _http(
        httpd, "POST", "/api/run", token=token,
        body={"evalset": "demo", "adapter": "demo",
              "review_history": {"total_cycles": 9, "final_action": "resolved"}})
    assert status == 400 and "汇总指标" in payload["error"]


def test_endpoint_review_feedback_finding_id_must_be_in_report(live_server, tmp_path,
                                                              monkeypatch):
    """review_feedback 的 finding_id 必须属于本次报告（finding_fingerprint 口径）。"""
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)
    forged = {"case_id": "CS-001", "finding_id": "deadbeefdeadbeef",
              "ground_truth": "true_positive", "disposition": "fixed",
              "layer": "component"}
    status, _, payload, _ = _http(
        httpd, "POST", "/api/run", token=token,
        body={"evalset": "demo", "adapter": "demo", "fixed": True,
              "baseline": 1.0, "review_feedback": [forged]})
    assert status == 400 and "不属于本次报告" in payload["error"]


def test_get_projects_redacts_headers(live_server, monkeypatch):
    """GET /api/projects 返回时 headers 值必须脱敏，URL query 也要去掉。"""
    httpd, token = live_server
    secret = "sk-super-secret-do-not-leak"
    monkeypatch.setattr(server, "load_projects", lambda: [{
        "name": "x", "adapter_type": "http", "cases": 0,
        "http": {"url": "http://127.0.0.1:9000/chat?key=" + secret,
                 "headers": {"Authorization": "Bearer " + secret, "X-Trace": "t"},
                 "body_template": {"question": "{query}", "api_key": secret}}}])
    status, _, payload, data = _http(httpd, "GET", "/api/projects", token=token)
    assert status == 200
    assert secret.encode() not in data and b"Bearer" not in data
    assert payload["projects"][0]["http"]["headers"]["Authorization"] == "***"
    assert payload["projects"][0]["http"]["headers_redacted"] is True
    assert payload["projects"][0]["http"]["body_template"]["api_key"] == "***"
    assert "?" not in payload["projects"][0]["http"]["url"]


def test_root_page_has_csp_and_no_inline_handlers(live_server):
    """主页面带 CSP nonce / 安全头，且没有任何内联事件拼接。"""
    httpd, _ = live_server
    status, hdrs, _, data = _http(httpd, "GET", "/")
    assert status == 200
    csp = hdrs.get("content-security-policy", "")
    assert "script-src" in csp and "nonce-" in csp and "frame-ancestors" in csp
    assert b"__CSP_NONCE__" not in data, "nonce 占位符必须被服务端替换"
    assert b"onclick" not in data and b"onchange=" not in data
    assert b"javascript:" not in data
    assert hdrs.get("x-frame-options") == "DENY"
    assert hdrs.get("x-content-type-options") == "nosniff"


def test_run_demo_still_works_with_token(live_server, tmp_path, monkeypatch):
    """合法本地示例（demo 评估集 + 进程内适配器）在新安全策略下仍可用。"""
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)
    status, hdrs, payload, _ = _http(
        httpd, "POST", "/api/run", token=token,
        body={"evalset": "demo", "adapter": "demo", "fixed": True,
              "baseline": 1.0, "level": "L0", "export_failures": False})
    assert status == 200 and len(payload["cases"]) == 10
    assert hdrs.get("x-request-id")
    assert (tmp_path / "snapshots" / "demo.jsonl").exists()


def test_snapshot_failure_is_logged_and_reported(live_server, tmp_path, monkeypatch,
                                                 caplog):
    """快照写入失败不能静默吞掉：logging + 响应里标注。"""
    httpd, token = live_server
    _redirect_runtime(monkeypatch, tmp_path)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(server, "write_snapshots", boom)
    with caplog.at_level(logging.ERROR, logger="agent_eval.webui"):
        status, _, payload, _ = _http(
            httpd, "POST", "/api/run", token=token,
            body={"evalset": "demo", "adapter": "demo", "fixed": True,
                  "baseline": 1.0, "level": "L0"})
    assert status == 200
    assert "disk full" in payload["snapshot_error"]
    assert payload["warnings"] and any("disk full" in w for w in payload["warnings"])
    assert any("快照写入失败" in r.getMessage() for r in caplog.records)


def test_promote_rejects_arbitrary_failures_path(live_server, tmp_path):
    """failures_path 只能落在控制台目录内。"""
    httpd, token = live_server
    evil = tmp_path / "f.json"
    evil.write_text("[]", encoding="utf-8")
    status, _, payload, _ = _http(
        httpd, "POST", "/api/failures/promote", token=token,
        body={"path": server.EVALSETS["demo"]["path"],
              "failures_path": str(evil)})
    assert status == 400 and "failures_path" in payload["error"]


# ---------- 函数级：参数校验 / 白名单 / 原子写 ----------

@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1,
                                   2, "oops", None, True, []])
def test_parse_baseline_rejects_bad_values(value):
    with pytest.raises(ValueError, match="baseline"):
        server.parse_baseline(value)


@pytest.mark.parametrize("value, expected", [(0, 0.0), (1, 1.0), (0.5, 0.5),
                                             ("0.25", 0.25)])
def test_parse_baseline_accepts_valid(value, expected):
    assert server.parse_baseline(value) == expected


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://127.0.0.1/x",
                                 "http://example.com/x", "http://10.0.0.5/x",
                                 "http://169.254.169.254/latest/meta-data/",
                                 "http://user:pw@127.0.0.1:9000/x", ""])
def test_validate_http_target_rejects_untrusted(url):
    with pytest.raises(ValueError):
        server.validate_http_target(url)


def test_validate_http_target_allows_local():
    assert server.validate_http_target("http://127.0.0.1:9000/api/chat") \
        .startswith("http://127.0.0.1")
    assert server.validate_http_target("http://localhost:9000/health")


def test_normalize_review_history_rejects_client_metrics():
    with pytest.raises(ValueError, match="汇总指标"):
        server.normalize_review_history({"total_cycles": 3, "final_action": "resolved"})
    with pytest.raises(ValueError, match="汇总指标"):
        server.normalize_review_history([{"cycles": []}])
    out = server.normalize_review_history([])
    assert out["total_cycles"] == 0 and out["final_action"] == "not_started"


def test_validate_feedback_against_report_uses_finding_fingerprint():
    from convergence import finding_fingerprint
    c = EvalCase(case_id="c1", query="q", severity="major",
                 judge_criteria=["必须回答完整"])
    r = BatchRunner(StubAdapter()).run_all([c], level="L1")
    fp = finding_fingerprint("c1", r.outcomes[0].assertions[0])
    good = [{"case_id": "c1", "finding_id": fp, "ground_truth": "true_positive",
             "disposition": "fixed", "layer": "component"}]
    assert len(server.validate_feedback_against_report(
        server.validate_feedback(good), r)) == 1
    with pytest.raises(ValueError, match="不属于本次报告"):
        server.validate_feedback_against_report(
            server.validate_feedback([dict(good[0], finding_id="forged")]), r)


def test_save_evalset_uses_unique_tmp_and_replace(tmp_path):
    p = tmp_path / "e.json"
    p.write_text("[]", encoding="utf-8")
    server.save_evalset_cases(p, [{"id": "c1", "query": "q", "severity": "major",
                                   "response_contains": ["ok"]}])
    assert json.loads(p.read_text(encoding="utf-8"))[0]["id"] == "c1"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["e.json"], \
        "不能残留固定 .json.tmp 或唯一临时文件"


def test_concurrent_saves_leave_valid_json(tmp_path):
    """进程内锁 + os.replace：并发写不会互相踩掉半成品。"""
    from concurrent.futures import ThreadPoolExecutor
    p = tmp_path / "e.json"
    p.write_text("[]", encoding="utf-8")

    def write(i):
        server.save_evalset_cases(p, [{"id": f"c{i}", "query": "q",
                                       "severity": "major",
                                       "response_contains": ["ok"]}])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(write, range(12)))
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data) == 1 and data[0]["id"].startswith("c")
    assert not [x for x in tmp_path.iterdir() if x.suffix == ".tmp"]


def test_save_projects_is_atomic(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "PROJECTS_FILE", tmp_path / "projects.json")
    server.save_projects([{"name": "a"}])
    assert json.loads((tmp_path / "projects.json").read_text(encoding="utf-8")) \
        == [{"name": "a"}]
    assert not [x for x in tmp_path.iterdir() if x.suffix == ".tmp"]
