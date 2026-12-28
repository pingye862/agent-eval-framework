"""agent_eval 本地控制台后端（第二批 WebUI / 工程边界整改）。

零依赖：只用 Python 标准库（http.server + 框架本身）。
启动：python3 webui/server.py   →  http://127.0.0.1:8900

启动日志会打印一次性会话 Token。所有 /api/* 请求（含 GET）与非 GET 请求
都必须在请求头里带 ``X-Agent-Eval-Token: <token>``；前端首次打开页面时把
Token 粘贴到顶部输入框（存 sessionStorage），之后 api() 自动附加。

安全边界：
- Host / Origin 白名单（只认 127.0.0.1 / localhost + 实际监听端口），
  Content-Type: application/json 强制，请求体 ≤ 1MB，拒绝 chunked。
- Python 适配器只能放在 webui/adapters/ 专用目录，resolve + is_relative_to
  校验；不再按请求把任意目录 sys.path.insert。
- 评估集 / failures_path / signoffs_path 限定在允许根目录内；HTTP 目标
  限定 http(s) 协议 + 回环白名单（其他主机须显式配置白名单环境变量）。
- baseline 必须是 0~1 的有限数；生产/CI（EVAL_ENV 非 local/demo）拒绝
  force_uncalibrated / no-strict-review 类危险开关，零漏审门禁恒开启。
- review_feedback / review_history 复用 CLI 校验与归一化逻辑，拒绝客户端
  直接提供汇总指标；feedback 的 finding_id 必须属于本次报告。
- 文件写入走进程内锁 + 唯一临时文件 + os.replace；快照失败记 logging
  并在响应里标注；全链路带 request_id 与安全响应头 / CSP。

API：
    GET  /                     前端页面（注入 CSP nonce）
    GET  /api/meta             评估集与适配器清单
    GET  /api/health?adapter=  检测某适配器是否在线
    GET  /api/projects         项目清单（headers 脱敏）
    GET  /api/cases?path=      读评估集全部用例（path 必须已注册）
    POST /api/run              跑批
    POST /api/cases            新增用例
    PUT  /api/cases            更新用例
    DELETE /api/cases?path=&id= 删除用例
    POST /api/failures/promote  失败样本回灌
    POST /api/coverage         生成覆盖账本 HTML 报告
    POST /api/projects         注册自定义项目
    DELETE /api/projects?name= 删除项目
"""
from __future__ import annotations

import copy
import hmac
import importlib.util
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

BASE = Path(__file__).resolve().parent.parent          # 仓库根目录
AGENT_EVAL = BASE / "agent_eval"
DEMO_DIR = AGENT_EVAL / "examples" / "demo_project"
WEBUI_DIR = Path(__file__).resolve().parent
PROJECTS_FILE = WEBUI_DIR / "projects.json"            # 手动添加的项目注册表
EVALSETS_DIR = WEBUI_DIR / "evalsets"                  # 新建空评估集专用目录
ADAPTERS_DIR = WEBUI_DIR / "adapters"                  # Python 适配器专用目录
SNAPSHOTS_DIR = WEBUI_DIR / "snapshots"
FAILURES_FILE = WEBUI_DIR / "failures.json"

# 允许读写评估集的根目录。所有路径都先 resolve() 再 is_relative_to() 校验，
# 符号链接 / ".." 绕过在这里统一挡掉。DEMO_DIR / examples 保留给合法本地示例。
EVALSET_ROOTS = tuple(p.resolve() for p in (
    WEBUI_DIR, DEMO_DIR, AGENT_EVAL / "examples",
))

sys.path.insert(0, str(AGENT_EVAL))
sys.path.insert(1, str(DEMO_DIR))
# 只允许把「固定专用目录」一次性加入 sys.path，供专用目录里的适配器互相 import；
# 严禁按请求把任意目录 insert 进来（见 build_custom_adapter）。
_ADAPTER_DIR_STR = str(ADAPTERS_DIR.resolve())
if _ADAPTER_DIR_STR not in sys.path:
    sys.path.insert(0, _ADAPTER_DIR_STR)

from evalset import (load_evalset, dataset_counts, tier_counts,  # noqa: E402
                     VALID_TIERS)
from harness import (BatchRunner, gate_decision, write_snapshots,   # noqa: E402
                     AgentAdapter, AgentRun, ToolCallRecord, default_tier_policy,
                     report_to_dict, collect_failures, export_failures,
                     promote_failures)
from judge import load_judge_from_env                # noqa: E402
from report import build_ledger, render_coverage_html  # noqa: E402
from review import (build_review_queue, load_signoffs, review_stats)  # noqa: E402
from convergence import (finding_fingerprint, summarize_review_history,  # noqa: E402
                         ReviewPolicy)
from reviewer_metrics import validate_feedback      # noqa: E402


# ---------- 日志 / 会话 Token / 安全常量 ----------

log = logging.getLogger("agent_eval.webui")

# 启动时生成的一次性随机 Token；AGENT_EVAL_WEBUI_TOKEN 可显式指定（便于自动化）。
_STARTUP_TOKEN = secrets.token_urlsafe(24)
TOKEN_HEADER = "X-Agent-Eval-Token"
MAX_BODY_BYTES = 1024 * 1024          # 1MB
LOCAL_HOSTNAMES = {"127.0.0.1", "localhost", "::1"}
SAFE_ENVS = {"", "local", "demo"}     # EVAL_ENV 不在此集合即视为 CI / 生产
DANGEROUS_SWITCHES = ("force_uncalibrated", "no_strict_review", "no_strict")
SUMMARY_METRIC_KEYS = {"total_cycles", "final_action", "cycles", "policy",
                       "new_findings", "repeated_findings", "reviewer_metrics",
                       "precision", "false_negative_rate", "duplicate_reports"}
_SENSITIVE_KEY_PARTS = ("token", "key", "secret", "password", "auth", "credential")
_FILE_LOCK = threading.RLock()        # 进程内锁：保护所有落盘 + harness 固定 tmp

_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
}


def current_token() -> str:
    return os.environ.get("AGENT_EVAL_WEBUI_TOKEN") or _STARTUP_TOKEN


def dangerous_switches_allowed() -> bool:
    """服务端策略：EVAL_ENV 非 local/demo（CI/生产）时危险开关一律拒绝。"""
    return (os.environ.get("EVAL_ENV") or "").strip().lower() in SAFE_ENVS


def _ensure_dir(d: Path) -> None:
    # 本机定制版 Python 的 os.mkdir 在目录已存在时也可能抛 FileExistsError，
    # exist_ok=True 兜不住，必须先判断再建。
    if not d.is_dir():
        try:
            d.mkdir(parents=True)
        except FileExistsError:
            pass


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"无法加载适配器模块: {path}（请确认是有效的 .py 文件）")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# demo 被测对象：agent.py 是进程内单例，adapter 层不再经 _load_module 加载
# （DemoScopedAdapter 直接调 run_agent，缺陷开关走 context 注入）
import agent as demo_agent  # noqa: E402  (来自 DEMO_DIR)


class DemoScopedAdapter(AgentAdapter):
    """demo 专用：缺陷开关与副作用日志随 context 注入，不动模块全局。

    ThreadingHTTPServer 下并发 /api/run（红绿两种模式）或 /api/health
    探活与正在跑的批次互不干扰；多轮用例共享同一份 notify_log。
    """

    def __init__(self, fixed: bool) -> None:
        self.bugs = {k: (not fixed) for k in demo_agent.BUGS}

    def run(self, query: str, context: dict) -> AgentRun:
        ctx = dict(context or {})
        ctx.setdefault("bugs", self.bugs)
        ctx.setdefault("notify_log", [])
        return demo_agent.run_agent(query, ctx)

    def health(self) -> bool:
        return True      # 进程内离线 mock，探活恒绿


# ---------- 注册表 ----------

EVALSETS = {
    "demo": {
        "label": "数码导购示例（9 条，含缺陷开关）",
        "path": str(DEMO_DIR / "evalset.json"),
        "adapters": ["demo"],
    },
}

ADAPTERS = {
    "demo": {"label": "示例 Agent（进程内，离线）"},
}


def build_adapter(kind: str, fixed: bool):
    if kind == "demo":
        return DemoScopedAdapter(fixed=fixed)
    if kind.startswith("c:"):
        name = kind[2:]
        for p in load_projects():
            if p["name"] == name:
                return build_custom_adapter(p)
        raise ValueError(f"自定义项目不存在: {name}")
    raise ValueError(f"未知适配器: {kind}")


# ---------- 路径 / 目标白名单 ----------

def _resolve_within(raw, roots, *, must_exist: bool = False,
                    suffix: str | None = None, label: str = "路径") -> Path:
    """resolve() 后必须落在 roots 之一内；防 '..' / 符号链接 / 绝对路径越界。"""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label}不能为空")
    try:
        p = Path(raw).resolve()
    except (OSError, RuntimeError) as e:
        raise ValueError(f"{label}无法解析: {e}") from e
    if not any(p.is_relative_to(r) for r in roots):
        raise ValueError(f"{label}不在允许目录内（仅允许: "
                         f"{', '.join(str(r) for r in roots)}）")
    if suffix and p.suffix != suffix:
        raise ValueError(f"{label}必须是 {suffix} 文件: {p.name}")
    if must_exist and not p.is_file():
        raise ValueError(f"{label}文件不存在: {p}")
    return p


def validate_http_target(url: str) -> str:
    """HTTP 目标白名单：只认 http/https + 回环主机（其余须显式白名单）。

    默认拒绝公网、私网非回环、链路本地 / 云元数据地址（169.254.169.254）、
    保留地址与 userinfo，避免 SSRF。合法本地示例 http://127.0.0.1:9000 可用；
    确需访问其他主机时由运维显式设置 AGENT_EVAL_HTTP_HOST_ALLOWLIST。
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("HTTP 目标 URL 不能为空")
    u = url.strip()
    p = urlparse(u)
    if p.scheme not in ("http", "https"):
        raise ValueError("HTTP 目标只允许 http / https 协议")
    if p.username or p.password:
        raise ValueError("HTTP 目标不允许在 URL 里携带用户名/密码")
    host = (p.hostname or "").lower().strip("[]")
    if not host:
        raise ValueError("HTTP 目标缺少主机名")
    allowed = set(LOCAL_HOSTNAMES)
    for item in (os.environ.get("AGENT_EVAL_HTTP_HOST_ALLOWLIST") or "").split(","):
        item = item.strip().lower().strip("[]")
        if item:
            allowed.add(item)
    if host not in allowed:
        raise ValueError(f"HTTP 目标主机未在白名单内: {host}（仅允许回环地址；"
                         "其他主机需显式配置 AGENT_EVAL_HTTP_HOST_ALLOWLIST）")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None                       # 域名（localhost 或显式白名单主机名）
    if ip is not None:
        if not ip.is_loopback or ip.is_link_local or ip.is_multicast \
                or ip.is_reserved or ip.is_unspecified:
            raise ValueError(f"HTTP 目标 IP 不允许: {host}（禁止私网/链路本地/元数据地址）")
    return u


# ---------- 手动添加的自定义项目（projects.json，热加载） ----------

def get_path(obj, path: str):
    """点路径取值：a.b.c；列表索引用 a.0.b。"""
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit():
            i = int(part)
            cur = cur[i] if i < len(cur) else None
        else:
            return None
    return cur


def _as_bool(value, default: bool = True) -> bool:
    """把 HTTP 响应里的 ok 字段收敛成 bool；未上报时保留默认值。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("false", "0", "no", "off"):
            return False
        if low in ("true", "1", "yes", "on"):
            return True
    return default


def _as_number(value):
    """把耗时 / token 数收敛成有限浮点数；非法值返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, str)):
        try:
            n = float(value)
        except (TypeError, ValueError):
            return None
        return n if math.isfinite(n) else None
    return None


def load_projects() -> list[dict]:
    try:
        data = json.loads(PROJECTS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:                                     # noqa: BLE001
        return []


def redact_projects(items: list[dict]) -> list[dict]:
    """GET /api/projects 返回前脱敏：headers 值一律不打回前端，URL 去 query。"""
    out = []
    for p in items or []:
        if not isinstance(p, dict):
            continue
        q = copy.deepcopy(p)
        http = q.get("http")
        if isinstance(http, dict):
            hdrs = http.get("headers")
            if isinstance(hdrs, dict):
                http["headers"] = {str(k): "***" for k in hdrs}
                http["headers_redacted"] = True
            tpl = http.get("body_template")
            if isinstance(tpl, dict):
                # 请求体模板里也可能夹带 api_key / password 之类字段。
                http["body_template"] = {
                    str(k): ("***" if any(p in str(k).lower()
                                          for p in _SENSITIVE_KEY_PARTS) else v)
                    for k, v in tpl.items()
                }
            for key in ("url", "health_url"):
                v = http.get(key)
                if isinstance(v, str) and v:
                    try:
                        http[key] = urlparse(v)._replace(query="", fragment="").geturl()
                    except ValueError:
                        http[key] = "***"
        out.append(q)
    return out


def _atomic_write_json(path: Path, data) -> None:
    """进程内锁 + 唯一临时文件 + os.replace：修掉固定 .json.tmp 并发竞态。"""
    path = Path(path)
    with _FILE_LOCK:
        _ensure_dir(path.parent)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                        dir=str(path.parent))
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()


def save_projects(items: list[dict]) -> None:
    _atomic_write_json(PROJECTS_FILE, items)


# ---------- 评估集用例 CRUD ----------

def registered_evalsets() -> dict[str, str]:
    """所有可操作的评估集：内置 + 自定义项目注册的。path -> label。"""
    reg = {v["path"]: v["label"] for v in EVALSETS.values()}
    for p in load_projects():
        e = p.get("evalset") or ""
        if e and e not in reg:
            reg[e] = f"[自定义] {p['name']}"
    return reg


def resolve_evalset_path(path_str: str) -> Path:
    """只允许读写控制台里注册过的评估集，且必须落在允许根目录内。"""
    try:
        candidate = Path(path_str).resolve()
    except (OSError, RuntimeError) as e:
        raise ValueError(f"评估集路径无法解析: {e}") from e
    registered = False
    for raw in registered_evalsets():
        try:
            if Path(raw).resolve() == candidate:
                registered = True
                break
        except (OSError, RuntimeError):
            continue
    if not registered:
        raise ValueError("评估集路径未注册，拒绝读写（只能改下拉里已注册的评估集）")
    if not any(candidate.is_relative_to(r) for r in EVALSET_ROOTS):
        raise ValueError("评估集路径不在允许目录内，拒绝读写")
    return candidate


def _read_cases(path: Path) -> list:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path.name}: 评估集应为 JSON 数组")
    return data


def _validate_case(case: dict, others: list[dict],
                   exclude_id: str | None = None) -> dict:
    """校验并规范化单条用例。others 为全量用例（查重），exclude_id 为编辑时的旧 id。"""
    if not isinstance(case, dict):
        raise ValueError("用例必须是 JSON 对象")
    case = dict(case)
    cid = str(case.get("id") or "").strip()
    if not cid or not re.match(r"^[\w\u4e00-\u9fff.-]{1,80}$", cid):
        raise ValueError("用例 id 必填：中英文/数字/下划线/连字符/点，1~80 字")
    if cid != exclude_id and any(str(c.get("id")) == cid for c in others):
        raise ValueError(f"用例 id 已存在: {cid}")
    q = str(case.get("query") or "").strip()
    if not q:
        raise ValueError("query（测试问题）必填")
    if case.get("severity") not in ("blocker", "major", "minor"):
        raise ValueError("severity 只能是 blocker / major / minor")
    case["id"], case["query"] = cid, q
    # 前端友好：逗号分隔字符串 → 数组 / 工具名 → [{tool}]
    v = case.get("response_contains")
    if isinstance(v, str):
        case["response_contains"] = [s.strip() for s in v.split(",") if s.strip()]
    v = case.get("judge_criteria")
    if isinstance(v, str):
        case["judge_criteria"] = [s.strip() for s in v.splitlines() if s.strip()]
    elif isinstance(v, list):
        case["judge_criteria"] = [str(x).strip() for x in v if str(x).strip()]
    for k in ("must_call", "must_not_call"):
        v = case.get(k)
        if isinstance(v, str):
            case[k] = [{"tool": s.strip()} for s in v.split(",") if s.strip()]
        elif isinstance(v, list):
            case[k] = [{"tool": str(x)} if isinstance(x, str) else x for x in v]
    # 证据接地字段：空值直接删掉（不写进评估集），非空留给 load_evalset 做整集校验
    for k in ("tool_result_used", "output_grounded_in"):
        if k in case and not case[k]:
            case.pop(k)
    if not str(case.get("dataset") or "").strip():
        case.pop("dataset", None)
    else:
        case["dataset"] = str(case["dataset"]).strip()
    tier = str(case.get("tier") or "").strip()
    if tier and tier not in VALID_TIERS:
        raise ValueError(f"tier 只能是 {', '.join(VALID_TIERS)}")
    if tier:
        case["tier"] = tier
    else:
        case.pop("tier", None)
    if not str(case.get("route") or "").strip():
        case.pop("route", None)
    else:
        case["route"] = str(case["route"]).strip()
    if not str(case.get("owner") or "").strip():
        case.pop("owner", None)
    tv = case.get("turns")
    if isinstance(tv, list) and not tv:
        case.pop("turns", None)
    elif tv is not None:
        if not isinstance(tv, list):
            raise ValueError("turns 必须是 JSON 数组")
        for j, t in enumerate(tv):
            if not isinstance(t, dict) or not str(t.get("query") or "").strip():
                raise ValueError(f"turns[{j}] 必须是对象且含非空 query 字段")
    return case


def save_evalset_cases(path: Path, cases: list[dict]) -> None:
    """写回前先整集校验；落盘走唯一临时文件 + os.replace（无 .json.tmp 竞态）。"""
    path = Path(path)
    if not cases and path.exists() and _read_cases(path):
        raise ValueError("评估集至少要保留 1 条用例（删除后不能为空）")

    def _check(tmp: Path) -> None:
        if cases:
            load_evalset(str(tmp))      # 整集校验不过就别落盘，也别留半成品

    with _FILE_LOCK:
        _ensure_dir(path.parent)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                        dir=str(path.parent))
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(cases, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            _check(tmp)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()


class GenericHttpAdapter(AgentAdapter):
    """通用 HTTP 适配器：配置驱动的响应映射，接任何 REST 形态的 Agent 服务。

    配置（projects.json 里项目的 http 字段）：url / method / headers /
    body_template / context_field / health_url / timeout / response_mapping。
    response_mapping 支持 final_output / tool_calls / versions /
    tool_result / tool_ok / tool_results / tool_oks / retrieved /
    latency_ms / token_usage。
    url 与 health_url 在构造时即过 validate_http_target 白名单。
    """

    def __init__(self, cfg: dict) -> None:
        self.url = validate_http_target(cfg.get("url") or "")
        self.method = str(cfg.get("method") or "POST").upper()
        hdrs = cfg.get("headers") or {}
        if not isinstance(hdrs, dict):
            raise ValueError("http.headers 应为 JSON 对象")
        self.headers = dict(hdrs)
        self.headers.setdefault("Content-Type", "application/json")
        body_tpl = cfg.get("body_template") or {"query": "{query}"}
        if not isinstance(body_tpl, dict):
            raise ValueError("http.body_template 应为 JSON 对象")
        self.body_template = dict(body_tpl)
        self.context_field = cfg.get("context_field")
        self.health_url = (validate_http_target(cfg["health_url"])
                           if cfg.get("health_url") else "")
        self.timeout = int(cfg.get("timeout", 620))
        m = cfg.get("response_mapping") or {}
        if not isinstance(m, dict):
            raise ValueError("http.response_mapping 应为 JSON 对象")
        self.m_final = m.get("final_output") or []
        if isinstance(self.m_final, str):
            self.m_final = [self.m_final]
        self.m_tools = m.get("tool_calls") or ""
        self.m_versions = m.get("versions") or {}
        # 证据与性能映射：工具级默认从 tool_calls 元素读 result / ok，
        # 也支持响应级路径 tool_results / tool_oks 按位置对齐补齐。
        self.m_tool_result = m.get("tool_result") or "result"
        self.m_tool_ok = m.get("tool_ok") or "ok"
        self.m_tool_results = m.get("tool_results") or ""
        self.m_tool_oks = m.get("tool_oks") or ""
        self.m_retrieved = m.get("retrieved") or ""
        self.m_latency_ms = m.get("latency_ms") or ""
        self.m_token_usage = m.get("token_usage") or {}
        self._seq = 0

    def health(self) -> bool:
        if not self.health_url:
            return True
        try:
            with urllib.request.urlopen(self.health_url, timeout=5) as resp:
                return resp.status == 200
        except Exception:                                 # noqa: BLE001
            return False

    @staticmethod
    def _item_field(item: dict, spec: str):
        return get_path(item, spec) if "." in str(spec) else item.get(spec)

    @staticmethod
    def _sequence(value):
        if value is None:
            return []
        return list(value) if isinstance(value, (list, tuple)) else [value]

    def _retrieved(self, out) -> list[str]:
        if not self.m_retrieved:
            return []
        v = get_path(out, self.m_retrieved)
        if v is None:
            return []
        return [str(x) for x in v if x is not None] if isinstance(v, (list, tuple)) else [str(v)]

    def _token_usage(self, out) -> dict:
        spec = self.m_token_usage
        raw = get_path(out, spec) if isinstance(spec, str) else spec
        if not isinstance(raw, dict):
            return {}
        usage = {}
        for k, v in raw.items():
            if k not in ("prompt", "completion", "total"):
                continue
            n = _as_number(get_path(out, v) if isinstance(v, str) else v)
            if n is not None:
                usage[k] = int(n) if n.is_integer() else n
        return usage

    def run(self, query: str, context: dict) -> AgentRun:
        self._seq += 1
        session = f"ui-eval-{int(time.time())}-{self._seq}"
        body = {}
        for k, v in self.body_template.items():
            if isinstance(v, str):
                v = v.replace("{query}", query).replace("{session}", session)
            body[k] = v
        if self.context_field:
            body[self.context_field] = context
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"),
                                         headers=self.headers, method=self.method)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                out = json.loads(resp.read().decode("utf-8"))
        except Exception as e:                            # noqa: BLE001
            return AgentRun(query=query, final_output="",
                            latency_ms=(time.perf_counter() - t0) * 1000.0,
                            error=f"HTTP 调用失败: {e}")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        final = None
        for p in self.m_final:
            v = get_path(out, p) if p else None
            if v is not None:
                final = v
                break
        tools = []
        if self.m_tools:
            tool_results = (self._sequence(get_path(out, self.m_tool_results))
                            if self.m_tool_results else [])
            tool_oks = (self._sequence(get_path(out, self.m_tool_oks))
                        if self.m_tool_oks else [])
            for idx, item in enumerate(self._sequence(get_path(out, self.m_tools))):
                res = tool_results[idx] if idx < len(tool_results) else None
                ok_val = tool_oks[idx] if idx < len(tool_oks) else None
                if isinstance(item, dict):
                    args = item.get("args") if isinstance(item.get("args"), dict) else {}
                    own_res = self._item_field(item, self.m_tool_result)
                    if own_res is not None:
                        res = own_res
                    own_ok = self._item_field(item, self.m_tool_ok)
                    if own_ok is not None:
                        ok_val = own_ok
                    tools.append(ToolCallRecord(
                        str(item.get("name", "unknown")), args,
                        result=res, ok=_as_bool(ok_val, True)))
                elif isinstance(item, str):
                    tools.append(ToolCallRecord(item, {}, result=res,
                                                ok=_as_bool(ok_val, True)))
        versions = {k: str(get_path(out, p) or "") for k, p in self.m_versions.items()}
        latency_ms = (_as_number(get_path(out, self.m_latency_ms))
                      if self.m_latency_ms else None)
        if latency_ms is None:
            latency_ms = elapsed_ms   # 未上报时以客户端端到端耗时兜底
        return AgentRun(
            query=query,
            final_output=str(final if final is not None else ""),
            tool_calls=tools,
            retrieved=self._retrieved(out),
            state={"response": out},
            versions=versions,
            latency_ms=latency_ms,
            token_usage=self._token_usage(out),
        )


def build_custom_adapter(cfg: dict):
    t = cfg.get("adapter_type")
    if t == "http":
        http_cfg = cfg.get("http") or {}
        if not isinstance(http_cfg, dict):
            raise ValueError("http 配置应为 JSON 对象")
        if not http_cfg.get("url"):
            raise ValueError("http 类型缺少 url")
        return GenericHttpAdapter(http_cfg)
    if t == "python":
        pc = cfg.get("python") or {}
        f = str(pc.get("file") or "").strip()
        if not f:
            raise ValueError("Python 适配器必须填 .py 文件路径；如果被测对象是 HTTP 服务，请把接入类型改回 HTTP")
        if Path(f).suffix != ".py":
            raise ValueError(f"适配器文件必须是 .py 后缀: {f}")
        # 专用目录 + resolve + is_relative_to：任意目录的 .py 一律拒绝，
        # 也绝不按请求把该目录 sys.path.insert（专用目录已在模块加载时固定加入）。
        path = _resolve_within(f, (ADAPTERS_DIR.resolve(),), must_exist=True,
                               suffix=".py", label="Python 适配器")
        mod = _load_module("ui_proj_" + re.sub(r"\W", "_", cfg.get("name", "proj")), path)
        cls = getattr(mod, pc.get("class_name") or "", None)
        if cls is None:
            raise ValueError(f"{path} 中找不到类 {pc.get('class_name')!r}")
        inst = cls()
        if not isinstance(inst, AgentAdapter):
            raise ValueError(f"{pc.get('class_name')} 必须是 AgentAdapter 的子类"
                             "（from harness import AgentAdapter）")
        return inst
    raise ValueError(f"未知适配器类型: {t}")


def validate_project(p: dict) -> tuple[int, str]:
    """添加前校验。返回 (用例数, 适配器摘要)；失败抛 ValueError。

    评估集路径可留空：自动在 webui/evalsets/<项目名>.json 建空集。
    显式路径必须落在允许根目录内（resolve + is_relative_to）。
    """
    name = (p.get("name") or "").strip()
    if not name or not re.match(r"[\w\u4e00-\u9fff-]{1,40}$", name):
        raise ValueError("项目名只能含中英文、数字、下划线、连字符，1~40 字")
    if any(x["name"] == name for x in load_projects()):
        raise ValueError(f"项目名已存在: {name}")
    eset = (p.get("evalset") or "").strip()
    if not eset:
        _ensure_dir(EVALSETS_DIR)
        eset = str(EVALSETS_DIR / f"{name}.json")
        if not Path(eset).exists():
            _atomic_write_json(Path(eset), [])          # 空集起步
    else:
        eset = str(_resolve_within(eset, EVALSET_ROOTS, must_exist=True,
                                   suffix=".json", label="评估集路径"))
    p["evalset"] = eset                                 # 保存规范化后的绝对路径
    raw = _read_cases(Path(eset))
    n = len(load_evalset(eset)) if raw else 0           # 有用例才做整集校验
    adapter = build_custom_adapter(p)
    desc = f"{type(adapter).__name__}"
    return n, desc


# ---------- 跑批请求参数校验 / 归一化（复用 CLI 口径） ----------

def parse_baseline(value) -> float:
    """baseline 必须是有限数且 0 <= x <= 1；NaN/Inf/越界/布尔一律拒绝。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("baseline 必须是 0~1 的有限数")
    try:
        b = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError("baseline 必须是 0~1 的有限数") from e
    if not math.isfinite(b) or not (0.0 <= b <= 1.0):
        raise ValueError("baseline 必须是 0~1 的有限数")
    return b


def normalize_review_history(raw) -> dict:
    """复用 CLI 的 summarize_review_history；拒绝客户端直接给汇总指标。"""
    if isinstance(raw, dict):
        raise ValueError("review_history 不接受客户端直接提供的汇总指标；"
                         "请传多轮原始历史数组，由服务端按 CLI 逻辑归一化")
    if not isinstance(raw, list):
        raise ValueError("review_history 应为多轮原始历史数组（CLI 口径）")
    if len(raw) > 20:
        raise ValueError("review_history 轮次过多（上限 20）")
    for item in raw:
        if isinstance(item, dict) and (SUMMARY_METRIC_KEYS & set(item)):
            raise ValueError("review_history 每轮只能给原始 cases / outcomes，"
                             "禁止夹带汇总指标")
    return summarize_review_history(raw, ReviewPolicy(3))


def validate_feedback_against_report(feedback: list[dict], report) -> list[dict]:
    """finding_id 必须属于本次报告，按 convergence.finding_fingerprint 口径。"""
    allowed = set()
    for o in report.outcomes:
        for a in o.assertions:
            allowed.add(finding_fingerprint(o.case.case_id, a))
    for e in feedback:
        if e["finding_id"] not in allowed:
            raise ValueError("review_feedback 的 finding_id 不属于本次报告: "
                             f"{e['finding_id']}（须用报告里的 finding 指纹）")
    return feedback


def parse_run_body(body: dict) -> dict:
    """把 /api/run 请求体校验 / 归一化成内部参数；非法一律 ValueError。"""
    if not isinstance(body, dict):
        raise ValueError("请求体必须是 JSON 对象")
    evalset_id = body.get("evalset")
    adapter_kind = body.get("adapter")
    if not isinstance(evalset_id, str) or not isinstance(adapter_kind, str) \
            or not evalset_id or not adapter_kind:
        raise ValueError("evalset / adapter 必填且为字符串")
    baseline = parse_baseline(body.get("baseline", 1.0))
    level = str(body.get("level") or "L0").upper()
    if level not in ("L0", "L1", "L2"):
        raise ValueError("level 只能是 L0 / L1 / L2")
    repeat = body.get("repeat", 3)
    if isinstance(repeat, bool) or not isinstance(repeat, int) \
            or not (1 <= repeat <= 10):
        raise ValueError("repeat 应为 1~10 的整数")

    force_uncalibrated = bool(body.get("force_uncalibrated", False))
    no_strict_review = bool(body.get("no_strict_review", False)
                            or body.get("no_strict", False))
    if (force_uncalibrated or no_strict_review) and not dangerous_switches_allowed():
        raise ValueError("生产/CI 环境（EVAL_ENV 非 local/demo）禁止 "
                         f"{'/'.join(DANGEROUS_SWITCHES)} 类危险开关")

    dataset = body.get("dataset") or None
    if dataset is not None and not isinstance(dataset, (str, list)):
        raise ValueError("dataset 应为字符串或字符串数组")
    tier = body.get("tier") or None
    if tier is not None:
        tiers = {tier} if isinstance(tier, str) else set(tier)
        if not isinstance(tier, (str, list)) or not tiers \
                or not tiers.issubset(VALID_TIERS):
            raise ValueError(f"tier 应为 {', '.join(VALID_TIERS)} 的字符串或数组")
        tier = sorted(tiers)
    env = body.get("env") or None
    if env is not None and (not isinstance(env, str)
                            or not re.match(r"^[\w.-]{1,32}$", env)):
        raise ValueError("env 只能是 1~32 位字母/数字/下划线/连字符/点")
    export_failures_flag = bool(body.get("export_failures", False))

    # 复用 CLI 的 validate_feedback / summarize_review_history
    review_feedback = validate_feedback(body.get("review_feedback") or [])
    review_history = normalize_review_history(body.get("review_history") or [])

    # 零漏审签核：只允许控制台目录下的文件名，避免任意路径读取。
    signoffs_name = (body.get("signoffs_path")
                     or os.environ.get("AGENT_EVAL_SIGNOFFS"))
    signoffs = None
    if signoffs_name:
        sp = Path(str(signoffs_name))
        if sp.is_absolute() or ".." in sp.parts:
            raise ValueError("signoffs_path 只能是控制台目录下的文件名")
        sp = _resolve_within(str(WEBUI_DIR / sp), (WEBUI_DIR.resolve(),),
                             suffix=".json", label="signoffs_path")
        signoffs = load_signoffs(sp) if sp.is_file() else None

    return {
        "evalset_id": evalset_id, "adapter_kind": adapter_kind,
        "fixed": bool(body.get("fixed", False)), "baseline": baseline,
        "level": level, "repeat": repeat,
        "force_uncalibrated": force_uncalibrated,
        "dataset": dataset, "tier": tier, "env": env,
        "export_failures": export_failures_flag,
        "review_feedback": review_feedback, "review_history": review_history,
        "signoffs": signoffs,
    }


def serialize_report(report, gate_ok, gate_reasons, baseline) -> dict:
    """报告 JSON 统一走 harness.report_to_dict（CLI / Web / 版本对比共用格式）。"""
    return report_to_dict(report, gate_ok=gate_ok,
                          gate_reasons=gate_reasons, baseline=baseline)


# ---------- HTTP Handler ----------

class Handler(BaseHTTPRequestHandler):
    server_version = "AgentEvalConsole/1.0"
    sys_version = ""                  # 不暴露 Python 版本

    def log_message(self, fmt: str, *args) -> None:
        try:
            msg = fmt % args
        except Exception:                                 # noqa: BLE001
            msg = str(fmt)
        log.info("[req=%s] %s %s", getattr(self, "request_id", "-"),
                 self.address_string(), msg)

    def _send(self, code: int, body: bytes, ctype: str,
              extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in _SECURITY_HEADERS.items():
            self.send_header(k, v)
        self.send_header("X-Request-Id", getattr(self, "request_id", "-"))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def _json(self, obj: dict, code: int = 200, extra: dict | None = None) -> None:
        hdrs = {"Content-Security-Policy":
                "default-src 'none'; frame-ancestors 'none'"}
        if extra:
            hdrs.update(extra)
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", hdrs)

    def _html(self, code: int, body: bytes, *, nonce: str | None = None) -> None:
        if nonce:
            csp = ("default-src 'self'; "
                   f"script-src 'nonce-{nonce}'; "
                   "style-src 'self' 'unsafe-inline'; "
                   "img-src 'self' data:; connect-src 'self'; "
                   "object-src 'none'; base-uri 'self'; form-action 'self'; "
                   "frame-ancestors 'none'")
        else:
            # coverage.html 由框架渲染，含内联脚本；用宽松策略但保留其余限制。
            csp = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
                   "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                   "connect-src 'self'; object-src 'none'; base-uri 'self'; "
                   "form-action 'self'; frame-ancestors 'none'")
        self._send(code, body, "text/html; charset=utf-8",
                   {"Content-Security-Policy": csp})

    def _reject(self, code: int, msg: str) -> bool:
        self._json({"error": msg,
                    "request_id": getattr(self, "request_id", "-")}, code)
        return False

    def _check_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip()
        if not host or "@" in host:
            return self._reject(400, "非法 Host 头")
        parsed = urlparse("http://" + host)
        hostname = (parsed.hostname or "").lower().strip("[]")
        try:
            port = parsed.port
        except ValueError:
            return self._reject(400, "非法 Host 端口")
        actual_port = self.server.server_address[1]
        if hostname not in LOCAL_HOSTNAMES:
            return self._reject(403, f"Host 不在白名单内: {hostname}")
        if port != actual_port:
            return self._reject(403, "Host 端口与实际监听端口不一致")
        return True

    def _check_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True                  # 同源导航/非浏览器请求
        port = self.server.server_address[1]
        allowed = {f"http://127.0.0.1:{port}", f"http://localhost:{port}",
                   f"http://[::1]:{port}"}
        if origin not in allowed:
            return self._reject(403, "跨源请求被拒绝（Origin 不在本地白名单内）")
        return True

    def _check_body_meta(self) -> bool:
        if self.headers.get("Transfer-Encoding"):
            return self._reject(400, "不支持 chunked 请求体")
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            n = 0
        else:
            try:
                n = int(raw_len)
            except ValueError:
                return self._reject(400, "非法 Content-Length")
        if n < 0 or n > MAX_BODY_BYTES:
            return self._reject(413, f"请求体超过 {MAX_BODY_BYTES} 字节上限")
        if n or self.command in ("POST", "PUT", "PATCH"):
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                return self._reject(415, "请求必须使用 Content-Type: application/json")
        self._body_len = n
        return True

    def _check_token(self) -> bool:
        needs_token = (urlparse(self.path).path.startswith("/api/")
                       or self.command != "GET")
        if not needs_token:
            return True                # 静态页面本身不含 Token / 密钥
        supplied = self.headers.get(TOKEN_HEADER, "")
        if not supplied or not hmac.compare_digest(str(supplied), current_token()):
            return self._reject(401, "缺少或无效的会话 Token（见启动日志，请求头 "
                                    f"{TOKEN_HEADER}）")
        return True

    def _drain_body(self, n: int) -> None:
        """拒绝请求时丢弃已发送的 body，避免带未读数据的连接被 RST。

        只丢有界数据（≤1MB+1）且设短超时，声明超大但实际不发数据的连接
        不会把线程挂死。
        """
        remaining = min(n, MAX_BODY_BYTES + 1)
        self.connection.settimeout(0.5)
        try:
            while remaining > 0:
                chunk = self.rfile.read(min(remaining, 65536))
                if not chunk:
                    break
                remaining -= len(chunk)
        except (OSError, TimeoutError, ValueError):
            pass
        finally:
            try:
                self.connection.settimeout(None)
            except OSError:
                pass

    def _drain_declared_body(self) -> None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n > 0:
            self._drain_body(n)

    def _guard(self) -> bool:
        """所有请求统一前置：Host / Origin / body / Token。"""
        self.request_id = uuid.uuid4().hex[:12]
        self._body_len = None
        for check in (self._check_host, self._check_origin,
                      self._check_body_meta, self._check_token):
            if not check():
                self._drain_declared_body()
                return False
        return True

    def _read_json(self) -> dict | None:
        """按已校验的长度读一次 body；失败时已发错误响应，返回 None。"""
        if self._body_len is None:
            return {}
        raw = self.rfile.read(self._body_len)
        if len(raw) != self._body_len:
            self._reject(400, "请求体读取不完整")
            return None
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            self._reject(400, f"请求体非法 JSON: {e}")
            return None
        if not isinstance(obj, dict):
            self._reject(400, "请求体必须是 JSON 对象")
            return None
        return obj

    def do_GET(self):
        if not self._guard():
            return
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            # 每次响应生成独立 nonce，替换页面里的占位符；script 标签与
            # meta CSP / 响应头 CSP 用同一个 nonce，内联脚本才可安全执行。
            nonce = secrets.token_hex(16)
            html = (WEBUI_DIR / "index.html").read_bytes().replace(
                b"__CSP_NONCE__", nonce.encode("ascii"))
            self._html(200, html, nonce=nonce)
            return
        if path == "/coverage.html":
            f = WEBUI_DIR / "coverage.html"
            if not f.is_file():
                self._json({"error": "还没有生成覆盖报告，先点「生成覆盖审计报告」"}, 404)
                return
            self._html(200, f.read_bytes())
            return
        if path == "/api/meta":
            evalsets = {k: {**v, "cases": _safe_count(v["path"]),
                            "datasets": _safe_datasets(v["path"]),
                            "tiers": _safe_tiers(v["path"])}
                        for k, v in EVALSETS.items()}
            adapters = dict(ADAPTERS)
            for p in load_projects():
                eid = f"c:{p['name']}"
                evalsets[eid] = {
                    "label": f"[自定义] {p['name']}",
                    "path": p.get("evalset") or "",
                    "adapters": [eid],
                    "adapter_type": p.get("adapter_type"),
                    "cases": _safe_count(p.get("evalset") or ""),
                    "datasets": _safe_datasets(p.get("evalset") or ""),
                    "tiers": _safe_tiers(p.get("evalset") or ""),
                }
                adapters[eid] = {"label": f"{p['name']}（{p.get('adapter_type')}）"}
            self._json({
                "evalsets": evalsets, "adapters": adapters,
                "judge": {
                    "configured": load_judge_from_env() is not None,
                    "model": os.environ.get("EVAL_MODEL_NAME", ""),
                    "note": "需在启动控制台前 export EVAL_MODEL_URL/NAME/KEY；"
                            "judge 金标校准通过后才真正参与判定，否则语义断言跳过",
                },
            })
            return
        if path == "/api/projects":
            # 认证 + headers 脱敏双保险，绝不把鉴权头/密钥打回浏览器。
            self._json({"projects": redact_projects(load_projects())})
            return
        if path == "/api/cases":
            try:
                path_obj = resolve_evalset_path(parse_qs(parsed.query).get("path", [""])[0])
                cases = _read_cases(path_obj)
            except ValueError as e:                   # noqa: BLE001
                self._json({"error": str(e)}, 400)
                return
            except Exception as e:                    # noqa: BLE001
                self._json({"error": f"读取失败: {e}"}, 400)
                return
            self._json({"path": str(path_obj), "cases": cases})
            return
        if path == "/api/health":
            adapter = parse_qs(parsed.query).get("adapter", [""])[0]
            try:
                ok = build_adapter(adapter, fixed=True).health()
            except Exception as e:                       # noqa: BLE001
                self._json({"ok": False, "detail": str(e)})
                return
            hint = "" if ok else "服务未启动或 health 探活失败：检查被测服务是否在线（可在注册项目时配置 health_url 探活地址）"
            self._json({"ok": bool(ok), "detail": hint})
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._guard():
            return
        path = urlparse(self.path).path
        if path == "/api/failures/promote":
            body = self._read_json()
            if body is None:
                return
            self._handle_promote(body)
            return
        if path == "/api/cases":
            body = self._read_json()
            if body is None:
                return
            try:
                p = resolve_evalset_path(body.get("path", ""))
                cases = _read_cases(p)
                new_case = _validate_case(body.get("case") or {}, cases)
                cases.append(new_case)
                save_evalset_cases(p, cases)
            except ValueError as e:                   # noqa: BLE001
                self._json({"error": str(e)}, 400)
                return
            except Exception as e:                    # noqa: BLE001
                self._json({"error": f"请求体非法: {e}"}, 400)
                return
            self._json({"ok": True, "id": new_case["id"], "total": len(cases)})
            return
        if path == "/api/coverage":
            body = self._read_json()
            if body is None:
                return
            try:
                if isinstance(body.get("spec"), list):
                    fd, tmp = tempfile.mkstemp(suffix=".json", text=True)
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump(body["spec"], f, ensure_ascii=False)
                    try:
                        ledger = build_ledger(tmp)
                    finally:
                        os.unlink(tmp)
                else:
                    spec = WEBUI_DIR / "coverage_spec.json"
                    if not spec.is_file():
                        self._json({"error": "未找到 webui/coverage_spec.json；"
                                    "参考 agent_eval/examples/demo_project/coverage_spec.json 写一份，"
                                    "或直接在请求体里传 spec 数组"}, 400)
                        return
                    ledger = build_ledger(spec)
                r = ledger.report()
                render_coverage_html(ledger, WEBUI_DIR / "coverage.html")
                self._json({"ok": True, "url": "/coverage.html",
                            "total": r.total, "covered": r.covered,
                            "not_covered": r.not_covered,
                            "high_risk": r.uncovered_high_risk,
                            "audit_pass": ledger.audit_pass()})
            except ValueError as e:
                self._json({"error": str(e)}, 400)
            except Exception as e:                        # noqa: BLE001
                log.exception("[req=%s] 覆盖报告生成失败", self.request_id)
                self._json({"error": f"生成失败: {e}"}, 500)
            return
        if path == "/api/projects":
            body = self._read_json()
            if body is None:
                return
            try:
                n, desc = validate_project(body)
            except ValueError as e:
                self._json({"error": str(e)}, 400)
                return
            except Exception as e:                        # noqa: BLE001
                self._json({"error": f"请求体非法: {e}"}, 400)
                return
            items = load_projects()
            body["cases"] = n
            body["adapter_desc"] = desc
            body["added_at"] = time.strftime("%Y-%m-%d %H:%M")
            items.append(body)
            save_projects(items)
            self._json({"ok": True, "name": body["name"], "cases": n, "desc": desc})
            return
        if path == "/api/run":
            self._handle_run()
            return
        self._json({"error": "not found"}, 404)

    def _handle_run(self) -> None:
        body = self._read_json()
        if body is None:
            return
        try:
            params = parse_run_body(body)
        except ValueError as e:                           # noqa: BLE001
            self._json({"error": str(e)}, 400)
            return
        except Exception as e:                            # noqa: BLE001
            log.exception("[req=%s] 跑批参数解析失败", self.request_id)
            self._json({"error": f"请求体非法: {e}"}, 400)
            return

        evalset_id = params["evalset_id"]
        adapter_kind = params["adapter_kind"]
        if evalset_id.startswith("c:"):
            name = evalset_id[2:]
            proj = next((p for p in load_projects() if p["name"] == name), None)
            if not proj:
                self._json({"error": f"自定义项目不存在: {name}"}, 400)
                return
            meta = {"path": proj.get("evalset"), "adapters": [evalset_id]}
        else:
            meta = EVALSETS.get(evalset_id)
        if not meta or adapter_kind not in meta["adapters"]:
            self._json({"error": "评估集与适配器不匹配"}, 400)
            return
        try:
            eval_path = resolve_evalset_path(meta["path"])
        except ValueError as e:
            self._json({"error": str(e)}, 400)
            return

        try:
            adapter = build_adapter(adapter_kind, params["fixed"])
        except ValueError as e:
            self._json({"error": str(e)}, 400)
            return
        if adapter_kind.startswith("c:"):
            hf = getattr(adapter, "health", None)
            if hf and not hf():
                self._json({"error": "自定义项目服务不在线（health() 返回失败）",
                            "hint": "检查服务是否已启动；若为进程内适配器可实现 health() 返回 True"}, 409)
                return

        level = params["level"]
        judge = load_judge_from_env() if level != "L0" else None
        judge_note = ""
        if level != "L0":
            if judge is None:
                judge_note = "未配置 EVAL_MODEL_*，P2 语义判分全部跳过（P1 照常跑）"
            elif params["force_uncalibrated"]:
                # 本地演示模式下 mark_calibrated() 仍拒绝赋予校准凭证，P2 语义断言保持跳过。
                judge.mark_calibrated()
                judge_note = "未校准 judge 无金标报告，拒绝上岗；P2 语义断言仍将跳过（force_uncalibrated 不绕过校准门禁）"
            else:
                judge_note = "judge 未通过金标校准，语义断言跳过并在报告标注"

        try:
            if not _read_cases(eval_path):
                self._json({"error": "评估集还没有用例。先在「用例维护」里添加用例，再跑批",
                            "hint": "用例维护面板：选这个评估集 → 新增用例 → 保存"}, 400)
                return
            cases = load_evalset(str(eval_path), dataset=params["dataset"],
                                 tier=params["tier"], require_tier=True)
            report = BatchRunner(adapter, judge=judge).run_all(
                cases, level=level, dataset=params["dataset"], env=params["env"],
                repeat=params["repeat"])
            report.tier_policy = default_tier_policy(params["tier"])
            report.review_feedback = validate_feedback_against_report(
                params["review_feedback"], report)
            report.review_history = params["review_history"]
        except ValueError as e:                           # noqa: BLE001
            self._json({"error": str(e)}, 400)
            return
        except Exception as e:                            # noqa: BLE001
            log.exception("[req=%s] 跑批失败", self.request_id)
            self._json({"error": f"跑批失败: {e}"}, 500)
            return

        # 执行轨迹自动落快照：失败不再静默吞掉，记 logging + 响应标注。
        snapshot_error = ""
        try:
            _ensure_dir(SNAPSHOTS_DIR)
            snap_name = re.sub(r"[^\w\u4e00-\u9fff.-]", "_", evalset_id)
            with _FILE_LOCK:
                write_snapshots(SNAPSHOTS_DIR / f"{snap_name}.jsonl", report)
        except Exception as e:                            # noqa: BLE001
            snapshot_error = f"快照写入失败: {e}"
            log.error("[req=%s] %s", self.request_id, snapshot_error, exc_info=True)

        gate_ok, reasons = gate_decision(report, baseline_rate=params["baseline"],
                                         signoffs=params["signoffs"])
        payload = serialize_report(report, gate_ok, reasons, params["baseline"])
        payload["level"] = level
        payload["judge_note"] = judge_note
        payload["review_queue"] = build_review_queue(report, params["signoffs"])
        payload["review_stats"] = review_stats(payload["review_queue"])
        payload["failures"] = collect_failures(report)

        failures_error = ""
        if params["export_failures"]:
            try:
                _atomic_write_json(FAILURES_FILE, payload["failures"])
                payload["failures_path"] = str(FAILURES_FILE)
            except Exception as e:                        # noqa: BLE001
                failures_error = f"失败样本导出失败: {e}"
                log.error("[req=%s] %s", self.request_id, failures_error, exc_info=True)
        payload["snapshot_error"] = snapshot_error or None
        payload["warnings"] = [x for x in (snapshot_error, failures_error) if x]
        self._json(payload)

    def _handle_promote(self, body: dict) -> None:
        """POST /api/failures/promote：把确认过的失败样本回灌到已注册评估集。"""
        try:
            path = resolve_evalset_path(body.get("path", ""))
            # failures_path 必须落在控制台目录内，不能读任意文件。
            src = _resolve_within(
                str(body.get("failures_path") or FAILURES_FILE),
                (WEBUI_DIR.resolve(),), must_exist=True, suffix=".json",
                label="failures_path")
            ids = body.get("ids") or None
            if ids is not None and not isinstance(ids, list):
                raise ValueError("ids 应为数组")
            overwrite = bool(body.get("overwrite", False))
            # promote_failures 内部已用唯一临时文件 + os.replace；此处加锁保进程内顺序。
            with _FILE_LOCK:
                out, added = promote_failures(str(src), str(path), ids=ids,
                                              overwrite=overwrite)
        except ValueError as e:                           # noqa: BLE001
            self._json({"error": str(e)}, 400)
            return
        except Exception as e:                            # noqa: BLE001
            log.exception("[req=%s] 回灌失败", self.request_id)
            self._json({"error": f"回灌失败: {e}"}, 500)
            return
        self._json({"ok": True, "added": added, "out": str(out),
                    "note": "默认另存为 <name>.promoted.json，未覆盖原评估集"
                            if not overwrite else "已原地回灌到评估集"})

    def do_PUT(self):
        if not self._guard():
            return
        parsed = urlparse(self.path)
        if parsed.path != "/api/cases":
            self._json({"error": "not found"}, 404)
            return
        body = self._read_json()
        if body is None:
            return
        try:
            p = resolve_evalset_path(body.get("path", ""))
            cases = _read_cases(p)
            old_id = str(body.get("id") or "")
            idx = next((i for i, c in enumerate(cases)
                        if str(c.get("id")) == old_id), None)
            if idx is None:
                raise ValueError(f"用例不存在: {old_id}")
            new_case = _validate_case(body.get("case") or {}, cases, exclude_id=old_id)
            cases[idx] = new_case
            save_evalset_cases(p, cases)
        except ValueError as e:                       # noqa: BLE001
            self._json({"error": str(e)}, 400)
            return
        except Exception as e:                        # noqa: BLE001
            self._json({"error": f"请求体非法: {e}"}, 400)
            return
        self._json({"ok": True, "id": new_case["id"]})

    def do_DELETE(self):
        if not self._guard():
            return
        parsed = urlparse(self.path)
        if parsed.path == "/api/cases":
            qs = parse_qs(parsed.query)
            try:
                p = resolve_evalset_path(qs.get("path", [""])[0])
                cases = _read_cases(p)
                cid = qs.get("id", [""])[0]
                kept = [c for c in cases if str(c.get("id")) != cid]
                if len(kept) == len(cases):
                    raise ValueError(f"用例不存在: {cid}")
                save_evalset_cases(p, kept)
            except ValueError as e:                   # noqa: BLE001
                self._json({"error": str(e)}, 400)
                return
            self._json({"ok": True})
            return
        if parsed.path != "/api/projects":
            self._json({"error": "not found"}, 404)
            return
        name = parse_qs(parsed.query).get("name", [""])[0]
        items = load_projects()
        kept = [p for p in items if p["name"] != name]
        if len(kept) == len(items):
            self._json({"error": f"项目不存在: {name}"}, 404)
            return
        save_projects(kept)
        self._json({"ok": True})


def _safe_count(path: str) -> int:
    """显示用计数：空数组返回 0，坏文件返回 -1（下拉显示 ?）。"""
    try:
        return len(_read_cases(Path(path)))
    except Exception:                                     # noqa: BLE001
        return -1


def _safe_datasets(path: str) -> dict[str, int]:
    """显示用：各 dataset 标签的用例数（坏文件返回空字典）。"""
    try:
        return dataset_counts(path)
    except Exception:                                     # noqa: BLE001
        return {}


def _safe_tiers(path: str) -> dict[str, int]:
    """显示用：各场景价值分层的用例数（坏文件返回空字典）。"""
    try:
        return tier_counts(path)
    except Exception:                                     # noqa: BLE001
        return {}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    port = int(os.environ.get("AGENT_EVAL_WEBUI_PORT", "8900"))
    token = current_token()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("=" * 72)
    print(f"Agent 评测控制台 → http://127.0.0.1:{port}  (Ctrl+C 退出)")
    print(f"{TOKEN_HEADER}: {token}")
    print("请把上面的 Token 粘贴到页面顶部输入框；所有 API 请求都会校验该 Token。")
    print("=" * 72, flush=True)
    log.info("WebUI 启动 port=%s（Token 仅打印到本终端，不写入日志/页面）", port)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
