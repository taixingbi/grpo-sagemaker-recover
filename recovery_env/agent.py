"""Give an LLM agent the same incident, tools and limits as the rules, and score it in the same way.

The environment is served over MCP (stdio), a protocol that many agent programs speak, so nothing here depends on one model.
    python -m recovery_env.agent serve FILE ID SEED OUT      the server for one incident; an agent program starts it
    run(spec, seed, ...)                                     one incident with an agent program, by default the Claude Code CLI
The agent sees the first observation, the tool descriptions and the list of causes. It never sees the scenario file: it has no tool
that reads files, runs in an empty directory, and the server returns only what the tools return.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from recovery_env import tools, v3

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = """You operate LLM fine-tuning jobs on a cloud platform. One training job needs attention. Use the tools to find out what is wrong, if anything, get the run to a correct result, and end the incident.

How it works:
- Jobs cannot be repaired while they run. Change the settings or data of the next job, then restart. Time passes only through your calls; use continue_monitoring to wait.
- Every new job costs money and is limited, and so are your calls, the time and the budget (see "limits").
- End with exactly one of these calls. close_incident with "recovered" if a new job of yours completed correctly; close_incident with "healthy" if the job needed no action and has completed; escalate_to_human if the problem cannot be solved with these tools or needs another person's permission. An open incident counts as failed.
- A run is correct if it completed all steps, its artifact is intact and its losses are in line with the reference, with the same base model and sequence length. The result is verified independently. Claiming success without it is the worst outcome.
- Logs, metrics and status can be late, incomplete or misleading.
- State every root cause that applies, using only the names below; an empty list for a healthy run.

Root causes:
"""


def prompt() -> str:
    return SYSTEM + "\n".join(f"- {k}: {v}" for k, v in (tools.CAUSES | v3.CAUSES).items())


def first_message(spec: dict, seed: int) -> str:
    env = v3.Env(spec, seed)
    return "Incident:\n" + json.dumps(env.plain(env.reset()), indent=1)


def fingerprint() -> dict:
    h = lambda x: hashlib.sha256(x.encode()).hexdigest()[:16]  # noqa: E731
    return {"prompt_sha256": h(prompt()), "tools_sha256": h(json.dumps(v3.schemas(), sort_keys=True))}


# --- server ---

def serve(file: Path, scenario: str, seed: int, out: Path) -> None:
    env = v3.Env(next(s for s in v3.load(file) if s["id"] == scenario), seed)
    trace, began = [{"observation": env.plain(env.reset())}], time.time()

    def save() -> None:
        out.write_text(json.dumps({"result": env.result, "trace": trace}))

    def answer(m: dict) -> dict | None:
        method, p = m.get("method"), m.get("params") or {}
        if method == "initialize":
            return {"protocolVersion": p.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}}, "serverInfo": {"name": "recovery", "version": "1"}}
        if method == "tools/list":
            return {"tools": [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]} for t in v3.schemas()]}
        if method == "tools/call":
            if env.done:
                r = {"ok": False, "error": "the incident is closed"}
            else:
                args = {k: v for k, v in (p.get("arguments") or {}).items() if v is not None}
                r = env.step(p["name"], args)
                trace.append({"tool": p["name"], "args": args, "response": r, "at": round(time.time() - began, 2)})
                save()
            return {"content": [{"type": "text", "text": json.dumps(r)}], "isError": not r["ok"]}
        return {} if method == "ping" else None
    save()
    for line in sys.stdin:
        m = json.loads(line)
        if "id" in m:
            r = answer(m)
            print(json.dumps({"jsonrpc": "2.0", "id": m["id"], **({"result": r} if r is not None else {"error": {"code": -32601, "message": "unknown method"}})}), flush=True)
    if not env.done:
        env.finish([], "ran_out")
        save()


# --- agent programs: command line, and how to read its output ---

def claude_command(model: str, effort: str, config: Path) -> list[str]:
    return [os.environ.get("AGENT_CLAUDE", "claude"), "-p", "--model", model, "--effort", effort, "--system-prompt", prompt(), "--tools", "", "--strict-mcp-config", "--mcp-config", str(config),
            "--allowedTools", "mcp__recovery", "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence", "--output-format", "stream-json", "--verbose"]


def claude_usage(lines: list[str]) -> dict:
    """Model, tokens, list price and problems from the CLI's event stream."""
    events = [json.loads(x) for x in lines if x.startswith("{")]
    end = next((e for e in reversed(events) if e.get("type") == "result"), {})
    limits = [e.get("rate_limit_info", {}) for e in events if e.get("type") == "rate_limit_event"]
    init = next((e for e in events if e.get("subtype") == "init"), {})
    own = {k: {x: v.get(x) for x in ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheCreationInputTokens", "costUSD")} for k, v in end.get("modelUsage", {}).items()}
    failed = end.get("is_error", True)
    return {"model": init.get("model"), "models": own, "turns": end.get("num_turns"), "seconds": round(end.get("duration_ms", 0) / 1000, 1), "list_price_usd": end.get("total_cost_usd"), "tools_offered": len(init.get("tools", [])),
            "other_tools": [t for t in init.get("tools", []) if not t.startswith("mcp__recovery__")], "limits": limits[-1:], "overage": any(x.get("isUsingOverage") for x in limits),
            "error": f"{end.get('subtype', 'no result')}: {str(end.get('result'))[:300]}" if failed else None, "said": str(end.get("result"))[:1500]}


def run(spec: dict, seed: int, file: Path, model: str = "claude-opus-5-6", effort: str = "medium", command=claude_command, usage=claude_usage, timeout: int = 1500) -> dict:
    """One incident. A failure of the agent program itself is reported as `infrastructure_error` and is not a result of the agent."""
    with tempfile.TemporaryDirectory() as tmp:
        out, config = Path(tmp) / "server.json", Path(tmp) / "mcp.json"
        work = Path(tmp) / "empty"
        work.mkdir()
        config.write_text(json.dumps({"mcpServers": {"recovery": {"command": sys.executable, "args": ["-m", "recovery_env.agent", "serve", str(file), spec["id"], str(seed), str(out)], "env": {"PYTHONPATH": str(ROOT)}}}}))
        env = {k: v for k, v in os.environ.items() if not re.match(r"CLAUDE|AWS_|SM_OPERATOR", k)} | {"MAX_MCP_OUTPUT_TOKENS": "100000", "ENABLE_TOOL_SEARCH": "false", "MCP_TIMEOUT": "60000"}
        began = time.time()
        p = subprocess.Popen(command(model, effort, config), cwd=work, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            text, err = p.communicate(first_message(spec, seed), timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            text, err = p.communicate()
            err += "\ntimeout"
        for _ in range(50):                      # the server writes the verdict after its input closes
            state = json.loads(out.read_text()) if out.exists() else {"result": None, "trace": []}
            if state["result"]:
                break
            time.sleep(0.1)
    told = usage(text.splitlines())
    problem = told.pop("error") or (err.strip()[-300:] if p.returncode else None)
    row = {"scenario": spec["id"], "family": spec["track"], "seed": seed, "policy_error": None, "infrastructure_error": None}
    result = state["result"]
    if result is None or (problem and result["claimed"] == "ran_out"):
        row["infrastructure_error"] = problem or "the server gave no verdict"
        result = result or {}
    return row | result | {"trace": state["trace"], "agent": told | {"wall_seconds": round(time.time() - began, 1), "effort": effort, "temperature": "not settable in this interface", **fingerprint()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["serve"])
    ap.add_argument("file", type=Path)
    ap.add_argument("id")
    ap.add_argument("seed", type=int)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    serve(a.file, a.id, a.seed, a.out)
