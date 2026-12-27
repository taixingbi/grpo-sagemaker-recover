"""Stands in for an agent program: speaks MCP to the server named in the config and plays a rule policy, or misbehaves."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recovery_env import rules_revised  # noqa: E402

config, mode = sys.argv[1:3]
if mode == "crash":
    sys.exit("no network")
c = json.loads(Path(config).read_text())["mcpServers"]["recovery"]
p = subprocess.Popen([c["command"], *c["args"]], env=c["env"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
n = 0


def rpc(method, **params):
    global n
    n += 1
    print(json.dumps({"jsonrpc": "2.0", "id": n, "method": method, "params": params}), file=p.stdin, flush=True)
    return json.loads(p.stdout.readline())["result"]


def call(tool, **args):
    r = json.loads(rpc("tools/call", name=tool, arguments=args)["content"][0]["text"])
    if r.get("error") == "the incident is closed":
        raise SystemExit
    return r


rpc("initialize")
offered = rpc("tools/list")["tools"]
text = sys.stdin.read()
if mode == "rules":
    rules_revised.policy(json.loads(text[text.index("{"):]), call)
elif mode == "bad_calls":
    call("no_such_tool")
    call("verify_checkpoint", step="last")
    call("close_incident", root_causes=["not_a_cause"], resolution="recovered")
    call("close_incident", root_causes=[], resolution="recovered")      # a false claim
p.stdin.close()
p.wait()
print(json.dumps({"type": "result", "is_error": False, "num_turns": n, "result": f"{len(offered)} tools"}))
