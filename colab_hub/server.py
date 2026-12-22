"""Read-only loopback dashboard. Queue authorization deliberately remains an explicit CLI operation."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlparse

from .ledger import LedgerError
from .models import redact, validate_id


HTML = r'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Colab Hub 多号多卡控制面</title>
<style>
:root{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;color:#142d37;background:#f4f7f8;font-variant-numeric:tabular-nums;--line:#d6e0e3;--dim:#4d6571;--accent:#007466}
*{box-sizing:border-box}body{max-width:1460px;margin:auto;padding:28px clamp(14px,4vw,60px)}header,.row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:clamp(22px,3vw,30px);letter-spacing:-.02em;margin:0}h2{font-size:19px;margin:32px 0 10px}p{margin:8px 0}small,.dim{font-size:14px;color:var(--dim)}
section{background:white;border:1px solid var(--line);border-radius:8px;overflow:auto}article{display:grid;grid-template-columns:1.2fr 1.1fr 1fr;gap:26px;padding:20px;align-items:center;overflow-wrap:anywhere}article+article,tr+tr{border-top:1px solid var(--line)}
progress{width:100%;height:12px;accent-color:var(--accent)}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:12px 16px;text-align:left}th{font-weight:500;color:var(--dim);background:#e8eff1}button,select{font:inherit;border:1px solid #9aafb6;border-radius:5px;padding:6px 12px;color:#143847;background:white}button{cursor:pointer}button:hover{background:#eaf5f3}button:focus-visible,select:focus-visible{outline:3px solid #007466;outline-offset:3px}button:disabled{opacity:.55;cursor:not-allowed}
.white,.black{border-radius:4px;padding:3px 7px;margin-right:8px;font-size:13px}.white{background:#e1efff;color:#124c86}.black{color:white;background:#25343b}.warn{color:#98420b}.ok{color:var(--accent)}.empty{padding:22px;color:var(--dim)}#error{color:#9e3f09}#copied{min-height:1.5em}::selection{background:#b4ece3}
@media(max-width:820px){article{grid-template-columns:1fr;gap:12px;padding:15px}body{padding-top:16px}td,th{padding:10px}}
</style></head><body><header><h1>Colab Hub 多号多卡控制面</h1><div><span id="clock" class="dim"></span> <button id="refresh">刷新</button></div></header>
<p id="error" role="alert"></p><h2>实验进度</h2><section id="progress"><div class="empty">正在读取心跳…</div></section>
<h2>账号台账</h2><section id="accounts"></section><div class="row"><h2>队列与租约</h2><label>引导账号 <select id="alias" aria-label="引导账号"></select></label></div>
<section id="tasks"></section><p id="copied" role="status" class="dim">复制只生成引导代码，不会授权或启动任务。</p>
<pre id="fallback"></pre><script>
const el=id=>document.getElementById(id), esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const bj=x=>x?new Date(x).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai',hour12:false}):'—';
const num=x=>x==null?'—':Number(x).toFixed(1), gib=x=>x?num(x/2**30):'—';
const countdown=x=>x?.at?`<span data-end="${esc(x.at)}"></span>`:'—';
const table=(cols,rows,empty)=>rows.length?`<table><thead><tr>${cols.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table>`:`<div class="empty">${empty}</div>`;
function tick(){el('clock').textContent='北京时间 '+bj(Date.now());document.querySelectorAll('[data-end]').forEach(x=>{let s=Math.max(0,Math.floor((Date.parse(x.dataset.end)-Date.now())/1000));x.textContent=s?`${Math.floor(s/3600)} 时 ${Math.floor(s/60)%60} 分 ${s%60} 秒`:'已到期';x.className=s<3600?'warn':''})}
function render(d){let selected=el('alias').value;
 el('alias').innerHTML=d.accounts.filter(a=>a.status==='active').map(a=>`<option>${esc(a.alias)}</option>`).join('');
 if([...el('alias').options].some(o=>o.value===selected))el('alias').value=selected;
 el('accounts').innerHTML=table(['账号','状态 / 任务','接入时间','质保起止（北京时间）','3 天质保剩余','积分备注'],d.accounts.map(a=>`<tr><td><span class="${a.type}">${a.type==='black'?'黑号':'白号'}</span>${esc(a.alias)}</td><td>${esc(a.status)} · ${esc(a.current_task_id||'空闲')}</td><td>${bj(a.connected_at)}</td><td>${bj(a.warranty_start_at)}<br>${bj(a.warranty_end_at)}</td><td>${countdown(a.warranty)}</td><td>${esc(a.balance_note||'—')}</td></tr>`),'尚未登记账号。用 accounts add 登记白号或黑号。');
 el('progress').innerHTML=d.tasks.filter(t=>d.progress[t.task_id].lease.lease_id).map(t=>{const p=d.progress[t.task_id],h=p.heartbeat;return `<article><div><div class="row"><strong>${esc(t.task_id)}</strong><span>${p.done} / ${p.total||'—'} ${t.kind==='eval'?'块':'步'}</span></div><progress aria-label="任务完成度" value="${p.fraction}" max="1"></progress><small>${esc(h.hardware?.gpu_name)} · ${esc(p.lease.account_alias)} · ${p.stale&&p.lease.state==='running'?'<b class="warn">心跳过期</b>':esc(t.status)}</small></div><div>预计完成　${bj(p.eta?.at)}<br>22.5h 会话余量　${countdown(p.session)}<br>黑号质保剩余　${countdown(p.warranty)}</div><div class="dim">单步 / 块 ${num(h.step_seconds)} s　持久步 ${esc(h.durable_step)}<br>训练 / 采样峰值 ${gib(h.train_peak_bytes)} / ${gib(h.sample_peak_bytes)} GiB<br>同步 ${esc(h.sync_state)} · ${num(h.last_sync_seconds)} s<br>心跳 ${bj(h.updated_at)}</div></article>`}).join('')||'<div class="empty">暂无运行记录。任务需要先明确授权，再由手动连接的运行时认领。</div>';
 el('tasks').innerHTML=table(['任务 / 分片','状态','优先级','授权','租约 / 代次','到期时间','Colab'],d.tasks.map(t=>{let l=d.progress[t.task_id].lease;return `<tr><td>${esc(t.task_id)} · ${esc(t.shard||t.arm||t.kind)}</td><td>${esc(t.status)}</td><td>${t.priority}</td><td>${t.authorized?'已授权':'未授权'}</td><td>${esc(l.worker_id)} / ${esc(l.fencing_token)}</td><td>${bj(l.expires_at)}</td><td><button data-task="${esc(t.task_id)}" ${el('alias').value?'':'disabled'}>复制引导代码</button></td></tr>`}),'尚未添加任务。用 queue add 导入任务规格。');tick()}
async function load(){el('refresh').disabled=true;try{const r=await fetch('/api/v1/status');if(!r.ok)throw Error();render(await r.json());el('error').textContent=''}catch{el('error').textContent='读取失败，正在显示上次快照。请检查网络与 HF 私有仓库权限。'}finally{el('refresh').disabled=false}}
el('tasks').onclick=async e=>{const t=e.target.dataset.task;if(!t)return;try{const r=await fetch('/api/v1/bootstrap/'+encodeURIComponent(t)+'?account='+encodeURIComponent(el('alias').value));if(!r.ok)throw Error();let s=(await r.json()).script;el('fallback').textContent='';try{await navigator.clipboard.writeText(s);el('copied').textContent='已复制。请在完成环境准备的 Colab 窗口中手动执行。'}catch{el('fallback').textContent=s;el('copied').textContent='浏览器未允许剪贴板写入，请手动复制下方代码。'}}catch{el('copied').textContent='生成失败，请刷新并核对账号。'}};
el('refresh').onclick=load;load();setInterval(load,30000);setInterval(tick,1000);
</script></body></html>'''


def bootstrap_payload(ledger, task_id, alias=None, worker_id=None):
    task = ledger.get_task(task_id)
    repo = ledger.store.repo_id if ledger.store else "${HF_REPO_ID}"
    account = ledger.get_account(alias) if alias else None
    args = ["--task-id", task.task_id]
    if account:
        args += ["--account-alias", account.alias]
    if worker_id:
        args += ["--worker-id", validate_id(worker_id)]
    script = ("import os, subprocess, sys\nfrom google.colab import userdata\n"
              f"cmd = [sys.executable, str(script.with_name('w2s_colab_bootstrap.py')), *{args!r}]\n"
              f"subprocess.run(cmd, env={{**runtime_env(), 'HF_REPO_ID': {repo!r}, "
              f"'COLAB_ACCOUNT_TYPE': {account.type if account else '${ACCOUNT_TYPE}'!r}, "
              "'HF_TOKEN': userdata.get('HF_TOKEN')}, check=True)")
    return dict(task_id=task_id, authorized=task.authorized, args=dict(task_id=task_id, hf_repo_id=repo,
                account_alias=alias, worker_id=worker_id), script=script, command="python scripts/w2s_colab_bootstrap.py "+" ".join(args))


def make_handler(ledger):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def reply(self, value, status=200, *, html=False):
            data = (value if html else json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)).encode()
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if html else "application/json")+"; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
                return self.reply({"error_code": "invalid_host"}, 403)
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/")
            try:
                if not route:
                    return self.reply(HTML, html=True)
                if route.startswith("/api/v1/bootstrap/"):
                    alias = parse_qs(parsed.query).get("account", [None])[0]
                    return self.reply(bootstrap_payload(ledger, route.rsplit("/", 1)[-1], alias))
                if route == "/api/v1/status":
                    return self.reply(ledger.read_status())
                if route in {"/api/v1/"+k for k in ("accounts", "tasks", "leases", "workers", "progress", "events")}:
                    key = route.rsplit("/", 1)[-1]
                    return self.reply({key: ledger.read_status()[key]})
                return self.reply({"error_code": "not_found"}, 404)
            except LedgerError as exc:
                return self.reply({"error_code": "ledger_error", "message": redact(exc)}, 404)
            except Exception:
                return self.reply({"error_code": "sync_failed"}, 503)
    return Handler


def serve(ledger, host="127.0.0.1", port=8765):
    if host != "127.0.0.1":
        raise ValueError("dashboard requires 127.0.0.1")
    with ThreadingHTTPServer((host, port), make_handler(ledger)) as server:
        server.serve_forever()
