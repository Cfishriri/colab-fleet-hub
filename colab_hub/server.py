"""Loopback dashboard with explicit local CLI controls. Queue authorization deliberately remains an explicit CLI operation."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import parse_qs, urlparse

from . import colab_cli
from .ledger import LedgerError
from .watcher import GPUWatcherManager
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
.controls,.actions{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.controls{padding:14px 0}.controls input{width:5.5em;font:inherit;border:1px solid #9aafb6;border-radius:5px;padding:5px}.actions button{font-size:14px;padding:5px 9px}.actions{flex-wrap:nowrap}.primary{background:var(--accent);border-color:var(--accent);color:white}.primary:hover{background:#005e53}.badge{display:inline-block;background:#e8eff1;padding:2px 8px;border-radius:4px}.badge.ok{background:#e2f5ee}.notice:not(:empty){border-left:3px solid #b07030;padding:6px 12px;color:#774219;background:#fff5e3;margin:10px 0;white-space:pre-line}.metric{text-align:right}#accounts td,#accounts th{padding:12px}#accounts small{display:block}#accounts td:first-child{position:sticky;left:0;background:white}#accounts th:first-child{position:sticky;left:0}.note{max-width:230px;white-space:normal;overflow-wrap:anywhere}
@media(max-width:820px){#accounts td:first-child,#accounts th:first-child{position:static}.controls select{max-width:62vw}.notice{overflow-wrap:anywhere}article{grid-template-columns:1fr;gap:12px;padding:15px}body{padding-top:16px}td,th{padding:10px}}
</style></head><body><header><h1>Colab Hub 多号多卡控制面</h1><div><span id="clock" class="dim"></span> <button id="refresh">刷新</button></div></header>
<p id="error" role="alert"></p><h2>实验进度</h2><section id="progress"><div class="empty">正在读取心跳…</div></section>
<h2>账号台账</h2><div class="notice" role="status" id="warnings"></div><section id="accounts"></section>
<h2>等卡监控</h2><p class="dim">按顺序申请，最多 20 轮。分配后停止等待，可能立即计费，不自动启动实验。停止蹲卡不会释放已分配的会话。</p>
<div class="controls"><label>账号 <select id="watchAlias"></select></label>
<label>卡型顺位 <select id="gpuOrder"><option value="H100,G4,A100">H100 → G4 → A100</option><option>H100</option><option>G4</option><option>A100</option><option>L4</option></select></label>
<label>间隔 <input id="minutes" type="number" min="3" max="1440" value="12" required> 分钟</label>
<button data-action="watch/start" class="primary">开始蹲卡</button><button data-action="watch/stop">停止蹲卡</button><button data-action="sync">刷新余额</button></div>
<p id="actionNote" role="status" class="dim"></p><section id="watch"></section><div class="row"><h2>队列与租约</h2><label>引导账号 <select id="alias" aria-label="引导账号"></select></label></div>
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
 const current=el('watchAlias').value;
 el('watchAlias').innerHTML=el('alias').innerHTML;
 if([...el('watchAlias').options].some(o=>o.value===current))el('watchAlias').value=current;
 el('warnings').textContent=(d.warnings||[]).join('\n');
 el('accounts').innerHTML=table(['账号 / 绑定任务','CLI 余额 (CU)','扣费 (CU/h)','在线会话 / 同步时间','接入时间 / 3 天质保剩余','积分备注','操作'],d.accounts.map(a=>{
   const sessions=(a.cli_active_sessions||[]).map(s=>`${esc(s.orphan?'[?] 未绑定':s.name)} · ${esc(s.hardware)}`).join('<br>');
   const buttons=a.status==='active'?`<div class="actions" data-alias="${esc(a.alias)}"><button data-action="watch/start">开始蹲卡</button><button data-action="watch/stop">停止蹲卡</button><button data-action="sync">刷新余额</button></div>`:'—';
   return `<tr><td><span class="${a.type}">${a.type==='black'?'黑号':'白号'}</span>${esc(a.alias)}<small>${esc(a.status)} · ${esc(a.current_task_id||'空闲')}</small><small>${esc(a.colab_auth_mode||'oauth2')} · ${esc(a.proxy_url||'系统网络')}</small></td>
   <td class="metric">${cu(a.cli_balance_cu)}</td><td class="metric">${cu(a.cli_rate_per_hour)}</td><td>${sessions||(a.cli_synced_at?'0 个会话':'—')}<small>${bj(a.cli_synced_at)}</small></td>
   <td>${bj(a.connected_at)}<small>${countdown(a.warranty)}</small>${a.warranty_end_at?`<small>质保起止（北京时间）<br>${bj(a.warranty_start_at)}<br>${bj(a.warranty_end_at)}</small>`:''}</td><td class="note">${esc(a.balance_note||'—')}</td><td>${buttons}</td></tr>`
 }),'尚未登记账号。用 accounts add 登记白号或黑号。');
 updateButtons();
 el('progress').innerHTML=d.tasks.filter(t=>d.progress[t.task_id].lease.lease_id).map(t=>{const p=d.progress[t.task_id],h=p.heartbeat;return `<article><div><div class="row"><strong>${esc(t.task_id)}</strong><span>${p.done} / ${p.total||'—'} ${t.kind==='eval'?'块':'步'}</span></div><progress aria-label="任务完成度" value="${p.fraction}" max="1"></progress><small>${esc(h.hardware?.gpu_name)} · ${esc(p.lease.account_alias)} · ${p.stale&&p.lease.state==='running'?'<b class="warn">心跳过期</b>':esc(t.status)}</small></div><div>预计完成　${bj(p.eta?.at)}<br>22.5h 会话余量　${countdown(p.session)}<br>黑号质保剩余　${countdown(p.warranty)}</div><div class="dim">单步 / 块 ${num(h.step_seconds)} s　持久步 ${esc(h.durable_step)}<br>训练 / 采样峰值 ${gib(h.train_peak_bytes)} / ${gib(h.sample_peak_bytes)} GiB<br>同步 ${esc(h.sync_state)} · ${num(h.last_sync_seconds)} s<br>心跳 ${bj(h.updated_at)}</div></article>`}).join('')||'<div class="empty">暂无运行记录。任务需要先明确授权，再由手动连接的运行时认领。</div>';
 el('tasks').innerHTML=table(['任务 / 分片','状态','优先级','授权','租约 / 代次','到期时间','Colab'],d.tasks.map(t=>{let l=d.progress[t.task_id].lease;return `<tr><td>${esc(t.task_id)} · ${esc(t.shard||t.arm||t.kind)}</td><td>${esc(t.status)}</td><td>${t.priority}</td><td>${t.authorized?'已授权':'未授权'}</td><td>${esc(l.worker_id)} / ${esc(l.fencing_token)}</td><td>${bj(l.expires_at)}</td><td><button data-task="${esc(t.task_id)}" ${el('alias').value?'':'disabled'}>复制引导代码</button></td></tr>`}),'尚未添加任务。用 queue add 导入任务规格。');tick()}
async function load(){el('refresh').disabled=true;try{const r=await fetch('/api/v1/status');if(!r.ok)throw Error();render(await r.json());el('error').textContent=''}catch{el('error').textContent='读取失败，正在显示上次快照。请检查网络与 HF 私有仓库权限。'}finally{el('refresh').disabled=false}}
el('tasks').onclick=async e=>{const t=e.target.dataset.task;if(!t)return;try{const r=await fetch('/api/v1/bootstrap/'+encodeURIComponent(t)+'?account='+encodeURIComponent(el('alias').value));if(!r.ok)throw Error();let s=(await r.json()).script;el('fallback').textContent='';try{await navigator.clipboard.writeText(s);el('copied').textContent='已复制。请在完成环境准备的 Colab 窗口中手动执行。'}catch{el('fallback').textContent=s;el('copied').textContent='浏览器未允许剪贴板写入，请手动复制下方代码。'}}catch{el('copied').textContent='生成失败，请刷新并核对账号。'}};
const cu=x=>x==null?'—':Number(x).toFixed(2);
let watchers={},pending=false;
const labels={starting:'准备中',checking:'查询会话',requesting:'正在申请',waiting:'等待中',stopping:'正在停止',stopped:'已停止',exhausted:'已达轮次上限',allocated:'已抢到',failed:'失败',503:'503 无库存',412:'412 已达上限',allocated_sync_failed:'已分配，未写入台账'};
const actionAlias=b=>b.closest('[data-alias]')?.dataset.alias||el('watchAlias').value;
function updateButtons(){document.querySelectorAll('[data-action]').forEach(b=>{
 const alias=actionAlias(b),active=['starting','checking','requesting','stopping','waiting'].includes(watchers[alias]?.status);
 b.disabled=pending||!alias||(b.dataset.action==='watch/start'&&active)||(b.dataset.action==='watch/stop'&&!active);
})}
async function watchStatus(){try{
 const r=await fetch('/api/v1/cli/watch');if(!r.ok)throw Error();const d=await r.json();
 watchers=d.watchers;el('warnings').textContent=d.warnings.join('\n');
 el('watch').innerHTML=table(['账号 / 会话','等卡状态','轮次','当前卡型','最近响应','下次尝试（北京时间）','剩余时间'],Object.values(watchers).map(w=>
 `<tr><td>${esc(w.alias)} · ${esc(w.session_name)}</td><td><span class="badge ${w.status==='allocated'?'ok':w.status==='failed'?'warn':''}">${esc(labels[w.status]||w.status)}</span></td><td>${w.round} / ${w.max_rounds}</td><td>${esc(w.current_gpu)}</td><td>${esc(labels[w.last_result]||w.last_result)}</td><td>${bj(w.next_attempt_at)}</td><td>${countdown({at:w.next_attempt_at})}</td></tr>`),'尚未开始蹲卡。选择账号、卡型顺位与间隔后手动开始。');
 updateButtons();tick()
}catch{el('actionNote').textContent='无法刷新等卡状态，请检查本地服务。'}}
el('watchAlias').onchange=updateButtons;
document.addEventListener('click',async e=>{
 const b=e.target.closest('[data-action]');if(!b||pending)return;
 const action=b.dataset.action,alias=actionAlias(b),data={alias};if(!alias)return;
 if(action==='watch/start'){
   if(!el('minutes').reportValidity())return;
   Object.assign(data,{gpus:el('gpuOrder').value.split(','),interval_minutes:Number(el('minutes').value),max_rounds:20});
   if(!confirm(`${alias}：每 ${data.interval_minutes} 分钟按 ${data.gpus.join(' → ')} 顺序申请，最多 20 轮。成功后可能立即扣费，确认开始？`))return;
 }
 pending=true;updateButtons();el('actionNote').textContent='正在处理…';
 try{const r=await fetch('/api/v1/cli/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  let payload=null;try{payload=await r.json()}catch{}
  if(!r.ok)throw Error(payload?.error_code||('HTTP '+r.status));el('actionNote').textContent=alias+' · '+({'sync':'余额与会话已刷新','watch/start':'已开始蹲卡','watch/stop':'已请求停止；正在处理的申请可能仍会成功。'}[action]);
  await watchStatus();if(action==='sync')await load();
 }catch(err){el('actionNote').textContent='操作失败（'+(err?.message||'unknown')+'）：请核对账号配置、登录状态、colab CLI 路径或间隔，再刷新查看。'}finally{pending=false;updateButtons()}
});
el('refresh').onclick=()=>{load();watchStatus()};load();watchStatus();setInterval(load,30000);setInterval(watchStatus,5000);setInterval(tick,1000);
</script></body></html>'''


def bootstrap_payload(ledger, task_id, alias=None, worker_id=None):
    task = ledger.get_task(task_id)
    repo = ledger.store.repo_id if ledger.store else "${HF_REPO_ID}"
    repo_type = ledger.store.repo_type if ledger.store else "${HF_REPO_TYPE}"
    account = ledger.get_account(alias) if alias else None
    args = ["--task-id", task.task_id]
    if account:
        args += ["--account-alias", account.alias]
    if worker_id:
        args += ["--worker-id", validate_id(worker_id)]
    script = ("import os, subprocess, sys\nfrom google.colab import userdata\n"
              f"cmd = [sys.executable, str(script.with_name('w2s_colab_bootstrap.py')), *{args!r}]\n"
              f"subprocess.run(cmd, env={{**runtime_env(), 'HF_REPO_ID': {repo!r}, "
              f"'HF_REPO_TYPE': {repo_type!r}, 'COLAB_ACCOUNT_TYPE': {account.type if account else '${ACCOUNT_TYPE}'!r}, "
              "'HF_TOKEN': userdata.get('HF_TOKEN')}, check=True)")
    return dict(task_id=task_id, authorized=task.authorized, args=dict(task_id=task_id, hf_repo_id=repo, hf_repo_type=repo_type,
                account_alias=alias, worker_id=worker_id), script=script, command="python scripts/w2s_colab_bootstrap.py "+" ".join(args))


def make_handler(ledger, manager=None):
    manager = manager or GPUWatcherManager(ledger)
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

        def _loopback(self):
            hosts = self.headers.get_all("Host", [])
            return (self.client_address[0] == "127.0.0.1" and len(hosts) == 1 and
                    hosts[0].lower() in {h + suffix for h in ("127.0.0.1", "localhost")
                                         for suffix in ("", f":{self.server.server_port}")})

        def do_POST(self):
            origins = self.headers.get_all("Origin", [])
            if (not self._loopback() or (origins and origins != ["http://" + self.headers["Host"]]) or
                    self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
                return self.reply({"error_code": "forbidden_origin"}, 403)
            if self.headers.get_content_type() != "application/json":
                return self.reply({"error_code": "json_required"}, 415)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 8192 or self.headers.get("Transfer-Encoding"):
                    raise ValueError
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError
                if self.path == "/api/v1/cli/watch/start":
                    data = manager.start(**body)
                elif self.path == "/api/v1/cli/watch/stop":
                    data = manager.stop(**body)
                elif self.path == "/api/v1/cli/sync" and not set(body) - {"alias"}:
                    if "alias" in body:
                        validate_id(body["alias"])
                    data = colab_cli.sync(ledger, body.get("alias"), runner=manager.runner)
                else:
                    return self.reply({"error_code": "not_found"}, 404)
                return self.reply(data)
            except (TypeError, ValueError, LedgerError):
                return self.reply({"error_code": "invalid_request"}, 400)
            except colab_cli.ColabError as exc:
                return self.reply({"error_code": exc.error_code}, 502)
            except Exception:
                return self.reply({"error_code": "sync_failed"}, 503)

        def do_GET(self):
            if not self._loopback():
                return self.reply({"error_code": "invalid_host"}, 403)
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/")
            try:
                if not route:
                    return self.reply(HTML, html=True)
                if route.startswith("/api/v1/bootstrap/"):
                    alias = parse_qs(parsed.query).get("account", [None])[0]
                    return self.reply(bootstrap_payload(ledger, route.rsplit("/", 1)[-1], alias))
                if route == "/api/v1/cli/watch":
                    return self.reply(dict(watchers=manager.snapshot(), warnings=ledger.cached_warnings()))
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
    manager = GPUWatcherManager(ledger)
    with ThreadingHTTPServer((host, port), make_handler(ledger, manager)) as server:
        try:
            server.serve_forever()
        finally:
            manager.close()
