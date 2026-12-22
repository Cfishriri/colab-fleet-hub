"""Local settings for the official Colab CLI. No credential file is read by the hub."""
from __future__ import annotations

from collections import Counter
from getpass import getpass
from importlib import resources
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .models import external_path, proxy_display, validate_id


def profile_options(args, current=None, *, root=None):
    mode = args.colab_auth or getattr(current, "colab_auth_mode", "oauth2")
    profile = (root or Path.home()/".colab_hub")/"profiles"/validate_id(args.alias, "account alias")
    config, adc = args.colab_config, args.colab_adc_file
    if mode == "adc":
        config = config or (current.colab_config if current and current.colab_auth_mode == mode else "") or str(profile/"sessions.json")
        adc = adc or getattr(current, "colab_adc_file", "") or str(profile/"adc_credentials.json")
    elif adc:
        raise ValueError("--colab-adc-file requires --colab-auth adc")
    elif current and current.colab_auth_mode != mode:
        config, adc = config or "", ""
    if config:
        config = str(external_path(config))
    if adc:
        adc = str(external_path(adc))
    options = dict(colab_config=config, colab_auth_mode=mode, colab_adc_file=adc, proxy_url=args.proxy_url)
    return {k: v for k, v in options.items() if v is not None}


def configured(account):
    return account.status == "active" and bool(account.colab_config or account.colab_adc_file or account.cli_synced_at)


def warnings(accounts):
    active = [a for a in accounts if a["status"] == "active" and any(
        a.get(key) for key in ("colab_config", "colab_adc_file", "cli_synced_at"))]
    result = []
    if sum(a.get("colab_auth_mode", "oauth2") == "oauth2" for a in active) > 1:
        result.append("多个 CLI 账号共享系统 Keyring，登录会互相覆盖。新账号请用 adc 独立凭据。")
    routes = Counter(a.get("proxy_url", "").replace("<redacted>@", "").lower() for a in active)
    if any(n > 1 for n in routes.values()):
        result.append("多个账号共用同一代理出口或系统网络。需要网络隔离时，请核对各自的本地代理端口与 --proxy-url。")
    return result


def proxy_env(account):
    if not account or not account.proxy_url:
        return {}
    url = account.proxy_url
    if "<redacted>@" in url:
        # Never persist proxy userinfo: a secret manager may supply it at runtime only.
        url = os.getenv("COLAB_HUB_PROXY_" + account.alias, "")
        if "<redacted>@" in url or proxy_display(url) != account.proxy_url:
            raise ValueError("inject the matching authenticated proxy via COLAB_HUB_PROXY_<alias>")
    return {k: url for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")}


def _client_config():
    # The official CLI package can be installed in this interpreter or as an isolated uv tool.
    try:
        resource = resources.files("colab_cli").joinpath("oauth_config.json")
    except ModuleNotFoundError:
        # Explorer may not inherit the shell's uv PATH when starting the Windows launcher.
        root = Path(os.environ["APPDATA"])/"uv"/"tools" if os.name == "nt" else None
        if not root or not (root/"google-colab-cli").is_dir() or os.getenv("UV_TOOL_DIR"):
            root = Path(subprocess.run(["uv", "tool", "dir"], capture_output=True, text=True,
                                       check=True, timeout=10).stdout.strip())
        resource, = (root/"google-colab-cli").glob("**/site-packages/colab_cli/oauth_config.json")
    return json.loads(resource.read_text(encoding="utf8"))


def begin_consent(account):
    from google_auth_oauthlib.flow import InstalledAppFlow
    scopes = ["openid", "https://www.googleapis.com/auth/userinfo.email",
              "https://www.googleapis.com/auth/cloud-platform", "https://www.googleapis.com/auth/colaboratory"]
    flow = InstalledAppFlow.from_client_config(_client_config(), scopes=scopes, autogenerate_code_verifier=True)
    flow.redirect_uri = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
    if routes := proxy_env(account):
        flow.oauth2session.trust_env = False
        flow.oauth2session.proxies.update(http=routes["HTTP_PROXY"], https=routes["HTTPS_PROXY"])
    url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    return flow, url


def _authorize(account):
    flow, url = begin_consent(account)
    print("Authorize this account in a browser:\n" + url, file=sys.stderr)
    code = getpass("Authorization code (hidden): ").strip()
    return exchange_code(flow, code)


def exchange_code(flow, code):
    flow.oauth2session.scope = None
    response = flow.fetch_token(code=code, timeout=45)
    if "https://www.googleapis.com/auth/colaboratory" not in response.get("scope", ""):
        raise ValueError("Colab scope not granted")
    c = flow.credentials
    if not c.refresh_token:
        raise ValueError("missing refresh credential")
    return dict(type="authorized_user", client_id=c.client_id, client_secret=c.client_secret,
                refresh_token=c.refresh_token)


def _owner_only(path):
    if os.name == "nt":
        # Strip inherited and explicit access on the NEW empty file before writing any data.
        script = r"""$ErrorActionPreference='Stop'
$p = $env:COLAB_HUB_ACL_FILE
$me = [Security.Principal.WindowsIdentity]::GetCurrent().User
$acl = New-Object Security.AccessControl.FileSecurity
$acl.SetOwner($me)
$acl.SetAccessRuleProtection($true, $false)
$acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($me,'FullControl','Allow'))
Set-Acl -LiteralPath $p -AclObject $acl
$acl = Get-Acl -LiteralPath $p
$rules = $acl.GetAccessRules($true,$true,[Security.Principal.SecurityIdentifier])
if (!$acl.AreAccessRulesProtected -or $rules.Count -ne 1 -or $rules[0].IdentityReference -ne $me) {exit 1}
"""
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                       env={**os.environ, "COLAB_HUB_ACL_FILE": str(path)}, check=True, capture_output=True, timeout=20)
    else:
        path.chmod(0o600)
        if path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
            raise PermissionError("ADC permissions not private")


def login(account):
    """Explicit interactive login, never called from a watcher, HTTP handler or sync."""
    if account.colab_auth_mode != "adc" or not sys.stdin.isatty() or not sys.stderr.isatty():
        raise ValueError("login requires a human terminal and an ADC account")
    return save_adc(account, lambda: _authorize(account))


def save_adc(account, authorize):
    if account.colab_auth_mode != "adc" or account.status != "active":
        raise ValueError("expected an active ADC account")
    path = external_path(account.colab_adc_file)
    if path.exists() or path.is_symlink():
        raise ValueError("ADC already exists; choose a fresh isolated profile")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name != "nt" and (path.parent.stat().st_uid != os.getuid() or path.parent.stat().st_mode & 0o077):
        raise ValueError("ADC directory must be private (0700)")
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            _owner_only(tmp)
            data = authorize()
            tmp.write_text(json.dumps(data), encoding="utf8")
            os.link(tmp, path)  # atomic, fails rather than replacing an existing profile
        finally:
            tmp.unlink(missing_ok=True)
    except Exception:
        raise RuntimeError("ADC login failed; check CLI package, login extras, consent and local file permissions") from None
    return {"alias": account.alias, "auth_mode": "adc", "ok": True}
