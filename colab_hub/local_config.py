"""Non-secret loopback preferences. Only the default profile uses the OS credential vault."""
from contextlib import contextmanager
from getpass import GetPassWarning, getpass
import os
from pathlib import Path
import sys
import warnings

from .hf_store import parse_repo
from .ledger import _atomic_json, _read_json
from .models import redact


VAULT_KEY = ('colab-fleet-hub', 'hf_token')


def default_root():
    return Path.home()/'.colab_hub'


def _keyring():
    import keyring
    # Never allow third-party plaintext/fallback backends to store the token.
    backend = keyring.get_keyring()
    if type(backend).__module__ not in {'keyring.backends.Windows', 'keyring.backends.macOS',
                                        'keyring.backends.SecretService', 'keyring.backends.kwallet',
                                        'keyring.backends.libsecret'}:
        raise RuntimeError('OS credential vault unavailable')
    return keyring


def _prompt_token():
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise ValueError('a human terminal is required for --save-token')
    with warnings.catch_warnings():
        warnings.simplefilter('error', GetPassWarning)  # never fall back to an echoed prompt
        return getpass('HF write token (hidden, saved to OS credential vault): ').strip()


def _token(use_vault):
    if os.getenv('HF_TOKEN') or not use_vault:
        return os.getenv('HF_TOKEN')
    try:
        return _keyring().get_password(*VAULT_KEY)
    except Exception:
        return None


def _settings(repo_id, repo_type, port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError('invalid dashboard port')
    if repo_id:
        repo_type, repo_id = parse_repo(repo_id, repo_type)
        if redact(repo_id) != repo_id:
            raise ValueError('invalid repository name')
    elif repo_id not in ('', None) or repo_type not in ('dataset', 'model', None):
        raise ValueError('invalid connection settings')
    return dict(hf_repo_id=repo_id, hf_repo_type=repo_type, host='127.0.0.1', port=port)


def resolve(args):
    root = Path(args.root).expanduser().resolve()
    default = root == default_root().resolve()
    path = root/'hub.local.json'
    config = args.command == 'config'
    saved = _read_json(path, {}) if default or config else {}
    if not isinstance(saved, dict):
        raise ValueError('invalid connection settings')
    repo_id = args.hf_repo_id or saved.get('hf_repo_id')
    kind = args.hf_repo_type or (saved.get('hf_repo_type') if not args.hf_repo_id else None)
    prefs = _settings(repo_id, kind, saved.get('port', 8765))
    if config and args.action == 'set':
        if not repo_id:
            raise ValueError('--hf-repo-id is required')
        if args.save_token:
            if not default:
                raise ValueError('the OS vault is reserved for the default profile')
            token = _prompt_token()
            if not token:
                raise ValueError('empty token')
            try:
                _keyring().set_password(*VAULT_KEY, token)
            except Exception:
                raise RuntimeError('unable to save to the system credential vault; install keyring or use HF_TOKEN') from None
        _atomic_json(path, prefs)
    if config:
        return dict(prefs, token_configured=bool(_token(default)))
    args.root, args.hf_repo_id, args.hf_repo_type = root, prefs['hf_repo_id'], prefs['hf_repo_type']
    if hasattr(args, 'port') and args.port is None:
        args.port = prefs['port']


@contextmanager
def runtime_token(args):
    """Limit vault injection to the command lifetime, including the dashboard's worker threads."""
    inject = (args.hf_repo_id and not os.getenv('HF_TOKEN') and args.root == default_root().resolve())
    if inject:
        token = _token(True)
        if not token:
            raise ValueError('configure HF_TOKEN or use config set --save-token')
        os.environ['HF_TOKEN'] = token
    try:
        yield
    except Exception as exc:
        if inject and token in str(exc):
            raise RuntimeError('credentialed operation failed') from None
        raise
    finally:
        if inject:
            os.environ.pop('HF_TOKEN', None)
