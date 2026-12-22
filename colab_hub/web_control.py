"""Local browser operations. No browser-supplied paths, source URLs, credentials or task authority."""
from datetime import timedelta
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock, Thread
from time import monotonic
from types import SimpleNamespace
from urllib.parse import urlsplit

from . import colab_cli, profiles
from .adapters.w2s_latent_opd import stage1a, web_task
from .ledger import AuthorizationError, LedgerError, LIVE
from .models import Account, timestamp, to_jsonable, utc_now, validate_id


def public_account(account):
    row = to_jsonable(account)
    path = row.pop('colab_adc_file', '')
    row.pop('colab_config', None)
    row['adc_ready'] = bool(path and Path(path).is_file())
    row['login_required'] = (row.get('colab_auth_mode') == 'adc' and row['status'] == 'active'
                             and not row['adc_ready'])
    return row


class WebControl:
    def __init__(self, ledger, watcher):
        self.ledger, self.watcher = ledger, watcher
        self._lock = Lock()
        self._consents = {}
        self._launches = {}
        self.actions = {
            'accounts/add': self.add_account, 'accounts/retire': self.retire,
            'cli/login/start': self.login_start, 'cli/login/finish': self.login_finish,
            'cli/watch/start': watcher.start, 'cli/watch/stop': watcher.stop, 'cli/sync': self.sync,
            'cli/stop': self.stop, 'cli/launch': self.launch,
            'tasks/preset/stage1a': lambda **fields: ledger.add_plan(stage1a(**fields)),
            'tasks/add': lambda **fields: ledger.add_task(web_task(**fields)),
            'tasks/activate': lambda task_id: ledger.activate_task(task_id),
            'tasks/pause': ledger.pause_task, 'tasks/cancel': ledger.cancel_task,
            'tasks/requeue': lambda task_id: ledger.requeue_task(task_id),
            'tasks/split-eval': self.split_eval,
            'leases/reclaim': lambda task_id: ledger.reclaim_lease(task_id),
        }

    def split_eval(self, task_id, count=4):
        if type(count) is not int or count < 2:
            raise ValueError('invalid shard count')
        return self.ledger.split_eval(task_id, count)

    def status(self):
        state = self.ledger.read_status()
        state['accounts'] = [public_account(a) for a in state['accounts']]
        store = self.ledger.store
        state['connection'] = dict(healthy=True, hf_repo_id=store.repo_id if store else None,
                                   hf_repo_type=store.repo_type if store else None)
        state['launches'] = self.launches(state['leases'])
        return state

    def add_account(self, alias, type, no_drive=False, colab_auth_mode='adc', warranty_days=3,
                    proxy_url='', balance_note=''):
        if (not isinstance(no_drive, bool) or not isinstance(warranty_days, int) or isinstance(warranty_days, bool)
                or not 1 <= warranty_days <= 3650 or not isinstance(balance_note, str) or len(balance_note) > 300
                or not isinstance(proxy_url, str) or '@' in proxy_url or colab_auth_mode not in ('adc', 'oauth2')):
            raise ValueError('invalid account options')
        options = profiles.profile_options(SimpleNamespace(alias=alias, colab_auth=colab_auth_mode,
            colab_config=None, colab_adc_file=None, proxy_url=proxy_url), root=self.ledger.root)
        now = utc_now()
        end = (timestamp(now) + timedelta(days=warranty_days)).isoformat() if type == 'black' else None
        account = Account(alias, type, connected_at=now, drive_trusted=type == 'white' and not no_drive,
                          warranty_start_at=now if end else None, warranty_end_at=end, balance_note=balance_note, **options)
        return public_account(self.ledger.add_account(account))

    def retire(self, alias):
        self.watcher.stop(alias)
        return public_account(self.ledger.retire_account(alias))

    def sync(self, alias=None):
        if alias is not None:
            validate_id(alias)
        return colab_cli.sync(self.ledger, alias, runner=self.watcher.runner, include_default=True)

    def _login_account(self, alias):
        account = self.ledger.get_account(validate_id(alias))
        target = self.ledger.root/'profiles'/alias/'adc_credentials.json'
        if (not public_account(account)['login_required'] or (account.colab_adc_file and Path(account.colab_adc_file) != target)
                or target.resolve() != target or target.is_symlink() or target.exists()):
            raise ValueError('a new local ADC profile is required')
        if not account.colab_adc_file:
            # HF deliberately carries no local paths. Bind an imported profile only on explicit login.
            account = self.ledger.update_account(alias, colab_adc_file=str(target),
                colab_config=account.colab_config or str(target.with_name('sessions.json')))
        return account

    def login_start(self, alias):
        account = self._login_account(alias)
        try:
            flow, url = profiles.begin_consent(account)
            parsed = urlsplit(url)
            if (parsed.scheme, parsed.netloc) != ('https', 'accounts.google.com'):
                raise ValueError
        except Exception:
            raise colab_cli.ColabError('login_unavailable') from None
        login_id = token_urlsafe(32)
        with self._lock:
            now = monotonic()
            self._consents = {k:v for k,v in self._consents.items() if v[0] > now and v[1] != alias}
            self._consents[login_id] = (now+600, alias, flow)
        return dict(alias=alias, login_id=login_id, authorization_url=url, expires_in=600)

    def login_finish(self, alias, login_id, code):
        if not isinstance(code, str) or not code.strip() or len(code) > 4096:
            raise ValueError('invalid code')
        with self._lock:
            entry = self._consents.pop(login_id, None)
        if not entry or entry[1] != alias or entry[0] <= monotonic():
            raise ValueError('invalid or expired login')
        account = self._login_account(alias)
        try:
            result = profiles.save_adc(account, lambda: profiles.exchange_code(entry[2], code.strip()))
        except Exception:
            raise colab_cli.ColabError('login_failed') from None
        # Consent was committed even if the subsequent balance query fails. Never retry a code.
        try:
            self.sync(alias)
            return dict(result, synced=True)
        except Exception:
            return dict(result, synced=False)

    def _session(self, alias, session, *, live=False):
        account = self.ledger.get_account(validate_id(alias))
        validate_id(session, 'session')
        row = next((s for s in account.cli_active_sessions if not s.get('orphan') and s.get('name') == session), None)
        if not row:
            raise LedgerError('unknown session')
        if live:
            current = colab_cli.sessions(account=account, runner=self.watcher.runner)
            if not any(not s['orphan'] and s['name'] == session and
                       (not row.get('endpoint') or s['endpoint'] == row['endpoint']) for s in current):
                raise colab_cli.ColabError('session_changed')
        return account

    def stop(self, alias, session):
        account = self._session(alias, session, live=True)
        self.watcher.stop(alias)
        result = colab_cli.stop(session, account=account, runner=self.watcher.runner)
        others = [s for s in account.cli_active_sessions if s.get('name') != session]
        self.ledger.update_account(alias, cli_active_sessions=others)
        self.watcher.session_stopped(alias, session)
        return result

    def launch(self, alias, session, task_id):
        validate_id(task_id, 'task id')
        self._session(alias, session)
        colab_cli.check_launch(self.ledger, alias, task_id)
        row = dict(alias=alias, session=session, task_id=task_id, status='launching', started_at=utc_now())
        with self._lock:
            if any(x['status']=='launching' and (x['alias']==alias or x['task_id']==task_id)
                   for x in self._launches.values()):
                raise LedgerError('launch already pending')
            self._launches[task_id] = row
            Thread(target=self._run, args=(alias, session, task_id), daemon=True).start()
            return dict(row)

    def _run(self, alias, session, task_id):
        try:
            account = self._session(alias, session, live=True)
            colab_cli.check_launch(self.ledger, alias, task_id)
            store = self.ledger.store
            colab_cli.launch_bootstrap(session, repo_url_or_zip=None, account_alias=alias, account_type=account.type,
                hf_repo_id=store.repo_id, hf_repo_type=store.repo_type, task_id=task_id, account=account,
                runner=self.watcher.runner)
            result = dict(status='finished')
        except colab_cli.ColabError as exc:
            result = dict(status='failed', error_code=exc.error_code)
        except AuthorizationError:
            result = dict(status='failed', error_code='not_authorized')
        except Exception:
            result = dict(status='failed', error_code='launch_failed')
        with self._lock:
            self._launches[task_id].update(result, finished_at=utc_now())

    def launches(self, leases):
        with self._lock:
            rows = {k:dict(v) for k,v in self._launches.items()}
        # exec blocks until the worker exits. Only a live CAS lease confirms it actually started.
        for lease in leases:
            row = rows.get(lease['task_id'])
            if (row and row['status'] == 'launching' and row['alias'] == lease['account_alias']
                    and lease['state'] in LIVE and timestamp(lease['expires_at']) > timestamp(utc_now())):
                row['status'] = 'running'
        return rows
