"""Durable device-independent work queue. No LLM, USB or audio dependencies.

One server worker owns this store. Device adapters must reconcile uncertain
side effects before retrying; SQLite cannot make hardware exactly-once.
"""
import json
import sqlite3
from podgoai.record.performance import timed


_RECOVERY_KINDS = ('output_restore', 'output_cleanup', 'restore', 'cleanup')


def _verified_completion(kind, result):
    if kind in _RECOVERY_KINDS or kind == 'work_cleanup':
        return isinstance(result, dict) and result.get('readback_verified') is True
    return not isinstance(result, dict) or result.get('readback_verified', True) is True


def audio_failure(error):
    """Classify observed guard evidence without probing or reopening a stream."""
    text = str(error).casefold()
    if 'audio_session_conflict' in text:
        return 'app_busy'
    if 'audio_session_inspection_failed' in text:
        return 'session_inspection_failed'
    # Persisted exceptions are strings. A generic PortAudio -9999 by itself
    # does not establish that the ASIO driver failed to load.
    if any(token in text for token in ('failed to load asio driver',
            'asio driver failed to load', 'asio is blocked in this mcp process')):
        return 'asio_driver_load'
    if any(token in text for token in ('topology changed', 'device inventory changed',
            'bound device changed', 'route_unverified', 'device binding identity', 'control/audio pair')):
        return 'topology'
    if any(token in text for token in ('silent reamp', 'silent output', 'no signal', 'signal missing')):
        return 'signal'
    if any(token in text for token in ('audio callback', 'actual stream rate', 'reamp stream exceeded')):
        return 'stream_validation'
    if any(token in text for token in ('paerrorcode', '-9999', 'error opening stream', 'stream open')):
        return 'stream_open'
    return None


class JobStore:
    def __init__(self, path):
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA busy_timeout=10000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, job_id TEXT, kind TEXT, payload TEXT, UNIQUE(job_id,kind));
            CREATE TABLE IF NOT EXISTS receipts (id TEXT PRIMARY KEY, job_id TEXT, state TEXT, payload TEXT);
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, definition TEXT NOT NULL,
                state TEXT NOT NULL, cursor TEXT NOT NULL DEFAULT '{}');
            CREATE TABLE IF NOT EXISTS tasks (
                job_id TEXT NOT NULL, id TEXT NOT NULL, position INTEGER NOT NULL,
                phase TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending', result TEXT, error TEXT,
                PRIMARY KEY(job_id,id), FOREIGN KEY(job_id) REFERENCES jobs(id));
            CREATE TABLE IF NOT EXISTS task_error_history (
                id INTEGER PRIMARY KEY, job_id TEXT NOT NULL, task_id TEXT NOT NULL,
                error TEXT NOT NULL, archived_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                next_state TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS task_error_job ON task_error_history(job_id,id);
            -- Adapters also reset tasks directly. Archive in the same transaction
            -- even when a repeated failure has exactly the same message.
            CREATE TRIGGER IF NOT EXISTS archive_task_error BEFORE UPDATE OF error ON tasks
            WHEN OLD.error IS NOT NULL AND (NEW.error IS NOT OLD.error OR NEW.state='uncertain')
            BEGIN
                INSERT INTO task_error_history(job_id,task_id,error,next_state)
                VALUES(OLD.job_id,OLD.id,OLD.error,NEW.state);
            END;
        """)
        if 'delivered' not in {r[1] for r in self.db.execute('PRAGMA table_info(events)')}:
            with self.db:
                self.db.execute('ALTER TABLE events ADD COLUMN delivered INTEGER NOT NULL DEFAULT 0')

    def event(self, job_id, kind, payload):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO events(job_id,kind,payload) VALUES (?,?,?)", (job_id,kind,json.dumps(payload)))

    def events(self, after=0):
        return [dict(r) for r in self.db.execute("SELECT * FROM events WHERE id>? ORDER BY id",(after,))]

    def receipt(self, key):
        row = self.db.execute("SELECT * FROM receipts WHERE id=?",(key,)).fetchone()
        return dict(row) if row else None

    @timed("storage.receipt_write")
    def write_receipt(self, key, job_id, state, payload):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO receipts VALUES (?,?,?,?)",(key,job_id,state,json.dumps(payload)))

    def close(self):
        self.db.close()

    def create(self, job_id, definition, tasks):
        encoded = json.dumps(definition, sort_keys=True)
        with self.db:
            existing = self.db.execute('SELECT definition FROM jobs WHERE id=?', (job_id,)).fetchone()
            if existing:
                if existing['definition'] != encoded:
                    raise ValueError('job definition changed: create a new revision')
                return False
            self.db.execute('INSERT INTO jobs(id,definition,state) VALUES (?,?,?)', (job_id, encoded, 'prepared'))
            for index, task in enumerate(tasks):
                self.db.execute('INSERT INTO tasks(job_id,id,position,phase,kind,payload) VALUES (?,?,?,?,?,?)',
                    (job_id, task['id'], index, task['phase'], task['kind'], json.dumps(task.get('payload', {}))))
        return True

    def snapshot(self, job_id):
        row = self.db.execute('SELECT * FROM jobs WHERE id=?', (job_id,)).fetchone()
        if row is None:
            raise KeyError(job_id)
        job = dict(row)
        job['definition'] = json.loads(job['definition'])
        job['cursor'] = json.loads(job['cursor'])
        job['tasks'] = [dict(r) for r in self.db.execute('SELECT * FROM tasks WHERE job_id=? ORDER BY position', (job_id,))]
        for task in job['tasks']:
            for key in ('payload', 'result'):
                task[key] = json.loads(task[key]) if task[key] is not None else None
            if task['error'] and task['state'] == 'completed' and _verified_completion(task['kind'], task['result']):
                # Pre-history databases can retain an old error on a successful task.
                task['historical_error'], task['error'] = task['error'], None
        return job

    def attempt_history(self, job_id):
        return [dict(row) for row in self.db.execute(
            'SELECT * FROM task_error_history WHERE job_id=? ORDER BY id', (job_id,))]

    def recover(self):
        # Call once after acquiring exclusive server ownership, never for polling.
        with self.db:
            self.db.execute("UPDATE jobs SET state='interrupted' WHERE id IN (SELECT job_id FROM tasks WHERE state='running')")
            self.db.execute("UPDATE tasks SET state='uncertain' WHERE state='running'")

    def control(self, job_id, state):
        if state not in ('paused', 'ready', 'cancelled', 'awaiting_listen', 'awaiting_permission'):
            raise ValueError(state)
        with self.db:
            self.db.execute('UPDATE jobs SET state=? WHERE id=?', (state, job_id))

    def invalidate(self, job_id, from_task_id, reason, keep_kinds=()):
        """Return one task and every later task (except ``keep_kinds``) to pending.
        Receipts, captures and earlier results stay; replaced results are archived in an event."""
        with self.db:
            row = self.db.execute('SELECT position FROM tasks WHERE job_id=? AND id=?', (job_id, from_task_id)).fetchone()
            if row is None:
                raise KeyError(from_task_id)
            rows = [r for r in self.db.execute(
                'SELECT id,kind,state,result FROM tasks WHERE job_id=? AND position>=? ORDER BY position',
                (job_id, row['position'])).fetchall() if r['kind'] not in keep_kinds]
            for r in rows:
                self.db.execute("UPDATE tasks SET state='pending',result=NULL,error=NULL WHERE job_id=? AND id=?",
                                (job_id, r['id']))
            count = self.db.execute("SELECT COUNT(*) FROM events WHERE job_id=? AND kind LIKE 'invalidated:%'",
                                    (job_id,)).fetchone()[0]
        archived = [{'task': r['id'], 'state': r['state'], 'result': json.loads(r['result']) if r['result'] else None}
                    for r in rows]
        self.event(job_id, f'invalidated:{count}', {'from': from_task_id, 'reason': reason, 'archived': archived})
        return [r['id'] for r in rows]

    def claim(self, job_id):
        with self.db:
            job = self.snapshot(job_id)
            if job['state'] in ('paused','cancelled','completed','awaiting_listen','awaiting_permission'):
                return None
            if any(t['state'] in ('running','uncertain') for t in job['tasks']):
                return None
            pending = next((t for t in job['tasks'] if t['state'] == 'pending'), None)
            if pending is None:
                self.db.execute("UPDATE jobs SET state='completed' WHERE id=?", (job_id,))
                return None
            self.db.execute("UPDATE tasks SET state='running',error=NULL WHERE job_id=? AND id=?", (job_id,pending['id']))
            self.db.execute("UPDATE jobs SET state='running' WHERE id=?", (job_id,))
            return pending

    @timed("storage.task_commit")
    def finish(self, job_id, task_id, result, cursor=None, next_tasks=()):
        with self.db:
            row = self.db.execute('SELECT state,kind FROM tasks WHERE job_id=? AND id=?',(job_id,task_id)).fetchone()
            if row is None or row['state'] != 'running':
                raise ValueError('task is not running')
            verified = _verified_completion(row['kind'], result)
            if not verified and row['kind'] in _RECOVERY_KINDS:
                raise ValueError('recovery requires verified readback')
            self.db.execute("UPDATE tasks SET state='completed',result=?,error=CASE WHEN ? THEN NULL ELSE error END "
                            "WHERE job_id=? AND id=?", (json.dumps(result),verified,job_id,task_id))
            if cursor is not None:
                self.db.execute('UPDATE jobs SET cursor=? WHERE id=?',(json.dumps(cursor),job_id))
            position = self.db.execute('SELECT COALESCE(MAX(position),-1) FROM tasks WHERE job_id=?',(job_id,)).fetchone()[0]
            for i, task in enumerate(next_tasks,1):
                self.db.execute('INSERT INTO tasks(job_id,id,position,phase,kind,payload) VALUES (?,?,?,?,?,?)',
                    (job_id,task['id'],position+i,task['phase'],task['kind'],json.dumps(task.get('payload',{}))))

    def uncertain(self, job_id, task_id, error):
        with self.db:
            self.db.execute("UPDATE tasks SET state='uncertain',error=? WHERE job_id=? AND id=?",(str(error),job_id,task_id))
            self.db.execute("UPDATE jobs SET state='interrupted' WHERE id=?",(job_id,))
            if audio_failure(error) or any(code in str(error) for code in ('bulk read failure','incomplete/invalid object 22','truncated')):
                self.db.execute("UPDATE jobs SET state='blocked_device' WHERE id=?",(job_id,))
            details=getattr(error,'details',None)
            if details:
                self.db.execute('UPDATE tasks SET result=? WHERE job_id=? AND id=?',(json.dumps({'failure_details':details}),job_id,task_id))
                if details.get('state')=='recovery_required':
                    self.db.execute("UPDATE jobs SET state='recovery_required' WHERE id=?",(job_id,))

    def reconcile(self, job_id, task_id, *, confirmed_done, result=None):
        with self.db:
            row = self.db.execute('SELECT state,kind FROM tasks WHERE job_id=? AND id=?',(job_id,task_id)).fetchone()
            if row is None or row['state'] != 'uncertain':
                raise ValueError('task does not need reconciliation')
            if confirmed_done and not _verified_completion(row['kind'], result):
                raise ValueError('reconciliation requires verified readback')
            self.db.execute('UPDATE tasks SET state=?,result=?,error=NULL WHERE job_id=? AND id=?',
                ('completed' if confirmed_done else 'pending',json.dumps(result) if confirmed_done else None,job_id,task_id))


class JobRunner:
    def __init__(self, store, handlers):
        self.store, self.handlers = store, handlers

    def run(self, job_id):
        while True:
            task = self.store.claim(job_id)
            if task is None:
                return self.store.snapshot(job_id)
            try:
                outcome = self.handlers[task['kind']](task, self.store.snapshot(job_id))
                self.store.finish(job_id,task['id'],outcome.get('result'),
                                  outcome.get('cursor'),outcome.get('next_tasks',()))
                if outcome.get('wait_for_listen'):
                    self.store.control(job_id,'awaiting_listen')
            except Exception as exc:
                requested=self.store.snapshot(job_id)['state']
                self.store.uncertain(job_id,task['id'],exc)
                if requested in ('paused','cancelled'):
                    self.store.control(job_id,requested)
                return self.store.snapshot(job_id)
