"""Single durable experiment worker used by MCP; no periodic LLM polling."""
import json
import math
import os
import threading
import uuid
from podgoai.record.jobs import JobStore, audio_failure
from podgoai.record.performance import span, timed_lock
from podgoai.record.experiments import database, intake, DeviceAdapter, run_job


_NOTICE_KINDS = {
    'awaiting_listen': 'Comparison candidate is ready. Listening choice is needed.',
    'blocked_device': 'Audio device check failed. Not retrying automatically.',
    'recovery_required': 'Device recovery verification failed. Please check the recovery status.',
    'interrupted': 'Job was interrupted. Please check the error or saved state.',
}


_last_notice = {}


def desktop_notification(event):
    """Essential desktop notices only; the same kind is not repeated within 30s.

    The notice closes itself after 3 seconds. Job detail stays in status/Monitor.
    """
    if os.name != 'nt':
        return
    kind = event.get('kind')
    text = _NOTICE_KINDS.get(kind)
    if not text:
        return
    import time
    now = time.monotonic()
    if now - _last_notice.get(kind, 0) < 30:
        return
    _last_notice[kind] = now
    from podgoai.win_notice import show_notice
    show_notice(text, 'POD Go')


class ExperimentService:
    def __init__(self, session, device_lock, busy_gate, set_busy, note_work,
                 audio_guard, notifier=desktop_notification, path=None,
                 output_session=None, output_session_guard=None, output_disconnect=None, live_edit_observer=None,
                 output_session_state=None, wdm_audio_guard=None):
        self.path=path or database()
        self.output_session_state = output_session_state or (lambda: {'dirty': False})
        self.session,self.lock,self.gate=session,device_lock,busy_gate
        self.set_busy,self.note_work=set_busy,note_work
        self.audio_guard,self.notifier=audio_guard,notifier
        self.wdm_audio_guard=wdm_audio_guard
        self.live_edit_observer=live_edit_observer
        self.output_session = output_session
        self.output_disconnect = output_disconnect
        self.output_session_guard = output_session_guard or (lambda: None)
        self.worker=None
        self.active=None
        self.request_lock=threading.Lock()

    def store(self): return JobStore(self.path)

    def status(self,job_id):
        s=self.store()
        try:
            result=s.snapshot(job_id)
            history = s.attempt_history(job_id)
            for task in result['tasks']:
                if task.get('historical_error'):
                    history.append({'task_id':task['id'], 'error':task['historical_error'],
                                    'next_state':'completed', 'source':'legacy_completed'})
                if task['error']:
                    category = audio_failure(task['error'])
                    if category:
                        task['audio_failure'] = category
                        result.setdefault('audio_failures', []).append({
                            'task_id':task['id'], 'category':category, 'block_basis':task['error']})
            for entry in history:
                category = audio_failure(entry['error'])
                if category:
                    entry['audio_failure'] = category
            result['attempt_history'] = history
            result['receipts']=[dict(r) for r in s.db.execute('SELECT * FROM receipts WHERE job_id=?',(job_id,))]
            block = s.receipt('audio-review-block:'+job_id)
            if block and block['state'] == 'blocked':
                result['launch_block'] = json.loads(block['payload'])
            elif block and block['state'] == 'cleared':
                result['launch_clear'] = json.loads(block['payload'])
            if result['definition'].get('kind')=='live_tune':
                from podgoai.record.performance import summarize
                reports=[json.loads(r['payload']) for r in result['receipts'] if r['id'].startswith('performance:')]
                result['performance']={'runs':reports,'totals':summarize(reports)}
                result['summary']=next((t.get('result') or {} for t in result['tasks'] if t['state']=='completed'),{})
                return result
            if result['definition'].get('kind') == 'tone_job':
                from podgoai.record.tone_job import summary as tone_summary
                result['summary'] = tone_summary(result, s)
                from podgoai.record.performance import summarize
                reports=[json.loads(r['payload']) for r in result['receipts'] if r['id'].startswith('performance:')]
                result['performance']={'runs':reports,'totals':summarize(reports)}
                return result
            if result['definition'].get('kind') in ('measure_output', 'tone_profile'):
                if result['definition']['kind'] == 'tone_profile':
                    from podgoai.record.tone_profile_job import summary
                else:
                    from podgoai.record.output_job import summary
                result['summary'] = summary(result, s)
                from podgoai.record.performance import summarize
                reports=[json.loads(r['payload']) for r in result['receipts'] if r['id'].startswith('performance:')]
                result['performance']={'runs':reports,'totals':summarize(reports)}
                return result
            payloads={x['id']:json.loads(x['payload']) for x in result['receipts']}
            review=next((t['result'] for t in result['tasks'] if t['kind']=='review' and t['state']=='completed'),{})
            optimized=next((t['result'] for t in result['tasks'] if t['kind']=='optimize' and t['state']=='completed'),{})
            choice=payloads.get('listening-choice:'+job_id)
            real=next((t.get('result') for t in result['tasks'] if t['kind']=='validate_chain' and t['state']=='completed'),None)
            from podgoai.record.performance import summarize
            reports=[value for key,value in payloads.items() if key.startswith('performance:')]
            result['performance']={'runs':reports,'totals':summarize(reports)}
            result['summary']={
                'execution_completed':result['state'] in ('completed','awaiting_listen'),
                'conditions_passed':None if result['definition'].get('purpose') in ('calibration','route_check') else bool(review.get('candidate') and (review['candidate'].get('assessment',{}).get('feasible',review['candidate'].get('passed',False)))),
                'accepted_with_exceptions':bool(choice and choice.get('accept_measurement_exceptions')),
                'best_candidate':review.get('candidate'),
                'target_confirmed':bool(result['definition'].get('target_confirmed')),
                'render_budget':payloads.get('render-budget:'+job_id),
                'prediction_error':optimized.get('prediction_error'),
                'full_take_evaluation':real.get('assessment') if real else optimized.get('assessment',{}).get('full_evaluation'),
                'real_use_validation':real,
                'listening_choice':choice,'listening_adopted':bool(choice and choice.get('adopted')),
                'target_preset_saved':any(t['kind']=='target_apply' and t['state']=='completed'
                    and (t.get('result') or {}).get('readback_verified') for t in result['tasks']),
                'work_slot_reset':any(t['kind']=='work_cleanup' and t['state']=='completed'
                    and (t.get('result') or {}).get('readback_verified') for t in result['tasks'])}
            return result
        finally: s.close()

    def events(self,after=0):
        s=self.store()
        try: return s.events(after)
        finally: s.close()

    def start(self,definition,job_id=None):
        with self.request_lock:
            return self._start(definition,job_id)

    def _start(self,definition,job_id=None):
        output = definition.get('kind') in ('measure_output', 'tone_job', 'tone_profile')
        if definition.get('kind') in ('measure_output', 'tone_profile'):
            self.output_session_guard()
        d, planner = intake(definition)
        if not output and not job_id:
            from podgoai.record.measurement_cache import request_key
            store=self.store()
            try:
                for row in store.db.execute("SELECT id,definition,state FROM jobs WHERE state IN ('prepared','running','ready') ORDER BY rowid DESC"):
                    if request_key(json.loads(row['definition']))==request_key(d):
                        if row['state']=='running':
                            return {'ok':True,'job_id':row['id'],'state':row['state'],
                                    'reused_job':True,'reason':'equivalent_pending_request_no_new_capture'}
                        return {**self.launch(row['id']),'reused_job':True,
                                'reason':'equivalent_pending_request_no_new_job'}
            finally: store.close()
        job_id=job_id or uuid.uuid4().hex[:12]
        import re
        if output and not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', job_id):
            raise ValueError('invalid job id')
        s=self.store()
        try: s.create(job_id,d,planner(d))
        finally: s.close()
        return self.launch(job_id)

    def _review_for_capture(self, job):
        definition = job['definition']
        binding = definition.get('device', {})
        if (self.wdm_audio_guard and definition.get('kind') in ('measure_output', 'tone_job', 'tone_profile')
                and definition.get('audio_route', 'wdm-ks') == 'wdm-ks'
                and all('wdm-ks' in binding.get(side, {}).get('host', '').lower()
                        for side in ('input', 'output'))):
            task = next((t for t in job['tasks'] if t['kind'] in ('preflight', 'output_preflight')), None)
            if task and task['state'] == 'pending':
                return self.wdm_audio_guard(allow_bounded_wdm_preflight=True)
            if task and task['state'] == 'completed':
                return self.wdm_audio_guard(verified_wdm_fingerprint=(task.get('result') or {}).get('driver_fingerprint'))
        return self.audio_guard()

    def launch(self,job_id):
        job=self.status(job_id)
        if job['state'] in ('completed','awaiting_listen','awaiting_permission','cancelled','paused','aborted'):
            return {'ok':True,'job_id':job_id,'state':job['state']}
        try:
            choice = next((json.loads(r['payload']) for r in job['receipts']
                           if r['id']=='listening-choice:'+job_id), {})
            review_basis = None
            if job['definition'].get('kind')=='live_tune' and any(t['state']=='uncertain' for t in job['tasks']):
                review={'scope':'live_recovery_only','stream_open_allowed':False}
            elif job['definition'].get('kind') in ('measure_output', 'tone_profile') and any(
                    r['id'] == 'output:'+job_id+':abort' for r in job['receipts']):
                review = {'scope':'output_recovery_only', 'stream_open_allowed':False}
            elif job['definition'].get('finalization') and choice.get('adopted'):
                review = {'scope':'adopted_preset_finalization'}
            elif job['definition'].get('kind') == 'tone_job' and choice:
                review = {'scope':'tone_job_after_listening', 'stream_open_allowed':False}
            elif job['definition'].get('purpose')=='route_check':
                from podgoai.record.audio_review import require_route_confirmation
                review=require_route_confirmation()
                review_basis = 'route_confirmation'
            else:
                review=self._review_for_capture(job) or {}
                review_basis = review.get('scope') or 'audio_review'
            s=self.store()
            try:
                prior = s.receipt('audio-review:'+job_id)
                if prior and 'fingerprint' not in review:
                    fingerprint = json.loads(prior['payload']).get('fingerprint')
                    if fingerprint is not None:
                        review = {**review, 'fingerprint': fingerprint}
                s.write_receipt('audio-review:'+job_id,job_id,'reviewed',review)
                block = s.receipt('audio-review-block:'+job_id)
                if review_basis and block and block['state'] == 'blocked':
                    self._record_review(s, job_id, 'cleared', {
                        'clear_basis':review_basis, 'previous_block':json.loads(block['payload']),
                        'preflight_required':review.get('preflight_required'),
                        'stream_verified':review.get('stream_verified'),
                        'fingerprint':review.get('fingerprint')})
            finally: s.close()
        except Exception as exc:
            blocked={'ok':False,'job_id':job_id,'state':'blocked_audio_review','error':str(exc)}
            blocked['block_basis'] = audio_failure(exc) or getattr(exc, 'code', 'audio_review')
            if getattr(exc,'code',None): blocked['error_code'] = exc.code
            if getattr(exc,'detail',None): blocked['audio_review'] = exc.detail
            s=self.store()
            try: self._record_review(s, job_id, 'blocked', blocked)
            finally: s.close()
            return blocked
        with self.gate:
            if self.worker and self.worker.is_alive():
                return {'ok':False,'job_id':job_id,'error':'another experiment is running'}
            if not self.set_busy(True):
                return {'ok':False,'job_id':job_id,'error':'another pedal job is running'}
            self.active=job_id
            self.worker=threading.Thread(target=self._run,args=(job_id,),daemon=True,name='podgo-experiment')
            self.worker.start()
        return {'ok':True,'job_id':job_id,'state':'running',
                'handling_notice':'Do not operate POD Go buttons, knobs, or pedals during measurement. This job holds USB control.',
                'state_validation_policy':'exclusive owner; verify at start and completed measurement boundaries'}

    @staticmethod
    def _record_review(store, job_id, state, payload):
        import time
        key = 'audio-review-block:'+job_id
        with store.db:
            store.db.execute('INSERT INTO receipts VALUES (?,?,?,?)',
                (key+':history:'+uuid.uuid4().hex, job_id, state, json.dumps({'time':time.time(), **payload})))
            store.db.execute('INSERT OR REPLACE INTO receipts VALUES (?,?,?,?)',
                (key, job_id, state, json.dumps(payload)))

    def _run(self,job_id):
        s=self.store()
        from podgoai.record.performance import PerformanceTrace, CURRENT as PERFORMANCE
        from podgoai.record.prepared_audio import PreparedAudio, CURRENT as PREPARED
        trace=PerformanceTrace(writer=lambda report:s.write_receipt('performance:'+report['run_id'],job_id,'measured',report))
        performance_token=PERFORMANCE.set(trace)
        prepared_token=PREPARED.set(PreparedAudio())
        trace.checkpoint()
        before=max((e['id'] for e in s.events()),default=0)
        try:
            from podgoai.diagnostics import operation
            with operation("worker", source="worker", job_id=job_id, run_id=trace.run_id), timed_lock(self.lock):
                job=s.snapshot(job_id)
                def audit(entry):
                    # Append every invocation and result, including repeated commands.
                    from podgoai.record.takes import takes_dir
                    with (takes_dir()/'experiment-commands.jsonl').open('a',encoding='utf-8') as f:
                        import time
                        f.write(json.dumps({'job_id':job_id,'time':time.time(),**entry},default=str)+'\n')
                tone = job['definition'].get('kind') == 'tone_job'
                profile = job['definition'].get('kind') == 'tone_profile'
                output = job['definition'].get('kind') == 'measure_output' or tone or profile
                live=job['definition'].get('kind')=='live_tune'
                with span('device.connect'):
                    if output and not tone:
                        self.output_session_guard()
                        pedal = (self.output_session(job['definition']['device'])
                                 if self.output_session else self.session())
                    else:
                        pedal=self.session()
                if tone:
                    from podgoai.record.tone_job import ToneAdapter, run as run_output
                    adapter=ToneAdapter(pedal,s,job_id,job['definition'],audit)
                    adapter.session_state=self.output_session_state
                elif profile:
                    from podgoai.record.tone_profile_job import ToneProfileAdapter, run as run_output
                    adapter=ToneProfileAdapter(pedal,s,job_id,job['definition'],audit)
                elif output:
                    from podgoai.record.output_job import OutputAdapter, run as run_output
                    adapter=OutputAdapter(pedal,s,job_id,job['definition'],audit)
                elif live:
                    from podgoai.record.live_tune import LiveAdapter
                    from podgoai.record.experiments import LoggedPedal
                    adapter=LiveAdapter(LoggedPedal(pedal,audit),s,job_id,job['definition'],self.live_edit_observer)
                else:
                    adapter=DeviceAdapter(pedal,s,job_id,job['definition'],audit)
                from podgoai.record.render_budget import CURRENT,RenderBudget
                receipt=s.receipt('render-budget:'+job_id)
                initial=json.loads(receipt['payload']) if receipt else None
                budget=RenderBudget(job['definition'].get('budgets',{}),initial,
                    writer=lambda report:s.write_receipt('render-budget:'+job_id,job_id,'reserved',report))
                token=CURRENT.set(budget)
                from podgoai.record.audio_sessions import BEFORE_OPEN,require_idle
                from podgoai.tone.stash import protected
                audio_token=BEFORE_OPEN.set(require_idle)
                try:
                    with protected('experiment job '+job_id):
                        if output: run_output(s,job_id,adapter)
                        elif live:
                            from podgoai.record.live_tune import run_job as run_live
                            run_live(s,job_id,adapter)
                        else: run_job(s,job_id,adapter)
                finally:
                    BEFORE_OPEN.reset(audio_token)
                    CURRENT.reset(token)
        except Exception as exc:
            with s.db:
                s.db.execute("UPDATE jobs SET state='interrupted' WHERE id=?",(job_id,))
            s.event(job_id,'interrupted',{'error':str(exc)})
        finally:
            try:
                trace.checkpoint(complete=True)
            except Exception:
                import logging
                logging.getLogger(__name__).exception("could not persist final performance report")
            finally:
                PERFORMANCE.reset(performance_token)
                PREPARED.reset(prepared_token)
            self.note_work()
            s.close()
            with self.gate:
                self.set_busy(False)
                self.active=None
        self.deliver_notifications()

    def deliver_notifications(self):
        s=self.store()
        try:
            for event in s.events():
                if event.get('delivered'): continue
                try:
                    if event['kind'] in ('awaiting_listen','blocked_device','recovery_required','interrupted') \
                            or event['kind'].startswith('awaiting_permission'):
                        self.notifier(event)
                    with s.db:
                        s.db.execute('UPDATE events SET delivered=1 WHERE id=?',(event['id'],))
                except Exception:
                    pass  # Still pending; startup retries without involving an LLM.
        finally: s.close()

    def control(self,job_id,action):
        kind = self.status(job_id)['definition'].get('kind')
        if kind == 'measure_output' or (kind == 'tone_profile' and action == 'abort'):
            return self.output_control(job_id, action)
        s=self.store()
        try:
            if action in ('pause','cancel'):
                s.control(job_id,'paused' if action=='pause' else 'cancelled')
                return {'ok':True,'job_id':job_id,'state':s.snapshot(job_id)['state'],
                        'boundary':'after_current_task'}
            if action=='resume':
                existing=s.snapshot(job_id)
                if existing['state'] in ('completed','cancelled'):
                    return {'ok':True,'job_id':job_id,'state':existing['state']}
                if existing['state']=='awaiting_listen':
                    return {'ok':False,'error':'record listening choice explicitly; resume is not adoption'}
                if existing['state']=='awaiting_permission':
                    return {'ok':False,'error':'answer the permission request with podgo_experiment_permission; resume is not consent'}
                if self.active is not None:
                    return {'ok':False,'error':'wait for the current task boundary'}
                s.control(job_id,'ready')
            else: raise ValueError('action must be pause, cancel or resume')
        finally: s.close()
        return self.launch(job_id)

    def output_control(self, job_id, action):
        if action == 'retry_measurement':
            return self.retry_output_measurement(job_id)
        if action not in ('abort','cancel','pause','resume'):
            raise ValueError('output measurement supports abort, cancel, pause or recovery resume')
        job = self.status(job_id)
        if job['state'] == 'completed':
            return {'ok':True, 'job_id':job_id, 'state':'completed'}
        if self.active is not None and self.active != job_id:
            return {'ok':False, 'error':'another device job is running'}
        if (action == 'resume' and self.active is None and job.get('launch_block')
                and all(task['state'] == 'pending' for task in job['tasks'])):
            return self.launch(job_id)
        s = self.store()
        try:
            s.write_receipt('output:'+job_id+':abort',job_id,'requested',
                {'reason':action, 'scope':'only_this_measurement', 'stream_open_allowed':False})
            if self.active == job_id:
                return {'ok':True, 'job_id':job_id, 'state':'abort_requested', 'boundary':'after_current_capture'}
            # Recovery resume does not silently retry a failed stream.
            with s.db: s.db.execute("UPDATE jobs SET state='ready' WHERE id=?", (job_id,))
        finally: s.close()
        return self.launch(job_id)

    def reanalyze_output(self, job_id):
        """Offline re-analysis of stored output audio; no device, USB or audio stream."""
        if self.active == job_id:
            raise RuntimeError('measurement job is running; reanalyze after it stops')
        from podgoai.record.output_job import reanalyze_job
        s = self.store()
        try:
            return reanalyze_job(s, job_id)
        finally: s.close()

    def retry_output_measurement(self, job_id):
        """Explicit bounded audio retry after verified recovery; keep finished inputs."""
        job = self.status(job_id)
        if job['definition'].get('kind') not in ('measure_output', 'tone_profile'):
            raise ValueError('not a single-output measurement job')
        if self.active is not None:
            return {'ok':False,'state':'busy','error':'wait for the current job boundary'}
        if job['state'] == 'completed':
            return {'ok':True,'job_id':job_id,'state':'completed'}
        self.output_session_guard()
        if job['definition']['kind'] == 'tone_profile':
            from podgoai.record.tone_profile_job import reset_for_retry
            s=self.store()
            try:
                with self.gate:
                    if self.active is not None:
                        return {'ok':False,'state':'busy','error':'another worker started'}
                    reset = reset_for_retry(s, job_id)
            finally: s.close()
            return self.launch(job_id) if reset['ok'] else reset
        recovery = (job['summary'].get('recovery') or {})
        if not all((recovery.get(key) or {}).get('readback_verified') is True
                   for key in ('output_restore', 'output_cleanup')):
            return {'ok':False,'state':'recovery_required','job_id':job_id,
                    'error':'verify original return and owned WIP cleanup before retrying audio'}
        s=self.store()
        try:
            with self.gate:
                if self.active is not None:
                    return {'ok':False,'state':'busy','error':'another worker started'}
                # Retain immutable source/input/device identity, backups, budgets and
                # completed captures. Archive prior ownership instead of erasing logs.
                suffix=uuid.uuid4().hex
                with s.db:
                    for key in ('work','owner','expected','render-state','cleanup-intent',
                                'communication','abort','readiness','inspection','recovery','failure'):
                        rid='output:'+job_id+':'+key
                        row=s.receipt(rid)
                        if row:
                            s.db.execute('INSERT INTO receipts VALUES (?,?,?,?)',
                                (rid+':history:'+suffix,job_id,row['state'],row['payload']))
                            s.db.execute('DELETE FROM receipts WHERE id=?',(rid,))
                    s.db.execute("UPDATE tasks SET state='pending',error=NULL,result=NULL WHERE job_id=? "
                        "AND (kind!='output_capture' OR state!='completed')",(job_id,))
                    s.db.execute("UPDATE jobs SET state='ready' WHERE id=?",(job_id,))
        finally:s.close()
        return self.launch(job_id)

    def permission(self,job_id,action,target,fingerprint,approved):
        job=self.status(job_id)
        if job['definition'].get('kind')!='tone_job':
            raise ValueError('permission requests exist only for tone jobs')
        if self.active is not None:
            return {'ok':False,'error':'wait for the current job boundary'}
        from podgoai.record.tone_job import answer_permission
        s=self.store()
        try: answer=answer_permission(s,job,action,target,fingerprint,approved)
        finally: s.close()
        if not answer.get('ok') or not approved:
            return answer
        return {**self.launch(job_id),'permission':answer}

    def external_denial(self,job_id,stage,source,reason):
        job=self.status(job_id)
        from podgoai.record.tone_job import external_denial
        s=self.store()
        try: return external_denial(s,job,stage,source,reason)
        finally: s.close()

    def listening_choice(self,job_id,preference,notes,accept_measurement_exceptions=False):
        job=self.status(job_id)
        if job['definition'].get('kind') == 'tone_job':
            if accept_measurement_exceptions:
                raise ValueError('tone jobs record keep_a, adopt_b or hold_both without exception overrides')
            if self.active is not None:
                raise ValueError('wait for worker to release device before recording the choice')
            from podgoai.record.tone_job import record_choice
            s=self.store()
            try: choice=record_choice(s,job,preference,notes)
            finally: s.close()
            return {**self.launch(job_id), 'listening':choice}
        if preference not in ('a','b','neither'): raise ValueError('preference must be a, b or neither')
        override_candidate = None
        if accept_measurement_exceptions:
            if preference!='b' or not job['definition'].get('finalization') or not notes.strip():
                raise ValueError('exception adoption requires B, explicit finalization and user acceptance notes')
            if job['state'] not in ('completed','awaiting_listen'):
                raise ValueError('only completed measurements can be accepted with exceptions')
            finished=[task for task in job['tasks'] if task['kind'] in ('target_apply','work_cleanup')]
            if finished and all((task.get('result') or {}).get('readback_verified') for task in finished):
                return {'ok':True,'job_id':job_id,'state':'completed','already_finalized':True}
            rounds=[task['result'] for task in job['tasks'] if task['kind']=='round' and task['state']=='completed']
            if not rounds:
                raise ValueError('completed full measurements required')
            override_candidate=dict(rounds[-1])
            rows=override_candidate.get('clips',[])
            expected=set(job['definition']['takes'])
            if (len(rows)!=len(expected) or {row.get('parent') for row in rows}!=expected
                    or any(row.get('measurement_valid') is not True or row.get('clip_samples')!=0
                           or row.get('active_rms_db') is None or not math.isfinite(row['active_rms_db']) for row in rows)
                    or not override_candidate.get('sustain')
                    or not all(row.get('valid') and row.get('gap_reduction_pct',0)>0 for row in override_candidate['sustain'])):
                raise ValueError('invalid, clipped, incomplete or unverified measurements cannot be overridden')
            override_candidate['user_accepted_exceptions']=True
        elif job['state']!='awaiting_listen':
            raise ValueError('job is not awaiting listening')
        if self.active is not None:
            raise ValueError('wait for worker to release device before recording adoption')
        s=self.store()
        try:
            review_task = next((t for t in job['tasks'] if t['kind']=='review' and t['state']=='completed'), {})
            cand = (review_task.get('result') or {}).get('candidate') or {}
            numeric_passed = bool((cand.get('assessment') or {}).get('feasible', cand.get('passed', False)))
            conflict = (numeric_passed and preference in ('a', 'neither')) or ((not numeric_passed) and preference == 'b')
            conflict_reason = None
            if conflict:
                conflict_reason = (notes or '').strip() or (
                    'numeric_passed_but_user_rejected_b' if numeric_passed else 'numeric_failed_but_user_preferred_b'
                )
            choice={'preference':preference,'notes':notes,
                    'adopted':preference=='b' and job['definition'].get('purpose')!='calibration',
                    'scope':'calibration_preference' if job['definition'].get('purpose')=='calibration' else 'candidate_selection',
                    'metric_listening_conflict':conflict,'conflict_reason':conflict_reason,
                    'device_applied':False,'target_preset_saved':False}
            choice['accept_measurement_exceptions']=bool(accept_measurement_exceptions)
            finish_job = not (job['definition'].get('finalization') and choice['adopted'])
            with s.db:
                if override_candidate is not None:
                    review=next(task for task in job['tasks'] if task['kind']=='review' and task['state']=='completed')
                    result=dict(review['result'])
                    result['automatic_candidate']=result.get('candidate')
                    result['candidate']=override_candidate
                    result['reason']='explicit_user_acceptance_with_measurement_exceptions'
                    s.db.execute('UPDATE tasks SET result=? WHERE job_id=? AND id=?',
                        (json.dumps(result),job_id,review['id']))
                    for task in job['tasks']:
                        if task['kind'] in ('target_apply','work_cleanup') and (task.get('result') or {}).get('skipped'):
                            s.db.execute("UPDATE tasks SET state='pending',result=NULL,error=NULL WHERE job_id=? AND id=?",(job_id,task['id']))
                s.db.execute("INSERT OR REPLACE INTO receipts VALUES (?,?,?,?)",
                    ('listening-choice:'+job_id, job_id, 'recorded', json.dumps(choice)))
                if finish_job:
                    s.db.execute("UPDATE tasks SET state='completed',result=? WHERE job_id=? AND kind IN ('target_apply','work_cleanup') AND state='pending'",
                        (json.dumps({'skipped':'listening_not_adopted'}), job_id))
                s.db.execute("UPDATE jobs SET state=? WHERE id=?", ('completed' if finish_job else 'ready', job_id))
            s.event(job_id,'listening_choice',choice)
        finally: s.close()
        if finish_job:
            return {'ok':True,'job_id':job_id,'listening':choice}
        return {**self.launch(job_id), 'listening':choice}

    def reconcile_save(self,job_id,receipt_id,confirmed_saved,evidence):
        if not evidence.strip():
            raise ValueError('stored-slot verification evidence is required, not edit-buffer status')
        if self.active is not None:
            raise ValueError('cannot reconcile while a device job is running')
        s=self.store()
        try:
            receipt=s.receipt(receipt_id)
            if not receipt or receipt['job_id']!=job_id or receipt['state']!='pending':
                raise ValueError('no uncertain save receipt for this job')
            with s.db:
                if confirmed_saved:
                    payload=json.loads(receipt['payload'])
                    payload['verification']=evidence
                    s.write_receipt(receipt_id,job_id,'saved',payload)
                else:
                    s.db.execute('DELETE FROM receipts WHERE id=?',(receipt_id,))
            s.event(job_id,'save_reconciled:'+receipt_id,{'saved':confirmed_saved,'evidence':evidence})
            return {'ok':True,'job_id':job_id,'requires_resume':True}
        finally: s.close()

    def recover(self):
        s=self.store()
        try:
            s.recover()
            ids=[r[0] for r in s.db.execute("SELECT id FROM jobs WHERE state IN ('prepared','ready','running','interrupted')")]
        finally: s.close()
        # Resume serially, preserving one device owner. A blocked job stays persisted.
        def resume_all():
            self.deliver_notifications()
            for job_id in ids:
                job = self.status(job_id)
                if job['definition'].get('kind') in ('measure_output', 'tone_profile'):
                    result = self.output_control(job_id, 'abort')
                else:
                    result=self.launch(job_id)
                if result.get('state')=='running':
                    self.worker.join()
        threading.Thread(target=resume_all,daemon=True,name='podgo-recover').start()
