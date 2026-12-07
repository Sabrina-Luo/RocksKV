"""Final V46.5 controller extracted without benchmark imports.

Archived modules remain unchanged. Callers serialize transitions and supply
authoritative Native identities. See V46.6 default-equivalence evidence.
"""
from collections import deque
from dataclasses import asdict
from copy import deepcopy
from fractions import Fraction
import hashlib
from typing import Any


def integer_period(A: float, b: float, B: float) -> int | None:
    """Smallest k with b*k*(k+1)>=2*(B-A); None means no finite minimum."""
    a, slope, capital = map(lambda x: Fraction(str(x)), (A, b, B))
    c = capital-a
    if slope < 0: raise ValueError('negative slope needs a bounded-domain model')
    if c <= 0: return 1
    if slope == 0: return None
    lo, hi = 1, 1
    while slope*hi*(hi+1) < 2*c: hi *= 2
    while lo < hi:
        m = (lo+hi)//2
        if slope*m*(m+1) >= 2*c: hi=m
        else: lo=m+1
    return lo

def version(source):
    """Bind all economic observations to the Native document incarnation."""
    return (source.epoch, source.generation, source.revision, source.base, source.sha256)

class DocumentState:
    def __init__(self, source):
        self.source = source
        self.age = 0
        self.updates = 0
        self.hunks = 0
        self.open_queries = 0
        self.completed = deque(maxlen=4)
        self.receipt = None
        self.metric_streak = 0
        self.attempted = set()
        self.identity_valid = source.revision == source.base == 1

class LifecycleController:
    def __init__(self, config: dict[str, Any], signature: str):
        if config['context_signature'] != signature: raise ValueError('model identity mismatch')
        self.config, self.states = config, {}
        self.trace = []

    def commit(self, key, source, *, hunks=0):
        if key not in self.states:
            self.states[key] = DocumentState(source)
            return
        s = self.states[key]
        if source.epoch != s.source.epoch or source.generation != s.source.generation or source.revision <= s.source.revision:
            s.identity_valid = False
        # Count one successful business transaction, including multi-hunk ones.
        if s.updates: s.completed.append(s.open_queries)
        s.open_queries = 0
        s.updates += 1
        s.age += 1
        s.hunks += hunks
        s.source = source

    def begin(self, key, source):
        s=self.states[key]
        attempt=(source.epoch,source.revision)
        if attempt in s.attempted: raise ValueError('duplicate publication attempt')
        s.attempted.add(attempt)

    def published(self, key, before, after, *, succeeded):
        s=self.states[key]
        verified=(succeeded and after.epoch==before.epoch and after.revision==before.revision
            and after.sha256==before.sha256 and after.generation==before.generation+1
            and after.base==after.revision)
        if verified:
            s.source=after; s.age=0; s.hunks=0; s.metric_streak=0; s.receipt=None
        return verified

    def completed(self, key, source, receipt):
        s=self.states[key]
        if version(s.source)!=version(source): raise ValueError('completed stale receipt')
        s.open_queries+=1
        s.receipt={k:receipt.get(k) for k in ('selected_view','renderer_version','apc_accepted_tokens',
            'external_accepted_tokens','remaining_prefill_tokens','prompt_tokens')}

def validate_published(service, tenant, doc_id, source):
    """Paid post-CAS Native byte validation, separate from decision timing."""
    metadata=service.store.get_policy_metadata(tenant,doc_id)
    if (metadata['document_epoch'],metadata['generation'],metadata['revision'],metadata['base_revision'],metadata['sha256']) != version(source):
        raise ValueError('publication metadata/Base drift')
    value=service.get(tenant,doc_id)
    if (value['document_epoch'],value['generation'],value['revision'],value['sha256']) != (
            source.epoch,source.generation,source.revision,source.sha256): raise ValueError('publication identity drift')
    if hashlib.sha256(value['content_utf8'].encode()).hexdigest()!=source.sha256: raise ValueError('publication bytes drift')
    return True

RECEIPT_FIELDS=('source','selected_view','renderer_version','prompt_tokens','apc_accepted_tokens','external_accepted_tokens','remaining_prefill_tokens')

class RevisionController(LifecycleController):
    def __init__(self,config,signature):
        super().__init__(config,signature)
        if config['schema']!='rockskv.v464.revision-economic.v1':raise ValueError('unknown revision policy')
        p=config['proxy']
        if not (0<p['b_low']<=p['b_point']<=p['b_high'] and 0<p['c_proxy_low']<=p['c_proxy_point']<=p['c_proxy_high']):raise ValueError('nonpositive proxy')
        self.interval_trace=[];self.interval_dropped=0;self.global_completed=0

    def _record(self,row):
        if len(self.interval_trace)<4096:self.interval_trace.append(row)
        else:self.interval_dropped+=1

    def _open(self,source,reason):
        return dict(source=asdict(source),business_age=source.age,queries=[],competing_queries=0,competing_prompt_tokens=0,
            competing_documents={},start_reason=reason,closed=False)

    def _invalidate(self,key,s,reason):
        self._record(dict(document_key=key,kind='EVIDENCE_INVALIDATION',reason=reason,source=asdict(s.source),
            discarded_open=deepcopy(s.interval_open),discarded_closed_count=len(s.interval_ended)))
        s.interval_ended.clear();s.interval_open=None;s.last_growth=None

    def commit(self,key,source,*,hunks=0):
        first=key not in self.states;old=None if first else self.states[key].source
        if old and old.epoch==source.epoch and old.generation==source.generation and source.revision<=old.revision:
            raise ValueError('commit must represent a successful new business revision')
        if old and old.epoch!=source.epoch:
            self._invalidate(key,self.states[key],'DOCUMENT_EPOCH_CHANGED');self.states.pop(key);first=True;old=None
        changed=old is not None and (old.generation!=source.generation or source.revision!=old.revision+1)
        if changed:self._invalidate(key,self.states[key],'EXTERNAL_GENERATION_OR_UNOBSERVED_UPDATE')
        if old and not changed:
            s=self.states[key]
            if s.interval_open is not None:
                closed=deepcopy(s.interval_open);closed.update(closed=True,closed_by=asdict(source),closed_after_successful_business_update=True)
                s.interval_ended.append(closed);self._record(dict(document_key=key,kind='CLOSED_BUSINESS_INTERVAL',**closed))
        super().commit(key,source,hunks=hunks);s=self.states[key]
        if first:s.completed=deque(maxlen=self.config['completed_intervals']);s.interval_ended=deque(maxlen=self.config['completed_intervals']);s.interval_open=None;s.last_growth=None;s.pending_candidate=False
        else:s.pending_candidate=True
        if changed:s.metric_streak=0;s.receipt=None
        if old is not None:s.interval_open=self._open(source,'SUCCESSFUL_BUSINESS_UPDATE')

    def completed(self,key,source,receipt):
        s=self.states[key]
        if version(s.source)!=version(source) or receipt.get('source')!=asdict(source):raise ValueError('late or mismatched completed receipt')
        clean={k:deepcopy(receipt.get(k)) for k in RECEIPT_FIELDS}
        if not all(clean[k] is not None for k in RECEIPT_FIELDS):raise ValueError('incomplete measured receipt')
        if not (clean['prompt_tokens']>0 and 0<=clean['apc_accepted_tokens']<=clean['prompt_tokens'] and 0<=clean['external_accepted_tokens']<=clean['prompt_tokens']):raise ValueError('invalid measured receipt counters')
        super().completed(key,source,clean)
        for other,st in self.states.items():
            current=st.interval_open
            if current is None:continue
            if other==key:
                if current['source']!=asdict(source):raise ValueError('current interval Source changed')
                current['queries'].append(clean)
            else:
                current['competing_queries']+=1;current['competing_prompt_tokens']+=clean['prompt_tokens']
                current['competing_documents'][key]=current['competing_documents'].get(key,0)+1
        self.global_completed+=1

    def interval_qualification(self,s,source):
        history=list(s.interval_ended);fail=[];d=self.config['domain'];required=self.config['completed_intervals']
        if len(history)!=required:fail.append('FOUR_COMPLETED_BUSINESS_INTERVALS_REQUIRED' if required==4 else f'{required}_COMPLETED_BUSINESS_INTERVALS_REQUIRED')
        for i,h in enumerate(history):
            hs=h['source'];qs=h['queries']
            if not h['closed'] or not h['closed_after_successful_business_update']:fail.append(f'INTERVAL_{i}_NOT_CLOSED_AFTER_SUCCESS')
            if (hs['epoch'],hs['generation'],hs['base'])!=(source.epoch,source.generation,source.base):fail.append(f'INTERVAL_{i}_INCARNATION_OR_BASE_MISMATCH')
            if hs['revision']>=source.revision:fail.append(f'INTERVAL_{i}_NOT_PAST')
            if len(qs)!=self.config['queries_per_completed_interval']:fail.append(f'INTERVAL_{i}_QUERY_COUNT_NOT_TWO' if self.config['queries_per_completed_interval']==2 else f'INTERVAL_{i}_QUERY_COUNT_NOT_{self.config["queries_per_completed_interval"]}')
            if any(q['source']!=hs for q in qs):fail.append(f'INTERVAL_{i}_MIXED_SOURCE')
            if any(q['selected_view']!=d['representation'] or q['renderer_version']!=d['renderer'] for q in qs):fail.append(f'INTERVAL_{i}_REPRESENTATION_OR_RENDERER')
            if any(q['external_accepted_tokens']!=0 for q in qs):fail.append(f'INTERVAL_{i}_EXTERNAL_RECOVERY')
            if not qs or not d['apc_fraction_min']<=qs[-1]['apc_accepted_tokens']/qs[-1]['prompt_tokens']<=d['apc_fraction_max']:fail.append(f'INTERVAL_{i}_TAIL_APC_BELOW_FROZEN_THRESHOLD')
        return not fail,fail,history

    def decide(self,key,source,metadata,*,metric,geometry):
        s=self.states[key];p=self.config['proxy'];d=self.config['domain']
        actual=tuple(metadata[k] for k in ('document_epoch','generation','revision','base_revision','sha256'))
        if version(source)!=version(s.source) or actual!=version(source):raise ValueError('Native authority changed')
        if s.identity_valid and s.age!=source.age:raise ValueError('successful business age drift')
        fallback=metric() if s.pending_candidate else None
        raw=bool(fallback and fallback['action']);s.metric_streak=s.metric_streak+1 if raw else 0
        shadow=bool(s.pending_candidate and s.metric_streak>=self.config.get('metric_confirmation_boundaries',2))
        # The ablation executes identical arithmetic and authority reads. Only
        # whether this due result gates its extra action differs between B/C.
        period=integer_period(0,p['b_low'],p['c_proxy_high'])
        due=Fraction(str(p['b_low']))*s.age*(s.age+1)>=2*Fraction(str(p['c_proxy_high']))
        intervals_ok,failures,history=self.interval_qualification(s,source)
        first=bool(s.interval_open is not None and s.interval_open['source']==asdict(source) and not s.interval_open['queries'])
        if not first:failures.append('NOT_FIRST_QUERY_AFTER_SUCCESSFUL_BUSINESS_UPDATE')
        if not s.identity_valid:failures.append('UNKNOWN_BUSINESS_AGE_IDENTITY')
        if not p['age_coverage'][0]<=s.age<=p['age_coverage'][1]:failures.append('NATIVE_AGE_OUTSIDE_MEASURED_COVERAGE')
        g=None
        if not failures:
            g=geometry();gi=g.get('native_geometry_identity') or {}
            if tuple(gi.get(k) for k in ('document_epoch','generation','revision','base_revision','sha256'))!=version(source):raise ValueError('Native geometry changed after metadata')
            if not g.get('folded_verified'):failures.append('CURRENT_NATIVE_ORACLE_NOT_VERIFIED')
            if not(d['ratio_min']<=g['effective_ratio']<=d['ratio_max'] and d['base_min']<=g['base_bytes']<=d['base_max'] and d['latest_min']<=g['latest_bytes']<=d['latest_max']):failures.append('CURRENT_GEOMETRY_OUTSIDE_FROZEN_FAMILY')
            if g.get('effective_intervals',0)<max(1,d['minimum_effective_history_fraction']*g.get('history_hunks',0)):failures.append('REPEATED_OVERWRITE_NOT_GROWING_HISTORY')
            if g['intervening_prompt_tokens']>g['apc_capacity_tokens']:failures.append('REAL_PAST_PRESSURE_ABOVE_APC_CAPACITY')
            if s.last_growth and source.revision>s.last_growth[0] and g['effective_change_bytes']<s.last_growth[1]:failures.append('EFFECTIVE_HISTORY_NOT_SUSTAINED')
            s.last_growth=(source.revision,g['effective_change_bytes'])
        qualified=not failures;use_period=self.config['use_economic_gate'];extra=qualified and (due or not use_period)
        action=bool(extra or shadow);events=[]
        if qualified:
            if use_period and not due:events+=['MODEL_NOT_DUE','ECONOMIC_PERIOD_BLOCKS_EXTRA_REBASE']
            elif use_period:events+=['MODEL_DUE']
            else:events+=['STATE_ONLY_DUE']
        if extra and shadow:origin='MODEL_AGREES_WITH_METRIC'
        elif extra:origin='MODEL_DUE_DIFFERS_FROM_METRIC' if use_period else 'STATE_ONLY_DUE'
        elif shadow:origin='METRIC_FALLBACK'
        elif qualified:origin='ECONOMIC_PERIOD_BLOCKS_EXTRA_REBASE'
        else:origin='OUT_OF_DOMAIN'
        events.append(origin)
        if (source.epoch,source.revision) in s.attempted:action=False;origin='SAFETY_REJECT';events.append('SAFETY_REJECT')
        return dict(action=action,trigger_source=origin,decision_events=list(dict.fromkeys(events)),reason=';'.join(failures) if failures else 'COMPLETED_INTERVAL_STATE_QUALIFIED',
            business_age=s.age,generation=source.generation,first_query_after_update=first,completed_intervals=history,
            ended_access_intervals=[len(h['queries']) for h in history],q_hat=sum(len(h['queries']) for h in history)/len(history) if history else None,
            interval_state_qualified=intervals_ok,state_qualified=qualified,state_qualification_failures=failures,current_geometry=g,
            metric_raw_qualifies=raw,metric_shadow_streak=s.metric_streak,metric_shadow_action=shadow,fallback=fallback,
            formula_computed=True,target_period=period,continuous_proxy_period=p['k_star_point'],economic_due=due,use_economic_gate=use_period,
            same_state_no_period_action=bool(qualified or shadow),economic_period_blocks_extra=bool(use_period and qualified and not due and not shadow),
            nontrivial_action_change=bool(action and not shadow),model_extra_action=bool(extra),actual_publication=False,
            b_R=p['b_point'],b_low=p['b_low'],b_high=p['b_high'],c_R=p['c_R_point'],gamma_s=p['gamma_point_ms'],c_proxy=p['c_proxy_point'],
            c_proxy_low=p['c_proxy_low'],c_proxy_high=p['c_proxy_high'],sensitivity_period_range=[p['k_min'],p['k_max']],
            native_safety='AUTHORITY_VALIDATED;EXISTING_CAS_AND_BYTE_CHECK_PENDING',strict_full_model_qualified=False,
            uses_future_events=False,uses_gold=False,uses_model_output=False,uses_document_or_scenario_name=False)

    def published(self,key,before,after,*,succeeded):
        s=self.states[key]
        if version(s.source)!=version(before):raise ValueError('publication callback has stale source')
        valid=super().published(key,before,after,succeeded=succeeded)
        if valid:
            had_business_interval=s.interval_open is not None
            self._invalidate(key,s,'SUCCESSFUL_REBASE_INVALIDATES_OLD_GENERATION_INTERVALS')
            s.pending_candidate=False
            if had_business_interval:s.interval_open=self._open(after,'REQUALIFIED_AFTER_SUCCESSFUL_REBASE')
        return valid
