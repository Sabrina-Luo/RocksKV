"""Opt-in final-policy integration with the existing Native service.

All configured operations are serialized, including inference, to preserve the
existing dedicated process-counter attribution contract. Native fences, leases,
Outbox, byte validation and CAS remain in NativeRevKVService. This deliberately
does not claim a parallel inference throughput implementation.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial, wraps
import json
import math
import threading
import time

from .access_aware_rebase import Source
from .errors import NativeConflict, NativeNotFound
from .maintenance_controller import RevisionController, integer_period, validate_published, version
from .metric_maintenance import adaptive_decision
from .policy_config import NativePolicyConfig, calibration_identity_matches, economic_qualification, load_calibration_profile, strict_json
from .policy_runtime import benefit_allows_load
from .selective_admission import SelectiveExternalAdmission, POLICY_REUSE_QUALIFIED_V5
from .service import NativeRevKVService


def serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._policy_lock:
            return method(self, *args, **kwargs)
    return call


class ConfiguredNativeRevKVService(NativeRevKVService):
    def __init__(self, *args, policy_config, policy_runtime=None, **kwargs):
        if type(policy_config) is not NativePolicyConfig:
            raise TypeError('policy_config must be NativePolicyConfig')
        self.policy_config = policy_config
        self._profile = load_calibration_profile(policy_config.maintenance.economic.calibration_profile)
        self._policy_lock = threading.RLock()
        self._policy_runtime = policy_runtime
        self._policy_engine_incarnation = None
        self._policy_compatibility = None
        self._policy_attestation = None
        self._policy_capacity = None
        self._policy_calibration_identity_verified = False
        self._policy_runtime_status = 'NO_LIVE_RUNTIME_OBSERVATION'
        self._policy_total_tokens = 0
        self._policy_last_tokens = {}
        self._policy_last_document = None
        self._policy_last_decision = {}
        self._policy_elapsed_ns = 0
        self._policy_decision_count = 0
        self._admission = SelectiveExternalAdmission(POLICY_REUSE_QUALIFIED_V5,
            min_load_candidate_tokens=policy_config.cache_admission.min_load_candidate_tokens)
        self._profile_data = self._profile.snapshot()
        c = deepcopy(self._profile_data['policy'])
        e = policy_config.maintenance.economic
        c.update(completed_intervals=e.completed_intervals,
                 queries_per_completed_interval=e.queries_per_completed_interval,
                 metric_confirmation_boundaries=policy_config.maintenance.metric.confirmation_boundaries)
        c['domain']['apc_fraction_min'] = e.min_tail_apc_fraction
        self._maintenance = RevisionController(c, c['context_signature'])
        self.selector_geometry_heuristics = policy_config.selector.heuristics
        r = policy_config.resources
        kwargs.update(natural_compaction_on_patch=False, rebuild_policy=r.rebuild_policy,
                      max_eager_tasks=r.max_eager_tasks, cache_observation_ttl_seconds=r.cache_observation_ttl_seconds)
        super().__init__(*args, **kwargs)

    @classmethod
    def open(cls, database_path, *, policy_config, policy_runtime=None, **kwargs):
        # Reuse the original factory's resource cleanup and private Native ABI
        # opening. It invokes cls only as a constructor, so partial adds the
        # immutable policy without a second database implementation.
        kwargs.setdefault("prepared_prompt_reuse", True)
        constructor = partial(cls, policy_config=policy_config, policy_runtime=policy_runtime)
        return NativeRevKVService.open.__func__(constructor, database_path, **kwargs)

    def _source(self, tenant, doc):
        return Source.read(self.store.get_policy_metadata(tenant, doc))

    def _forget(self, key, reason):
        s = self._maintenance.states.pop(key, None)
        if s is not None:
            self._maintenance._invalidate(key, s, reason)
        self._policy_last_tokens.pop(key, None)
        self._policy_last_decision.pop(key, None)
        # Out-of-band changes invalidate global admission observations too;
        # physical availability and authority are still checked by Native.
        self._admission = SelectiveExternalAdmission(POLICY_REUSE_QUALIFIED_V5,
            min_load_candidate_tokens=self.policy_config.cache_admission.min_load_candidate_tokens)

    def _bind(self, tenant, doc):
        key = (tenant, doc)
        source = self._source(tenant, doc)
        state = self._maintenance.states.get(key)
        if state is not None and version(state.source) != version(source):
            self._forget(key, 'EXTERNAL_WRITE_OR_GENERATION_CHANGE')
            state = None
        if state is None:
            self._maintenance.commit(key, source)
        return key, source

    def _runtime(self):
        try:
            observation = None if self._policy_runtime is None else self._policy_runtime.observation()
        except (OSError, RuntimeError, ValueError) as exc:
            observation = None
            self._policy_runtime_status = type(exc).__name__
        capacity = None if observation is None else observation.get('actual_apc_capacity_tokens')
        incarnation = None if observation is None else observation.get('process_incarnation')
        signature = None if observation is None else observation.get('compute_signature')
        valid = (type(capacity) is int and capacity > 0 and incarnation is not None and signature == self.compute_signature)
        if not valid:
            capacity = None
        verified = bool(valid and observation.get('calibration_identity_verified') is True)
        current = (incarnation, signature, capacity, verified, None if observation is None else observation.get('history_epoch'))
        self._policy_compatibility = observation.get('calibration_compatibility') if verified else None
        self._policy_attestation = None if observation is None else observation.get('attestation')
        if self._policy_engine_incarnation is not None and current != self._policy_engine_incarnation:
            # Clear all query evidence, not successful Native business ages.
            for key, s in self._maintenance.states.items():
                self._maintenance._invalidate(key, s, 'ENGINE_INCARNATION_OR_CAPACITY_CHANGED')
                s.metric_streak = 0; s.receipt = None
            # A counter/proof epoch change does not erase Source-bound prompt
            # counts that this service itself completed. Preserve this Metric
            # pressure history unless the physical engine/signature/pool changed.
            if self._policy_engine_incarnation[:3] != current[:3]:
                self._policy_total_tokens = 0; self._policy_last_tokens.clear()
                self._policy_last_document = None
            self._admission = SelectiveExternalAdmission(POLICY_REUSE_QUALIFIED_V5,
                min_load_candidate_tokens=self.policy_config.cache_admission.min_load_candidate_tokens)
        self._policy_engine_incarnation = current
        self._policy_capacity = capacity
        self._policy_calibration_identity_verified = verified
        self._policy_runtime_status = 'LIVE_CAPACITY_OBSERVED' if valid else 'ACTUAL_APC_CAPACITY_UNKNOWN'
        return capacity

    def _business(self, method, tenant, doc, *args, **kwargs):
        try:
            key, before = self._bind(tenant, doc)
        except NativeNotFound:
            key, before = (tenant, doc), None
        result = method(tenant, doc, *args, **kwargs)  # failure produces no event
        after = self._source(tenant, doc)
        state = self._maintenance.states.get(key)
        if state is None:
            self._maintenance.commit(key, after)
        elif version(after) == version(state.source):
            return result  # idempotent replay, or nested save/patch already noted
        elif before is not None and after.epoch == before.epoch and after.generation == before.generation and after.revision == before.revision+1:
            self._maintenance.commit(key, after, hunks=1)
        else:
            self._forget(key, 'UNOBSERVED_BUSINESS_HISTORY')
            self._maintenance.commit(key, after)
        s = self._maintenance.states[key]
        m = self.policy_config.maintenance
        if before is not None and m.mode == 'FIXED' and s.identity_valid and s.age >= m.fixed_interval:
            self._publish(key, after, {'action': True, 'trigger_source': 'FIXED_SUCCESSFUL_UPDATE_BOUNDARY'})
            result = dict(result, **self.store.get_policy_metadata(tenant, doc))
            result['maintenance_policy'] = deepcopy(self._policy_last_decision[key])
        return result

    @serialized
    def create(self, tenant_id, doc_id, *args, **kwargs):
        return self._business(super().create, tenant_id, doc_id, *args, **kwargs)

    @serialized
    def patch(self, tenant_id, doc_id, *args, **kwargs):
        return self._business(super().patch, tenant_id, doc_id, *args, **kwargs)

    @serialized
    def patch_multi(self, tenant_id, doc_id, *args, **kwargs):
        return self._business(super().patch_multi, tenant_id, doc_id, *args, **kwargs)

    @serialized
    def save_document(self, tenant_id, doc_id, *args, **kwargs):
        # Native save takes request_id positionally and the Key as keywords.
        # Other business methods take the Key positionally. Preserve the
        # Native transport contract while observing the same business event.
        def save(tenant, doc, *values, **options):
            return super(ConfiguredNativeRevKVService, self).save_document(
                *values, tenant_id=tenant, doc_id=doc, **options)
        return self._business(save, tenant_id, doc_id, *args, **kwargs)

    @serialized
    def delete(self, tenant_id, doc_id, *args, **kwargs):
        result = super().delete(tenant_id, doc_id, *args, **kwargs)
        self._forget((tenant_id, doc_id), 'DOCUMENT_DELETED')
        return result

    @serialized
    def compact(self, tenant_id, doc_id, *args, **kwargs):
        result = super().compact(tenant_id, doc_id, *args, **kwargs)
        self._forget((tenant_id, doc_id), 'EXPLICIT_NATIVE_MAINTENANCE')
        # Reaccumulate history after a byte-verified fresh Base.
        key, source = self._bind(tenant_id, doc_id)
        if source.age == 0:
            self._maintenance.states[key].identity_valid = True
        return result

    @serialized
    def rebase(self, tenant_id, doc_id, *args, **kwargs):
        result = super().rebase(tenant_id, doc_id, *args, **kwargs)
        self._forget((tenant_id, doc_id), 'EXPLICIT_NATIVE_REBASE')
        key, source = self._bind(tenant_id, doc_id)
        if source.age == 0: self._maintenance.states[key].identity_valid = True
        return result

    def _publish(self, key, before, decision):
        decision['source'] = asdict(before)  # Observability: exact authority consumed by this publication.
        self._maintenance.begin(key, before)
        try:
            tenant, doc = key
            NativeRevKVService.compact(self, tenant, doc, f'policy:{before.epoch}:{before.generation}:{before.revision}',
                expected_epoch=before.epoch, expected_generation=before.generation, expected_revision=before.revision)
            after = self._source(tenant, doc)
            validate_published(self, tenant, doc, after)
            if not self._maintenance.published(key, before, after, succeeded=True):
                raise ValueError('Native publication did not preserve content/Revision')
            decision.update(actual_publication=True, target=asdict(after))
        except NativeConflict as exc:
            self._maintenance.published(key, before, before, succeeded=False)
            decision.update(actual_publication=False, publication_error=exc.code)
        self._policy_last_decision[key] = deepcopy(decision)

    def _decide(self, tenant, doc, key, source, capacity):
        m = self.policy_config.maintenance; s = self._maintenance.states[key]
        if m.mode in ('NEVER', 'FIXED'):
            return {'action': False, 'trigger_source': m.mode}
        if capacity is None or not s.identity_valid:
            s.metric_streak = 0
            return {'action': False, 'trigger_source': 'SAFE_KEEP', 'reason': 'UNKNOWN_RUNTIME_CAPACITY_OR_BUSINESS_AGE'}
        cache = []
        def geometry():
            if not cache:
                last = self._policy_last_tokens.get(key)
                pressure = self._policy_total_tokens - (last or 0)
                cache.append(adaptive_decision(self, tenant, doc, source, s.receipt,
                    None if last is None else -1, [{'prompt_tokens': pressure}], capacity,
                    capture_geometry=True, config=m.metric))
            return cache[0]
        def metric():
            return geometry() if source.age >= m.metric.min_generation_updates else None
        reasons = economic_qualification(self.policy_config, self._profile,
            compute_signature=self.compute_signature, actual_capacity=capacity, compatibility=self._policy_compatibility)
        if not self._policy_calibration_identity_verified:
            reasons.append('LIVE_MODEL_HARDWARE_IDENTITY_NOT_ATTESTED')
        if m.mode == 'ADAPTIVE' and not reasons:
            decision = self._maintenance.decide(key, source, self.store.get_policy_metadata(tenant, doc), metric=metric, geometry=geometry)
        else:
            fallback = metric() if s.pending_candidate else None
            raw = bool(fallback and fallback['action'])
            s.metric_streak = s.metric_streak+1 if raw else 0
            decision = dict(action=s.pending_candidate and s.metric_streak >= m.metric.confirmation_boundaries,
                trigger_source='ORIGINAL_METRIC' if m.mode == 'METRIC' else 'METRIC_FALLBACK',
                metric_raw_qualifies=raw, metric_shadow_streak=s.metric_streak,
                fallback=fallback, profile_qualification_failures=reasons)
        if (source.epoch, source.revision) in s.attempted:
            decision.update(action=False, trigger_source='SAFETY_REJECT')
        return decision

    @serialized
    def analyze(self, tenant_id, doc_id, question, mode='auto', **kwargs):
        owned = {'selector_cost_calibration', 'external_load', 'external_store', 'external_wait_for_store', 'external_store_view_guard'}
        if owned.intersection(kwargs):
            raise TypeError('configured service owns Selector prices and external-cache controls')
        if kwargs.get('compare_full', False):
            raise TypeError('configured receipt windows require one inference; compare_full is unsupported')
        if not isinstance(question, str) or not question or mode not in {'auto','auto_cache_aware','full','full_latest','ordered','delta','folded','folded_updates_v2','latest_blocks'}:
            raise TypeError('invalid question or configured request mode')
        if kwargs.pop('use_kv_cache', True) is not True:
            raise TypeError('configured service owns external-cache admission')
        if 'business_question' in kwargs and kwargs.get('answer_protocol') is not None and question != kwargs['answer_protocol']+kwargs['business_question']:
            raise TypeError('question must equal answer_protocol + business_question')
        started = time.perf_counter_ns()
        key, source = self._bind(tenant_id, doc_id)
        capacity = self._runtime()
        decision = self._decide(tenant_id, doc_id, key, source, capacity)
        if decision['action']: self._publish(key, source, decision)
        self._policy_last_decision[key] = deepcopy(decision)
        key, source = self._bind(tenant_id, doc_id)
        elapsed = time.perf_counter_ns()-started
        self._policy_elapsed_ns += elapsed; self._policy_decision_count += 1
        if mode == 'auto': mode = 'auto_cache_aware'
        cal = None
        if self._profile.reference_qualified and self._policy_calibration_identity_verified and capacity is not None and calibration_identity_matches(self._profile,self.compute_signature,self._policy_compatibility):
            cal = (strict_json(self.policy_config.selector.cost_calibration_json)
                if self.policy_config.selector.cost_calibration_json else deepcopy(self._profile_data['selector']))
            if cal['apc_capacity_tokens'] != capacity:
                cal = None  # Never substitute configured capacity for actual capacity.
            else:
                sc = self.policy_config.selector
                cal.update(hysteresis_abs_ms=sc.hysteresis_abs_ms, hysteresis_relative=sc.hysteresis_relative,
                    switch_penalty_ms=sc.switch_penalty_ms, short_window_requests=sc.short_window_requests)
        identity = json.dumps((self.database_id, key, source.epoch))
        srcid = json.dumps((identity, version(source)))
        genid = json.dumps((source.epoch, source.generation, source.base))
        admission = self._admission.decide(document_identity=identity, source_identity=srcid,
            generation_identity=genid, other_documents_between=self._policy_last_document is not None and self._policy_last_document != key)
        cost_reader = getattr(self._policy_runtime, 'past_load_cost', None)
        cost = cost_reader(key, source) if callable(cost_reader) else None
        allowed, benefit_reason = benefit_allows_load(self.policy_config.cache_admission, cost)
        if not allowed and admission.external_load:
            admission = replace(admission, external_load=False, use_kv_cache=admission.external_store, reason=benefit_reason)
        options = admission.service_options()
        if mode == 'auto_cache_aware': kwargs['selector_cost_calibration'] = cal
        call = lambda: super(ConfiguredNativeRevKVService, self).analyze(tenant_id, doc_id, question, mode=mode, **options, **kwargs)
        try:
            response = (call() if self._policy_runtime is None else
                self._policy_runtime.run(call, measure=True, measurement_id=kwargs.get('profile_request_id')))
        except BaseException:
            self._maintenance._invalidate(key, self._maintenance.states[key], 'FAILED_OR_UNOBSERVED_QUERY')
            self._maintenance.states[key].metric_streak = 0
            raise
        response = dict(response)
        self._accept_completion(key, source, response, identity, srcid, genid, admission)
        response['selector_policy_calibration'] = ('UNAVAILABLE_GEOMETRY_FALLBACK' if cal is None else 'OPERATOR_SUPPLIED_PRICES_NOT_V465_MEASURED' if self.policy_config.selector.cost_calibration_json else 'REFERENCE_CALIBRATION')
        response['maintenance_policy'] = dict(decision=decision, controller_elapsed_ms=elapsed/1e6,
            profile_id=self._profile.profile_id, runtime_status=self._policy_runtime_status)
        response['policy_cache_admission'] = dict(**admission.evidence(), benefit_reason=benefit_reason)
        return response

    def _accept_completion(self, key, source, result, identity, srcid, genid, admission):
        # A writer outside this facade can race its locks: re-read authority
        # after inference before accepting any observation or completed tokens.
        if self._source(*key) != source:
            self._forget(key, 'LATE_QUERY_AFTER_EXTERNAL_WRITE')
            return
        doc = result.get('document') or {}
        binding = (doc.get('epoch'), doc.get('generation'), doc.get('revision'), doc.get('sha256'))
        expected = (source.epoch, source.generation, source.revision, source.sha256)
        measured = result.get('request_kv_metrics') or {}
        prompt = result.get('prompt_tokens')
        if binding != expected or type(prompt) is not int or prompt <= 0:
            self._forget(key, 'UNKNOWN_OR_MISMATCHED_COMPLETION_IDENTITY')
            return
        self._policy_total_tokens += prompt
        self._policy_last_tokens[key] = self._policy_total_tokens
        self._policy_last_document = key
        receipt = {k: measured.get(k) for k in ('prompt_tokens', 'apc_accepted_tokens', 'external_accepted_tokens', 'remaining_prefill_tokens')}
        valid = (measured.get('metrics_status') == 'DIRECT_REQUEST_WINDOW'
            and measured.get('compute_signature') == self.compute_signature
            and measured.get('document_binding') == doc
            and measured.get('prompt_binding') == {k: result.get(k) for k in ('prompt_token_ids_sha256', 'renderer_version', 'prompt_tokens')}
            and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 and v == int(v) for v in receipt.values())
            and receipt['prompt_tokens'] == prompt
            and receipt['apc_accepted_tokens']+receipt['external_accepted_tokens']+receipt['remaining_prefill_tokens'] == prompt)
        state = self._maintenance.states[key]
        if not valid:
            self._maintenance._invalidate(key, state, 'UNQUALIFIED_QUERY_CACHE_RECEIPT')
            state.metric_streak = 0; state.receipt = None
            return
        receipt.update(source=asdict(source), selected_view=result.get('selected_view'), renderer_version=result.get('renderer_version'))
        self._maintenance.completed(key, source, receipt)
        # Prometheus counter deltas are floats even for byte counts. Convert
        # only exact finite nonnegative integers; missing/invalid data stays
        # UNKNOWN, never a fabricated zero or a seeded cache observation.
        raw_store_bytes=measured.get('external_store_bytes')
        store_bytes=(int(raw_store_bytes) if type(raw_store_bytes) in (int,float)
            and math.isfinite(raw_store_bytes) and raw_store_bytes>=0
            and raw_store_bytes==int(raw_store_bytes) else None)
        self._admission.observe(document_identity=identity, source_identity=srcid, generation_identity=genid,
            decision=admission, prompt_tokens=prompt, apc_accepted_tokens=int(receipt['apc_accepted_tokens']),
            external_accepted_tokens=int(receipt['external_accepted_tokens']), direct_settled_window=True,
            store_offered_chunks=None, store_transfer_bytes=store_bytes, selected_view=result.get('selected_view'),
            shared_base_aligned_tokens=result.get('shared_base_aligned_tokens'),
            shared_prefix_covered_tokens=(result.get('shared_prefix_owner_status') or {}).get('covered_tokens'),
            shared_prefix_missing_chunks=(result.get('shared_prefix_owner_status') or {}).get('missing_chunk_count'),
            store_executed=bool((result.get('external_cache_admission') or {}).get('store')))

    @property
    def internal_request_metrics_available(self):
        return self._policy_runtime is not None

    @serialized
    def health(self):
        if self._policy_runtime is not None:self._runtime()
        result = super().health()
        result['capabilities']['configured_final_maintenance'] = True
        result['capabilities']['internal_exclusive_request_metrics'] = self.internal_request_metrics_available
        result['effective_policy'] = dict(config=self.policy_config.snapshot(), profile_id=self._profile.profile_id,
            profile_sha256=self._profile.sha256, economic_period=integer_period(0,self._profile_data['policy']['proxy']['b_low'],self._profile_data['policy']['proxy']['c_proxy_high']), reference_profile_qualified=self._profile.reference_qualified,
            actual_apc_capacity_tokens=self._policy_capacity, live_calibration_identity_verified=self._policy_calibration_identity_verified, runtime_status=self._policy_runtime_status,
            economic_qualification_failures=economic_qualification(self.policy_config, self._profile,
                compute_signature=self.compute_signature, actual_capacity=self._policy_capacity,compatibility=self._policy_compatibility)+([] if self._policy_calibration_identity_verified else ['LIVE_MODEL_HARDWARE_IDENTITY_NOT_ATTESTED']),
            concurrency='SERIALIZED_CONFIGURED_SERVICE_EXCLUSIVE_COUNTER_WINDOWS',
            history_persistence='VOLATILE_REACCUMULATE_ON_REOPEN',
            controller_decisions=self._policy_decision_count, controller_elapsed_ms=self._policy_elapsed_ns/1e6)
        ep = result['effective_policy']
        ep['actual_compute_cache_signature'] = self.compute_signature
        ep['reference_compute_cache_signature'] = self._profile_data['policy']['context_signature']
        ep['runtime_attestation'] = self._policy_attestation
        ep['status'] = ('SAFE_KEEP' if self._policy_capacity is None else 'LIVE_QUALIFIED' if not ep['economic_qualification_failures'] else 'METRIC_FALLBACK')
        ep['selector_calibration_status'] = 'REFERENCE_COMPATIBLE' if self._policy_calibration_identity_verified and self._policy_capacity==self._profile_data['selector']['apc_capacity_tokens'] and calibration_identity_matches(self._profile,self.compute_signature,self._policy_compatibility) else 'GEOMETRY_FALLBACK'
        return result

    @serialized
    def close(self):
        return super().close()
