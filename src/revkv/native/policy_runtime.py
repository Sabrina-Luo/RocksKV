"""Live engine observations for the opt-in, exclusive Native policy service.

Counter windows reuse the existing production collector. APC capacity comes
from the engine's cache_config_info gauge, never the policy's configured price.
Engines not exporting this fact remain UNKNOWN and cannot trigger maintenance.
"""
from __future__ import annotations

from revkv.product.request_metrics import ExclusiveRequestMetrics, _fetch, parse_metrics


class LivePolicyRuntime(ExclusiveRequestMetrics):
    def __init__(self, *, identity_observer=None, **kwargs):
        super().__init__(**kwargs)
        self.identity_observer = identity_observer
        self.history_epoch = 0
        self._last_counters = None
        self.last_observation = {}

    def observation(self):
        # Live private telemetry and runtime approval are not distributed.
        from .external_dependency import require_external_dependency
        require_external_dependency()
        payload, source = _fetch(self.vllm_url)
        rows = parse_metrics(payload)
        starts = [v for n, _, v in rows if n == 'process_start_time_seconds']
        daser_payload, daser_source = _fetch(self.daser_url)
        daser_starts = require_external_dependency()
        incarnation = (starts[0], daser_starts[0]) if len(starts) == len(daser_starts) == 1 else None
        caches = [labels for n, labels, v in rows if n == 'vllm:cache_config_info' and v == 1]
        capacity = None
        if len(caches) == 1:
            labels = caches[0]
            blocks, size = labels.get('num_gpu_blocks', ''), labels.get('block_size', '')
            if blocks.isdecimal() and size.isdecimal() and labels.get('enable_prefix_caching', '').lower() == 'true':
                if int(blocks) > 0 and int(size) > 0:
                    capacity = int(blocks) * int(size)
        # Operator-provided signature alone does not prove hardware/model
        # identity. An owned runtime may supply a live incarnation-bound bridge.
        observer = self.identity_observer
        att = (None if observer is None else observer.observe(incarnation=incarnation)
            if hasattr(observer, 'observe') else observer())
        if isinstance(att, dict) and att.get('capacity_verified') is True:
            observed = att.get('actual_apc_capacity_tokens')
            if type(observed) is int and observed > 0:
                if capacity is not None and capacity != observed:
                    att = dict(att, verified=False,capacity_verified=False,status=dict(status='NOT_QUALIFIED',reason='CAPACITY_GAUGE_AND_ALLOCATION_LOG_DISAGREE')); capacity = None
                else: capacity = observed
        contradictory = len(caches)>1 or (len(caches)==1 and caches[0].get('enable_prefix_caching','').lower()=='false')
        if contradictory:
            capacity = None
            if isinstance(att,dict):
                att = dict(att,verified=False,capacity_verified=False,status=dict(status='NOT_QUALIFIED',reason='LIVE_ENGINE_METRICS_CONTRADICT_OR_AMBIGUOUS'))
        if hasattr(observer, 'observe') and isinstance(att,dict) and att.get('capacity_verified') is not True:
            capacity = None
        counters = {n:sum(v for name, _, v in rows if name == n) for n in
            ('vllm:request_success_total','vllm:prefix_cache_hits_total','vllm:external_prefix_cache_hits_total')}
        reset = bool(self._last_counters and self._last_counters[0] == incarnation and
            any(v < self._last_counters[1][n] for n,v in counters.items()))
        if reset: self.history_epoch += 1
        self._last_counters = incarnation, counters
        identity_verified = bool(isinstance(att, dict)
            and att.get('verified') is True
            and incarnation is not None and att.get('process_incarnation') == incarnation
            and att.get('compute_signature') == self.compute_signature)
        self.last_observation = {'actual_apc_capacity_tokens': capacity,
                'calibration_identity_verified': identity_verified and not reset,
                'calibration_compatibility': att.get('compatibility') if identity_verified and not reset else None,
                'attestation': None if not isinstance(att,dict) else att.get('status'),
                'history_epoch': self.history_epoch, 'counter_reset': reset,
                'process_incarnation': incarnation,
                'capacity_source': source, 'daser_incarnation_source': daser_source,
                'compute_signature': self.compute_signature}
        return dict(self.last_observation)

    def run(self, call, **kwargs):
        result = super().run(call, **kwargs)
        receipt = result.get('request_kv_metrics') or {}
        if receipt.get('metrics_status') != 'DIRECT_REQUEST_WINDOW':
            self.history_epoch += 1
        elif hasattr(self.identity_observer, 'completed'):
            self.identity_observer.completed(result)
        return result


def benefit_allows_load(config, observation):
    """An optional extra cost gate can restrict V5 loads, never authorize one.

    Only a trusted runtime adapter may supply a prior, identity-bound cost pair.
    The standard counter collector cannot measure a counterfactual recompute
    price, so nonzero cost thresholds conservatively skip when this is unknown.
    """
    from .policy_config import number
    if config.minimum_savings_ms == config.minimum_savings_ratio == 0:
        return True, 'V465_REUSE_GATE_ONLY'
    if not isinstance(observation, dict) or observation.get('qualified_past_exact_source') is not True:
        return False, 'PAST_EXACT_SOURCE_COST_UNKNOWN'
    for name in ('load_ms', 'recompute_ms'):
        number(observation.get(name), name)
    load, recompute = observation['load_ms'], observation['recompute_ms']
    accepted = recompute-load >= max(config.minimum_savings_ms, recompute*config.minimum_savings_ratio)
    return accepted, 'PAST_COST_BENEFIT_QUALIFIED' if accepted else 'PAST_COST_BENEFIT_BELOW_THRESHOLD'
