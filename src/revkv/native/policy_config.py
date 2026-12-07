"""Immutable, opt-in Native policy configuration. No engine budget is invented here."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import get_type_hints


class PolicyConfigError(ValueError):
    code = 'INVALID_POLICY_CONFIGURATION'


def number(value, name, low=0, high=None, *, integer=False, positive=False):
    if type(value) not in ((int,) if integer else (int, float)):
        raise PolicyConfigError(f"{name}: expected {'integer' if integer else 'number'}")
    if not math.isfinite(value) or value < low or (positive and value <= 0) or (high is not None and value > high):
        raise PolicyConfigError(f"{name}: outside permitted range")


@dataclass(frozen=True)
class MetricConfig:
    min_generation_updates: int = 16
    min_effective_edit_ratio: float = .65
    pressure_capacity_multiplier: float = 1.0
    confirmation_boundaries: int = 2

    def __post_init__(self):
        number(self.min_generation_updates, 'min_generation_updates', integer=True, positive=True)
        number(self.min_effective_edit_ratio, 'min_effective_edit_ratio')  # legitimately > 1
        number(self.pressure_capacity_multiplier, 'pressure_capacity_multiplier', positive=True)
        number(self.confirmation_boundaries, 'confirmation_boundaries', integer=True, positive=True)


@dataclass(frozen=True)
class EconomicConfig:
    calibration_profile: str = 'v465-pcie-qwen3'
    completed_intervals: int = 4
    queries_per_completed_interval: int = 2
    min_tail_apc_fraction: float = .8

    def __post_init__(self):
        if not isinstance(self.calibration_profile, str) or not self.calibration_profile:
            raise PolicyConfigError('calibration_profile: expected nonempty profile ID or path')
        number(self.completed_intervals, 'completed_intervals', 1, 64, integer=True)
        number(self.queries_per_completed_interval, 'queries_per_completed_interval', 1, 64, integer=True)
        number(self.min_tail_apc_fraction, 'min_tail_apc_fraction', 0, 1)


@dataclass(frozen=True)
class MaintenanceConfig:
    mode: str = 'ADAPTIVE'
    fixed_interval: int = 64
    metric: MetricConfig = MetricConfig()
    economic: EconomicConfig = EconomicConfig()

    def __post_init__(self):
        if self.mode not in ('NEVER', 'FIXED', 'METRIC', 'ADAPTIVE'):
            raise PolicyConfigError('maintenance.mode: expected NEVER/FIXED/METRIC/ADAPTIVE')
        number(self.fixed_interval, 'fixed_interval', integer=True, positive=True)
        if type(self.metric) is not MetricConfig or type(self.economic) is not EconomicConfig:
            raise PolicyConfigError('maintenance: typed metric/economic required')


@dataclass(frozen=True)
class SelectorHeuristics:
    early_position_fraction: float = .30
    middle_position_fraction: float = .70
    overlap_fraction: float = .25
    redundancy_fraction: float = .25
    early_replacement_floor_bytes: int = 4096
    early_base_divisor: int = 4
    middle_replacement_floor_bytes: int = 2048
    middle_base_divisor: int = 10
    per_span_estimate_bytes: int = 96

    def __post_init__(self):
        for name in ('early_position_fraction', 'middle_position_fraction', 'overlap_fraction', 'redundancy_fraction'):
            number(getattr(self, name), name, 0, 1)
        if self.early_position_fraction >= self.middle_position_fraction:
            raise PolicyConfigError('selector position thresholds must be increasing')
        for name in ('early_replacement_floor_bytes', 'middle_replacement_floor_bytes', 'per_span_estimate_bytes'):
            number(getattr(self, name), name, integer=True)
        for name in ('early_base_divisor', 'middle_base_divisor'):
            number(getattr(self, name), name, integer=True, positive=True)


@dataclass(frozen=True)
class SelectorConfig:
    heuristics: SelectorHeuristics = SelectorHeuristics()
    hysteresis_abs_ms: float = 25.0
    hysteresis_relative: float = .05
    switch_penalty_ms: float = 0.0
    short_window_requests: int = 2
    # JSON text provides an immutable typed snapshot of the existing cost mapping.
    cost_calibration_json: str = ''

    def __post_init__(self):
        if type(self.heuristics) is not SelectorHeuristics:
            raise PolicyConfigError('selector.heuristics: typed object required')
        for name in ('hysteresis_abs_ms', 'hysteresis_relative', 'switch_penalty_ms'):
            number(getattr(self, name), name)
        number(self.short_window_requests, 'short_window_requests', 1, 16, integer=True)
        if not isinstance(self.cost_calibration_json, str):
            raise PolicyConfigError('cost_calibration_json: expected JSON text')
        if self.cost_calibration_json:
            cost = strict_json(self.cost_calibration_json)
            validate_selector_cost(cost)
            for name in ('hysteresis_abs_ms', 'hysteresis_relative', 'switch_penalty_ms', 'short_window_requests'):
                if cost[name] != getattr(self, name):
                    raise PolicyConfigError(f'conflicting Selector policy value: {name}')


@dataclass(frozen=True)
class CacheAdmissionConfig:
    min_load_candidate_tokens: int = 1024  # actual reuse-qualified-v5 default
    minimum_savings_ms: float = 0.0
    minimum_savings_ratio: float = 0.0

    def __post_init__(self):
        number(self.min_load_candidate_tokens, 'min_load_candidate_tokens', integer=True, positive=True)
        number(self.minimum_savings_ms, 'minimum_savings_ms')
        number(self.minimum_savings_ratio, 'minimum_savings_ratio', 0, 1)
        if self.minimum_savings_ratio == 1:
            raise PolicyConfigError('minimum_savings_ratio: must be < 1')


@dataclass(frozen=True)
class ResourceConfig:
    rebuild_policy: str = 'lazy'
    max_eager_tasks: int = 8
    cache_observation_ttl_seconds: float = 60.0

    def __post_init__(self):
        if self.rebuild_policy not in ('lazy', 'eager'):
            raise PolicyConfigError('rebuild_policy: expected lazy/eager')
        number(self.max_eager_tasks, 'max_eager_tasks', 1, 1024, integer=True)
        number(self.cache_observation_ttl_seconds, 'cache_observation_ttl_seconds', positive=True)


@dataclass(frozen=True)
class NativePolicyConfig:
    schema: str = 'rockskv.native.policy-config.v1'
    maintenance: MaintenanceConfig = MaintenanceConfig()
    selector: SelectorConfig = SelectorConfig()
    cache_admission: CacheAdmissionConfig = CacheAdmissionConfig()
    resources: ResourceConfig = ResourceConfig()

    def __post_init__(self):
        if self.schema != 'rockskv.native.policy-config.v1':
            raise PolicyConfigError('unknown policy config schema')
        for name, cls in (('maintenance', MaintenanceConfig), ('selector', SelectorConfig), ('cache_admission', CacheAdmissionConfig), ('resources', ResourceConfig)):
            if type(getattr(self, name)) is not cls:
                raise PolicyConfigError(f'{name}: typed configuration required')

    def snapshot(self):
        data = asdict(self)
        raw = data['selector'].pop('cost_calibration_json')
        if raw: data['selector']['cost_calibration'] = strict_json(raw)
        return data


def strict_json(text):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise PolicyConfigError(f'duplicate field: {k}')
            result[k] = v
        return result
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(PolicyConfigError(f'nonfinite JSON: {x}')))
    except (TypeError, json.JSONDecodeError) as exc:
        raise PolicyConfigError(f'invalid policy JSON: {exc}') from exc


def from_mapping(cls, data):
    if not isinstance(data, dict):
        raise PolicyConfigError(f'{cls.__name__}: expected object')
    data = dict(data)
    if cls is SelectorConfig and 'cost_calibration' in data:
        if 'cost_calibration_json' in data: raise PolicyConfigError('duplicate Selector cost configuration')
        validate_selector_cost(data['cost_calibration'])
        data['cost_calibration_json'] = json.dumps(data.pop('cost_calibration'), allow_nan=False, sort_keys=True)
    if cls is SelectorConfig and data.get('cost_calibration_json'):
        cost = strict_json(data['cost_calibration_json'])
        validate_selector_cost(cost)
        for name in ('hysteresis_abs_ms', 'hysteresis_relative', 'switch_penalty_ms', 'short_window_requests'):
            if name in data and data[name] != cost[name]:
                raise PolicyConfigError(f'conflicting Selector policy value: {name}')
            data[name] = cost[name]
    names = {f.name for f in fields(cls)}
    if unknown := data.keys() - names:
        raise PolicyConfigError(f'{cls.__name__}: unknown fields {sorted(unknown)}')
    hints = get_type_hints(cls)
    values = {k: from_mapping(hints[k], v) if is_dataclass(hints[k]) else v for k, v in data.items()}
    return cls(**values)


def _json_file(path):
    try:
        return strict_json(Path(path).read_text())
    except (OSError, UnicodeError) as exc:
        raise PolicyConfigError(f'cannot read policy/profile file {path}: {type(exc).__name__}') from exc


def load_policy_config(path):
    path = Path(path)
    config = from_mapping(NativePolicyConfig, _json_file(path))
    p = config.maintenance.economic.calibration_profile
    if p != 'v465-pcie-qwen3':
        # Resolve once at startup; never interpret relative to a later cwd.
        from dataclasses import replace
        economic = replace(config.maintenance.economic, calibration_profile=str((path.parent / p).resolve()))
        config = replace(config, maintenance=replace(config.maintenance, economic=economic))
    load_calibration_profile(config.maintenance.economic.calibration_profile)
    return config


def validate_selector_cost(cost):
    expected = set(reference_profile()['selector'])
    if not isinstance(cost, dict) or set(cost) != expected:
        raise PolicyConfigError('selector cost fields must match the V5 calibration schema')
    for k, v in cost.items():
        if k == 'prepare_ms_by_view':
            if not isinstance(v, dict) or set(v) != {'FULL_LATEST', 'ORDERED_AFTER_ONLY', 'FOLDED_UPDATES_V2'}:
                raise PolicyConfigError('prepare_ms_by_view requires exactly all three views')
            for key, x in v.items(): number(x, key)
        elif k in ('calibration_id', 'ordered_quality_contract'):
            if not isinstance(v, str) or not v: raise PolicyConfigError(f'{k}: expected text')
        elif k == 'stable_view_common_prefix_verified':
            if v is not False: raise PolicyConfigError('cannot assert a verified stable prefix through configuration')
        else:
            number(v, k, integer=k in ('apc_capacity_tokens', 'short_window_requests'), positive=k in ('apc_capacity_tokens', 'short_window_requests', 'tokens_per_byte'))
    if cost['short_window_requests'] > 16 or cost['ordered_quality_contract'] != 'CURRENT_EFFECTIVE_SOURCE_V3':
        raise PolicyConfigError('invalid V5 window or safety contract')


def reference_profile():
    return _json_file(Path(__file__).parent / 'profiles/v465-pcie-qwen3.json')


@dataclass(frozen=True)
class CalibrationProfile:
    canonical_json: str
    reference_qualified: bool

    def snapshot(self): return strict_json(self.canonical_json)
    @property
    def profile_id(self): return self.snapshot()['profile_id']
    @property
    def sha256(self): return hashlib.sha256(self.canonical_json.encode()).hexdigest()


def load_calibration_profile(name='v465-pcie-qwen3'):
    reference = reference_profile()
    data = reference if name == 'v465-pcie-qwen3' else _json_file(name)
    # Version 1 only accepts the complete known schema, including signed diagnostic
    # coefficients. New values can be inspected, but lose original qualification.
    def shape(a, b, path='profile'):
        if isinstance(b, dict):
            if not isinstance(a, dict) or a.keys() != b.keys(): raise PolicyConfigError(f'{path}: unknown or missing profile fields')
            for k in b: shape(a[k], b[k], path+'.'+k)
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b): raise PolicyConfigError(f'{path}: invalid profile sequence')
            for x, y in zip(a, b): shape(x, y, path)
        elif type(b) in (int, float):
            if type(a) not in (int, float) or not math.isfinite(a): raise PolicyConfigError(f'{path}: invalid coefficient')
        elif type(a) is not type(b): raise PolicyConfigError(f'{path}: invalid field type')
    shape(data, reference)
    if data['schema'] != reference['schema']:
        raise PolicyConfigError('unknown calibration profile schema')
    if not data['profile_id'] or data['policy']['context_signature'] != data['runtime_identity']['derived']['cache_identity']['signature']:
        raise PolicyConfigError('inconsistent calibration model/cache identity')
    p = data['policy']['proxy']
    for name in ('gamma_point_ms','gamma_low_ms','gamma_high_ms'):
        number(p[name], name)
    d = data['policy']['domain']
    for name in ('ratio','base','latest','apc_fraction'):
        number(d[name+'_min'],name+'_min')
        number(d[name+'_max'],name+'_max')
        if d[name+'_min'] > d[name+'_max']: raise PolicyConfigError('inverted profile domain: '+name)
    if not (0 < p['b_low'] <= p['b_point'] <= p['b_high'] and 0 < p['c_proxy_low'] <= p['c_proxy_point'] <= p['c_proxy_high']):
        raise PolicyConfigError('invalid economic proxy bounds')
    if not math.isclose(p['c_proxy_point'], p['c_R_point']+p['gamma_point_ms']):
        raise PolicyConfigError('inconsistent c_proxy = c_R + gamma')
    validate_selector_cost(data['selector'])
    return CalibrationProfile(json.dumps(data, sort_keys=True, separators=(',', ':')), data == reference)


def calibration_identity_matches(profile, compute_signature, compatibility=None):
    if compute_signature == profile.snapshot()['policy']['context_signature']:
        return True
    from .live_runtime import CalibrationCompatibility
    return type(compatibility) is CalibrationCompatibility and compatibility.matches(profile,compute_signature)


def economic_qualification(config, profile, *, compute_signature, actual_capacity, compatibility=None):
    p = profile.snapshot(); e = config.maintenance.economic
    reasons = []
    if not profile.reference_qualified: reasons.append('PROFILE_NOT_ORIGINAL_QUALIFIED_CALIBRATION')
    if not calibration_identity_matches(profile,compute_signature,compatibility):
        reasons.append('COMPUTE_MODEL_TOKENIZER_TEMPLATE_HARDWARE_IDENTITY_MISMATCH')
    if actual_capacity != p['selector']['apc_capacity_tokens']: reasons.append('ACTUAL_APC_CAPACITY_OUTSIDE_CALIBRATION')
    if config.resources.rebuild_policy != 'lazy': reasons.append('REBUILD_POLICY_OUTSIDE_CALIBRATION')
    if (e.completed_intervals, e.queries_per_completed_interval, e.min_tail_apc_fraction) != (4, 2, .8):
        reasons.append('OBSERVATION_POLICY_OUTSIDE_CALIBRATION')
    return reasons
