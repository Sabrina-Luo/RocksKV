"""Original Metric projection; unchanged defaults, full Native identity checked."""
from typing import Any, Mapping, Sequence
from .service import NativeRevKVService
from .access_aware_rebase import Source
from .policy_config import MetricConfig

def adaptive_decision(
    service,
    tenant: str,
    doc_id: str,
    source: Source,
    recent: Mapping[str, Any] | None,
    last_position: int | None,
    completed_rows: Sequence[Mapping[str, Any]],
    capacity: int,
    *, capture_geometry: bool = False, config: MetricConfig = MetricConfig(),
) -> dict[str, Any]:
    """Use committed Native geometry and completed cache receipts only.

    The threshold is a DEV hypothesis, not a claim about future requests or
    actual KV block residency. Pending updates are re-evaluated at real query
    boundaries, including after a prior KEEP decision.
    """
    if service is None:
        raise ValueError("Adaptive requires the Native service")
    projection_reader = getattr(service, 'research_metric_projection', None)
    bundle = (projection_reader(tenant, doc_id) if callable(projection_reader)
              else service.store.get_projection_bundle(tenant, doc_id))
    if tuple(bundle["identity"].get(k) for k in ("document_epoch", "generation", "revision", "base_revision", "sha256")) != (source.epoch, source.generation, source.revision, source.base, source.sha256):
        raise ValueError("Adaptive Native source changed during observation")
    ordered = bundle["representations"]["ORDERED"]["view"]
    base_text, _ = NativeRevKVService._model_material(ordered)
    folded = bundle["representations"]["FOLDED_UPDATES_V2"]
    summary = folded.get("summary") or {}
    effective = int(summary.get("effective_change_bytes") or 0)
    base_bytes = len(base_text.encode("utf-8"))
    # Query receipts are indexed in order; the latest receipt may share the
    # last_position index, so only count queries *after* that receipt.
    subsequent = completed_rows[last_position + 1:] if last_position is not None else completed_rows
    # Indexes refer to completed query receipts, not event positions. This is
    # a conservative pressure estimate, not evidence of actual KV eviction.
    intervening_tokens = sum(int(row["prompt_tokens"]) for row in subsequent)
    cold_estimated = last_position is None or intervening_tokens >= config.pressure_capacity_multiplier * capacity
    action = (
        source.age >= config.min_generation_updates
        and effective >= config.min_effective_edit_ratio * base_bytes
        and cold_estimated
        and folded.get("status") == "SUPPORTED"
        and folded.get("oracle", {}).get("verified") is True
    )
    result = {
        "action": action,
        "reason": "EFFECTIVE_GROWTH_COLD_ESTIMATED" if action else "KEEP_INSUFFICIENT_GROWTH_OR_COLD_PRESSURE",
        "effective_change_bytes": effective,
        "base_bytes": base_bytes,
        "effective_ratio": effective / base_bytes if base_bytes else 0.0,
        "age": source.age,
        "intervening_prompt_tokens": intervening_tokens,
        "apc_capacity_tokens": capacity,
        "cold_estimated": cold_estimated,
        "folded_verified": folded.get("status") == "SUPPORTED" and folded.get("oracle", {}).get("verified") is True,
        "recent_apc_accepted_tokens": None if recent is None else recent["apc_accepted_tokens"],
        "actual_kv_residency": "UNKNOWN",
        "uses_future_events": False,
        "uses_gold": False,
        "uses_document_or_scenario_name": False,
    }
    if capture_geometry:
        import base64
        latest_bytes = base64.b64decode(bundle['representations']['FULL_LATEST']['content_base64'], validate=True)
        result.update(effective_intervals=int(summary.get('effective_update_count') or 0),
            native_geometry_identity=dict(bundle['identity']),
            overwrite_depth=int(summary.get('max_overwrite_depth') or 0),
            history_hunks=int(summary.get('ordered_patch_count') or 0),
            latest_bytes=len(latest_bytes))
    return result
