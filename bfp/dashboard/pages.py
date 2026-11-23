"""Dashboard pages: one import point for the page functions and their helpers.

The code lives in ``bfp.dashboard.common`` (artifact loaders, names, glossary) and in
``bfp.dashboard.views`` (one module per page):

    overview   models   stream   synth        Start here / 1 - Detect
    entities   wallets  feeds                 2 - Attribute & explain
    live                                      3 - Live demo
    control    reproduce                      Admin

This module re-exports all of it, so ``from bfp.dashboard import pages`` followed by
``pages.overview()`` works for the app and the tests without knowing the layout.

Every page reads PRECOMPUTED artifacts only (never trains or scores live); a page whose
inputs are absent renders an explicit "stage unavailable" message instead of failing.
"""
from __future__ import annotations

from .common import (  # noqa: F401
    ARTIFACTS, CAMPAIGN_STAGES, ENTITY_KEY, FEED_TABLE, GLOSSARY, LIVE, LIVE_STALE_S,
    METHOD_NAMES, MODEL_NAMES, NAV, NODE_COLOURS, OPS, REPORTS, RULE_LABELS, UNSUPERVISED,
    WALLETS, _MD_HEAD, _REPORT_RE, _ago, _best_operating_point, _cache, _f3, _feed_table_cached,
    _guide, _load_json, _load_json_cached, _mtime, _name, _page_ref, _parse_md_block, _share,
    _st, entity_stix_bundle, explanation_dot, glossary_sidebar, is_cti_linked, label_counts,
    load, load_chain_model, load_coverage, load_curves, load_data_report, load_feed_table,
    load_real_baseline, load_reports, load_results, load_summary, load_synth_report, load_wallet_result,
    method_name, money, parse_report_md, pass_mark, select_winner, stage_status, staleness_s,
)
from .views.about import (  # noqa: F401
    ARCH_DOT, about, best_gnn, md_table, results_rows, synth_findings,
)
from .views.control import (  # noqa: F401
    HEARTBEAT_STALE_S, HOW_CONTROL, OPS_STALE_S, SERVICES, _attack_button, _sim_online,
    _write_request, batch_demo_status, component_rows, demo_control, load_ops, parse_containers,
    request_attack, request_reset, request_stop_attack, updates_switch,
)
from .views.entities import (  # noqa: F401
    HOW_ENTITY, _LABELS, _addr_list, _coverage_panel, _downloads_tab, _entity_table,
    _explanation_tab, _feature_reasons, _plain_words, _summary_tab, _wallet_count,
    entity_investigation, entity_rows,
)
from .views.feeds import (  # noqa: F401
    BITCOIN, FEED_NAMES, FEED_WHAT, HOW_FEEDS, _bar, _ofac_tab, _ransomwhere_tab, _scamdb_tab,
    feed_overview, matched_wallet_rows, overlap_rows, threat_feeds,
)
from .views.live import (  # noqa: F401
    DETECTOR_NAMES, HOW_LIVE, STAGE_LABELS, _alerts_tab, _count, _detected_by, _detector_panel,
    _graph_tab, _investigate_tab, _live_alert_label, _live_by_stage, _live_dataset_downloads,
    _quality_tab, detector_rows, live_chain, live_graph_dot, live_neighbourhood,
    live_stage_rows, live_summary, load_live,
)
from .views.models import (  # noqa: F401
    HOW_MODELS, _feature_ablation, _per_step, feature_ablation_rows, model_comparison,
    per_period_rows, per_step_rows,
)
from .views.overview import (  # noqa: F401
    HOW_OVERVIEW, SHUTDOWN_STEP, _link, _stage_cards, _timeline, overview, overview_summary,
)
from .views.reproduce import (  # noqa: F401
    PIPELINE_DOT, REPRO_ARTIFACTS, REPRO_STEPS, manifest_rows, reproduce,
)
from .views.stream import HOW_STREAM, live_stream  # noqa: F401
from .views.synth import (  # noqa: F401
    HOW_SYNTH, _augmentation_results, augmentation_findings, augmentation_summary,
    augmentation_table, finding_line, load_augmented_results, synthetic_validation,
)
from .views.wallets import (  # noqa: F401
    HOW_WALLETS, _wallet_scores, actor_rows, wallet_flag_stats, wallets,
)
