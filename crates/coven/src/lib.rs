//! Autonomous microVM bot roster (`BotRoster`), SQLite WAL persistence (`BotStore`),
//! VM session lifecycle manager (`VmLeaseManager`), and `jig` turn runtime.

#![warn(missing_docs)]

pub mod error;
pub mod models;
pub mod roster;
pub mod runtime;
pub mod spec;
pub mod store;
pub mod vm_manager;

pub use coven_tools::{
    ApprovalDecision, ApprovalSink, AutoApproveSink, BotHostCallbacks, ExportDiffSummary,
    ScreenshotQueue, SleepDirective, StageSummary, TakeoverNotice, ToolApprovalRequest,
    UnattendedCallbacks, VmLease, VmSessionProvider, export_guest_diff_to_worktree,
    export_guest_diff_to_worktree_with_message, prune_inline_screenshots,
    scrub_transcript_images_for_storage, stage_host_directory,
};
pub use error::{CovenError, Result};
pub use models::{
    DEFAULT_MODEL, DEFAULT_THINKING, MAX_CATALOG_MODELS, allowed_gateway_url,
    default_base_url_from_env, fetch_model_catalog, gateway_route_from_env, is_embedding_model,
    is_valid_model_id, parse_model_catalog_body, provider_credentials_from_env,
    thinking_levels_for_model,
};
pub use roster::{
    BotRoster, BotRosterConfig, BotTurnOutcome, BotTurnRequest, COVEN_PORQUE_NAMESPACE,
    DEFAULT_THREAD_ID, porque_session_uuid,
};
pub use runtime::{
    ANSWER_LANE_ID, BROWSER_AGENT_SPEC, BROWSER_DOM_LANE_ID, CODE_VM_LANE_ID, CODING_AGENT_SPEC,
    DESKTOP_PIXEL_LANE_ID, HYBRID_AGENT_SPEC, agent_spec_for_mode, build_coven_workflows,
    build_multi_lane_drivers, build_sole_tool_driver, build_stable_blocks, build_volatile_blocks,
};
pub use spec::{
    BotId, BotIdError, BotPresence, BotSpec, BotSummary, BotTurnEvent, DEFAULT_BROWSER_IMAGE,
    DEFAULT_CODING_IMAGE, DEFAULT_HYBRID_IMAGE, MAX_BOT_ID_LEN, RESERVED_BOT_IDS, ScheduledWake,
    TranscriptEntry, TranscriptRole, VmMode,
};
pub use store::{BotStore, is_allow_always_forbidden};
pub use vm_manager::{DEFAULT_VM_LEASE_TTL, VmLeaseManager};
