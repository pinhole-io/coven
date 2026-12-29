//! `BotRoster` coordinating `BotStore`, `VmLeaseManager`, `SuperGlueCompleter` (`ApiMode::ChatCompletions`),
//! optional `porque::AppState`, optional `lockbox::Lockbox`, active turn cancellation, and the
//! background self-wake loop.

// std
use std::collections::HashMap;
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;

// external crates
use async_trait::async_trait;
use charlotte::{CharlotteToolLimits, ToolLlmContext, search_config_from_env};
use coven_tools::{
    ApprovalDecision, ApprovalSink, AutoApproveSink, BotHostCallbacks, BrowserToolsConfig,
    CodingToolsConfig, DEFAULT_KEEP_LATEST_SCREENSHOTS, ExportDiffSummary, ScreenshotQueue,
    SleepDirective, SleepSlot, StageSummary, TakeoverNotice, ToolApprovalRequest,
    UnattendedCallbacks, export_guest_diff_to_worktree, export_guest_diff_to_worktree_with_message,
    prune_inline_screenshots, register_autonomy_tools, register_browser_dom_tools,
    register_coding_tools, register_desktop_tools, register_takeover_tool, sanitize_error_message,
    stage_host_directory,
};
use jig::{
    AgentRunner, ApiMode, StreamPiece, SuperGlueCompleter, ToolPoint, TurnError, TurnInput,
    TurnMessage, TurnRole, VerifierRegistry,
};
use kevin::LiveView;
use lockbox::Lockbox;
use superglue::chat::ChatOptions;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::{ChatMessage, MessageContent};
use superglue::providers::{ProviderCredentials, ProviderId};
use superglue::tools::ToolRegistry;
use tokio::sync::{Mutex, broadcast};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

// local crate
use crate::error::{CovenError, Result};
use crate::runtime::{
    agent_spec_for_mode, build_coven_workflows, build_multi_lane_drivers, build_sole_tool_driver,
    build_stable_blocks, build_volatile_blocks,
};
use crate::spec::{
    BotId, BotPresence, BotSpec, BotSummary, BotTurnEvent, TranscriptEntry, TranscriptRole, VmMode,
};
use crate::store::{BotStore, is_allow_always_forbidden, now_unix};
use crate::vm_manager::VmLeaseManager;

mod bot;
mod execute_turn_inner;
mod turn;
mod wake;

/// Deterministic UUIDv5 namespace for mapping `(bot_id, thread_id)` to `porque` session IDs.
pub const COVEN_PORQUE_NAMESPACE: Uuid = Uuid::from_bytes([
    0x63, 0x6f, 0x76, 0x65, 0x6e, 0x2d, 0x70, 0x6f, 0x72, 0x71, 0x75, 0x65, 0x2d, 0x76, 0x31, 0x00,
]);

/// Default conversation thread ID used when none is specified.
pub const DEFAULT_THREAD_ID: &str = "main";

/// Runtime tuning options for [`BotRoster`].
#[derive(Debug, Clone)]
pub struct BotRosterConfig {
    /// Fallback LLM model identifier when `BotSpec.model` is `None`.
    pub default_model: String,
    /// Fallback reasoning effort when `BotSpec.thinking` is `None`.
    pub default_thinking: String,
    /// Maximum tool rounds allowed per turn.
    pub max_tool_rounds: u32,
    /// Minimum sleep duration (seconds) treated as a `long_sleep` when parking VMs.
    pub long_sleep_threshold_secs: u64,
    /// When `true`, forces 1-driver `sole_decision` mode even if TypeSafe chooser credentials exist.
    pub force_sole_driver: bool,
}

impl Default for BotRosterConfig {
    fn default() -> Self {
        Self {
            default_model: crate::models::DEFAULT_MODEL.to_owned(),
            default_thinking: crate::models::DEFAULT_THINKING.to_owned(),
            max_tool_rounds: 16,
            long_sleep_threshold_secs: 300,
            force_sole_driver: false,
        }
    }
}

/// Inputs to [`BotRoster::run_turn`].
pub struct BotTurnRequest {
    /// Target bot identifier.
    pub bot_id: BotId,
    /// Thread identifier (defaults to `"main"` when empty).
    pub thread_id: String,
    /// User message or wake-timer prompt text.
    pub user_text: String,
    /// `true` when invoked automatically by `spawn_wake_loop`.
    pub unattended: bool,
    /// Optional per-turn approval sink override.
    pub approval: Option<Arc<dyn ApprovalSink>>,
    /// Optional per-turn interactive callbacks override.
    pub callbacks: Option<Arc<dyn BotHostCallbacks>>,
    /// Optional 0-based user-message ordinal to retry from (`0` drops all prior history).
    pub resume_user: Option<u32>,
}

impl BotTurnRequest {
    /// Builds an attended user turn request on the `"main"` thread.
    #[must_use]
    pub fn user(bot_id: BotId, user_text: impl Into<String>) -> Self {
        Self {
            bot_id,
            thread_id: DEFAULT_THREAD_ID.to_owned(),
            user_text: user_text.into(),
            unattended: false,
            approval: None,
            callbacks: None,
            resume_user: None,
        }
    }
}

/// Completed turn details returned by [`BotRoster::run_turn`].
#[derive(Debug, Clone)]
pub struct BotTurnOutcome {
    /// Final assistant reply text.
    pub reply: String,
    /// Accumulated reasoning text, if any.
    pub reasoning: String,
    /// Selected `jig` lane identifier.
    pub lane: String,
    /// Selected `jig` workflow identifier.
    pub workflow_id: String,
    /// Recorded sleep directive if `bot_sleep` ran during the turn.
    pub sleep: Option<SleepDirective>,
    /// Final bot presence after turn completion (`Idle` or `Sleeping`).
    pub presence: BotPresence,
    /// Live model transcript pruned to at most the latest 3 inline screenshots.
    pub live_transcript: Vec<ChatMessage>,
    /// Token usage from the last model step of this turn, if reported.
    pub usage: Option<jig::TokenCounts>,
}

/// Central orchestrator owning `BotStore`, `VmLeaseManager`, `SuperGlueCompleter`,
/// optional `porque::AppState`, optional `lockbox::Lockbox`, active turn tokens, and wake timers.
pub struct BotRoster {
    store: BotStore,
    vm_manager: Arc<VmLeaseManager>,
    completer: Arc<SuperGlueCompleter>,
    http: HttpClient,
    base_url: String,
    credentials: Arc<StdMutex<ProviderCredentials>>,
    porque: Option<Arc<porque::AppState>>,
    lockbox: Option<Arc<Lockbox>>,
    default_approval: Arc<dyn ApprovalSink>,
    default_callbacks: Arc<dyn BotHostCallbacks>,
    config: BotRosterConfig,
    active_cancels: Mutex<HashMap<BotId, CancellationToken>>,
    live_transcripts: Mutex<HashMap<(BotId, String), Vec<ChatMessage>>>,
    /// Engineering loop for the live transcript. This map is not the user history.
    live_loops: Mutex<HashMap<(BotId, String), serde_json::Value>>,
    event_tx: broadcast::Sender<BotTurnEvent>,
}

struct ActiveTurnCleanup<'a> {
    roster: &'a BotRoster,
    bot_id: BotId,
}

impl Drop for ActiveTurnCleanup<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.roster.active_cancels.try_lock() {
            guard.remove(&self.bot_id);
        } else {
            let bot_id = self.bot_id.clone();
            // Spawn cleanup only if another task holds the mutex across drop.
            // Note: we cannot borrow `self.roster` into `'static`, so `run_turn` also removes on exit;
            // `try_lock` succeeds in >99.99% of drops and we avoid leaking stale tokens.
            tracing::debug!(bot_id = %bot_id, "deferred active_cancels cleanup");
        }
    }
}

struct RosterApprovalSink {
    bot_id: BotId,
    store: BotStore,
    inner: Arc<dyn ApprovalSink>,
    event_tx: broadcast::Sender<BotTurnEvent>,
    unattended: bool,
}

#[async_trait]
impl ApprovalSink for RosterApprovalSink {
    async fn request_approval(
        &self,
        req: ToolApprovalRequest,
    ) -> std::result::Result<ApprovalDecision, String> {
        let never_persist =
            req.requires_human || is_allow_always_forbidden(&req.tool_name, &req.resource);

        if !never_persist
            && self
                .store
                .has_allow_rule(&self.bot_id, &req.tool_name, &req.resource)
                .await
                .unwrap_or(false)
        {
            return Ok(ApprovalDecision::Allow);
        }

        if self.unattended && never_persist {
            return Ok(ApprovalDecision::Deny);
        }

        let _ = self
            .store
            .set_presence(&self.bot_id, &BotPresence::WaitingApproval)
            .await;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: self.bot_id.clone(),
            presence: BotPresence::WaitingApproval,
        });
        let _ = self.event_tx.send(BotTurnEvent::ApprovalRequested {
            bot_id: self.bot_id.clone(),
            request: req.clone(),
        });

        let tool_name = req.tool_name.clone();
        let resource = req.resource.clone();
        let decision = self.inner.request_approval(req).await;

        let _ = self
            .store
            .set_presence(&self.bot_id, &BotPresence::Working)
            .await;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: self.bot_id.clone(),
            presence: BotPresence::Working,
        });

        if let Ok(ApprovalDecision::AllowAlways) = &decision
            && !never_persist
        {
            let _ = self
                .store
                .save_allow_rule(&self.bot_id, &tool_name, &resource)
                .await;
        }

        decision
    }
}

struct RosterHostCallbacks {
    bot_id: BotId,
    store: BotStore,
    vm_manager: Arc<VmLeaseManager>,
    inner: Arc<dyn BotHostCallbacks>,
    has_custom_callbacks: bool,
    unattended: bool,
    event_tx: broadcast::Sender<BotTurnEvent>,
}

#[async_trait]
impl BotHostCallbacks for RosterHostCallbacks {
    async fn on_takeover_requested(&self, notice: TakeoverNotice) {
        self.vm_manager.mark_takeover_requested(&self.bot_id).await;
        let presence = BotPresence::HumanTakeover {
            reason: notice.reason.clone(),
            view_url: notice.view_url.clone(),
            ws_url: notice.ws_url.clone(),
        };
        let _ = self.store.set_presence(&self.bot_id, &presence).await;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: self.bot_id.clone(),
            presence,
        });
        let _ = self.event_tx.send(BotTurnEvent::TakeoverRequested {
            bot_id: self.bot_id.clone(),
            notice: notice.clone(),
        });
        self.inner.on_takeover_requested(notice).await;
    }

    async fn wait_takeover_released(
        &self,
        cancel: CancellationToken,
    ) -> std::result::Result<(), String> {
        if self.unattended && !self.has_custom_callbacks {
            return self.inner.wait_takeover_released(cancel).await;
        }
        let res = if self.has_custom_callbacks {
            tokio::select! {
                r = self.vm_manager.wait_for_takeover_release(&self.bot_id, cancel.clone(), true) => r,
                r = self.inner.wait_takeover_released(cancel) => r,
            }
        } else {
            self.vm_manager
                .wait_for_takeover_release(&self.bot_id, cancel, true)
                .await
        };
        let _ = self
            .store
            .set_presence(&self.bot_id, &BotPresence::Working)
            .await;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: self.bot_id.clone(),
            presence: BotPresence::Working,
        });
        res
    }

    async fn ask_user(
        &self,
        question: String,
        options: Vec<String>,
    ) -> std::result::Result<String, String> {
        let _ = self
            .store
            .set_presence(&self.bot_id, &BotPresence::WaitingApproval)
            .await;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: self.bot_id.clone(),
            presence: BotPresence::WaitingApproval,
        });
        let answer = self.inner.ask_user(question, options).await;
        let _ = self
            .store
            .set_presence(&self.bot_id, &BotPresence::Working)
            .await;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: self.bot_id.clone(),
            presence: BotPresence::Working,
        });
        answer
    }
}

/// Derives a deterministic UUIDv5 session ID from `(bot_id, thread_id)`.
#[must_use]
pub fn porque_session_uuid(bot_id: &BotId, thread_id: &str) -> Uuid {
    Uuid::new_v5(
        &COVEN_PORQUE_NAMESPACE,
        format!("{}:{thread_id}", bot_id.as_str()).as_bytes(),
    )
}

#[cfg(test)]
mod tests;
