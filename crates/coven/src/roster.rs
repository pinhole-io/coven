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

impl BotRoster {
    /// Constructs a new [`BotRoster`] backed by `store` and `vm_manager`, loading default
    /// gateway-aware provider credentials from the environment and configuring
    /// `SuperGlueCompleter` in `ApiMode::ChatCompletions`.
    pub fn new(store: BotStore, vm_manager: Arc<VmLeaseManager>) -> Result<Self> {
        let http = HttpClient::new(ClientConfig::default())
            .map_err(|err| CovenError::Turn(sanitize_error_message(&err.to_string())))?;
        let base_url = crate::models::default_base_url_from_env();
        let creds = crate::models::provider_credentials_from_env();
        let completer = SuperGlueCompleter::from_client(http.clone())
            .with_mode(ApiMode::ChatCompletions)
            .with_base_url(base_url.clone());
        completer.set_credentials(creds.clone());

        let (event_tx, _) = broadcast::channel(512);
        Ok(Self {
            store,
            vm_manager,
            completer: Arc::new(completer),
            http,
            base_url,
            credentials: Arc::new(StdMutex::new(creds)),
            porque: None,
            lockbox: None,
            default_approval: Arc::new(AutoApproveSink::standard()),
            default_callbacks: Arc::new(UnattendedCallbacks),
            config: BotRosterConfig::default(),
            active_cancels: Mutex::new(HashMap::new()),
            live_transcripts: Mutex::new(HashMap::new()),
            live_loops: Mutex::new(HashMap::new()),
            event_tx,
        })
    }

    /// Overrides the OpenAI-compatible base URL on the underlying `SuperGlueCompleter`.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let url = base_url.into();
        let creds = self.snapshot_credentials();
        let completer = SuperGlueCompleter::from_client(self.http.clone())
            .with_mode(ApiMode::ChatCompletions)
            .with_base_url(url.clone());
        completer.set_credentials(creds);
        self.base_url = url;
        self.completer = Arc::new(completer);
        self
    }

    /// Attaches an embedded `porque::AppState` for per-bot scoped memory retrieval and distillation.
    #[must_use]
    pub fn with_porque(mut self, porque: Arc<porque::AppState>) -> Self {
        self.porque = Some(porque);
        self
    }

    /// Attaches a shared `lockbox::Lockbox` for scoped browser credential injection.
    #[must_use]
    pub fn with_lockbox(mut self, lockbox: Arc<Lockbox>) -> Self {
        self.lockbox = Some(lockbox);
        self
    }

    /// Sets the default [`ApprovalSink`] used when a turn does not provide an override.
    #[must_use]
    pub fn with_default_approval(mut self, approval: Arc<dyn ApprovalSink>) -> Self {
        self.default_approval = approval;
        self
    }

    /// Sets the default [`BotHostCallbacks`] used when a turn does not provide an override.
    #[must_use]
    pub fn with_default_callbacks(mut self, callbacks: Arc<dyn BotHostCallbacks>) -> Self {
        self.default_callbacks = callbacks;
        self
    }

    /// Overrides [`BotRosterConfig`].
    #[must_use]
    pub fn with_config(mut self, config: BotRosterConfig) -> Self {
        self.config = config;
        self
    }

    /// Replaces the [`ProviderCredentials`] used by future model completions and chooser calls.
    pub fn set_credentials(&self, credentials: ProviderCredentials) {
        self.completer.set_credentials(credentials.clone());
        let mut guard = match self.credentials.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = credentials;
    }

    fn snapshot_credentials(&self) -> ProviderCredentials {
        let guard = match self.credentials.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    /// Subscribes to real-time [`BotTurnEvent`] broadcasts across all bots.
    #[must_use]
    pub fn subscribe_events(&self) -> broadcast::Receiver<BotTurnEvent> {
        self.event_tx.subscribe()
    }

    /// Returns a reference to the underlying [`BotStore`].
    #[must_use]
    pub fn store(&self) -> &BotStore {
        &self.store
    }

    /// Returns a reference to the underlying [`VmLeaseManager`].
    #[must_use]
    pub fn vm_manager(&self) -> &Arc<VmLeaseManager> {
        &self.vm_manager
    }

    /// Returns a reference to the underlying [`SuperGlueCompleter`].
    #[must_use]
    pub fn completer(&self) -> &Arc<SuperGlueCompleter> {
        &self.completer
    }

    /// Creates and persists a new bot in [`BotStore`].
    pub async fn create_bot(&self, spec: BotSpec) -> Result<BotSummary> {
        self.store.create_bot(&spec).await
    }

    /// Updates an existing bot's [`BotSpec`].
    pub async fn update_bot_spec(&self, spec: BotSpec) -> Result<()> {
        self.store.update_bot_spec(&spec).await
    }

    /// Fetches a bot's [`BotSummary`] enriched with its live `active_session_id`.
    pub async fn get_bot(&self, bot_id: &BotId) -> Result<BotSummary> {
        let mut summary = self.store.get_bot(bot_id).await?;
        summary.active_session_id = self.vm_manager.active_session_id(bot_id).await;
        Ok(summary)
    }

    /// Lists all bots enriched with their live `active_session_id`s.
    pub async fn list_bots(&self) -> Result<Vec<BotSummary>> {
        let mut bots = self.store.list_bots().await?;
        for summary in &mut bots {
            summary.active_session_id = self.vm_manager.active_session_id(&summary.spec.id).await;
        }
        Ok(bots)
    }

    /// Cancels any active turn, terminates any leased VM, clears cached state, and deletes `bot_id`.
    pub async fn delete_bot(&self, bot_id: &BotId) -> Result<bool> {
        let _ = self.cancel_turn(bot_id).await;
        let _ = self.vm_manager.terminate_bot_session(bot_id).await;
        self.live_transcripts
            .lock()
            .await
            .retain(|(id, _), _| id != bot_id);
        self.store.delete_bot(bot_id).await
    }

    /// Cancels the active turn for `bot_id`, returning `true` if a running turn was signalled.
    pub async fn cancel_turn(&self, bot_id: &BotId) -> bool {
        let guard = self.active_cancels.lock().await;
        if let Some(token) = guard.get(bot_id) {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Opens a view-only or interactive noVNC live view for `bot_id`.
    pub async fn open_live_view(&self, bot_id: &BotId, interactive: bool) -> Result<LiveView> {
        self.vm_manager.open_live_view(bot_id, interactive).await
    }

    /// Releases interactive human control on `bot_id` and wakes any suspended turn.
    pub async fn release_takeover(&self, bot_id: &BotId) -> Result<()> {
        self.vm_manager.release_takeover(bot_id).await?;
        let _ = self.event_tx.send(BotTurnEvent::TakeoverReleased {
            bot_id: bot_id.clone(),
        });
        Ok(())
    }

    /// Directly stages `bot_id`'s configured host worktree into `guest_dir` inside its VM.
    pub async fn stage_worktree(&self, bot_id: &BotId, guest_dir: &str) -> Result<StageSummary> {
        let summary = self.store.get_bot(bot_id).await?;
        let host_dir = summary.spec.worktree_path.as_ref().ok_or_else(|| {
            CovenError::InvalidSpec(format!("bot '{bot_id}' has no worktree_path configured"))
        })?;
        let session = self.vm_manager.ensure_session(&summary.spec).await?;
        Ok(stage_host_directory(&session, host_dir, guest_dir).await?)
    }

    /// Directly exports git changes from `guest_dir` inside `bot_id`'s VM and commits them onto its host worktree.
    pub async fn export_worktree_diff(
        &self,
        bot_id: &BotId,
        guest_dir: &str,
        commit_message: Option<&str>,
    ) -> Result<ExportDiffSummary> {
        let summary = self.store.get_bot(bot_id).await?;
        let host_dir = summary.spec.worktree_path.as_ref().ok_or_else(|| {
            CovenError::InvalidSpec(format!("bot '{bot_id}' has no worktree_path configured"))
        })?;
        let session = self.vm_manager.ensure_session(&summary.spec).await?;
        let exported = match commit_message {
            Some(msg) => {
                export_guest_diff_to_worktree_with_message(&session, guest_dir, host_dir, msg)
                    .await?
            }
            None => export_guest_diff_to_worktree(&session, guest_dir, host_dir).await?,
        };
        Ok(exported)
    }

    /// Executes one full `jig` turn for `req.bot_id`.
    pub async fn run_turn(&self, req: BotTurnRequest) -> Result<BotTurnOutcome> {
        let bot_id = req.bot_id;
        let thread_id = if req.thread_id.trim().is_empty() {
            DEFAULT_THREAD_ID.to_owned()
        } else {
            req.thread_id
        };
        let bot_summary = self.store.get_bot(&bot_id).await?;
        let spec = bot_summary.spec;

        let cancel = CancellationToken::new();
        {
            let mut active = self.active_cancels.lock().await;
            if active.contains_key(&bot_id) {
                return Err(CovenError::Busy(bot_id.to_string()));
            }
            active.insert(bot_id.clone(), cancel.clone());
        }
        let _active_guard = ActiveTurnCleanup {
            roster: self,
            bot_id: bot_id.clone(),
        };

        self.set_and_emit_presence(&bot_id, BotPresence::Working)
            .await?;
        let _ = self.event_tx.send(BotTurnEvent::TurnStarted {
            bot_id: bot_id.clone(),
            thread_id: thread_id.clone(),
            unattended: req.unattended,
        });

        let turn_res = self
            .execute_turn_inner(TurnExecParams {
                spec: &spec,
                thread_id: &thread_id,
                user_text: &req.user_text,
                unattended: req.unattended,
                approval_override: req.approval,
                callbacks_override: req.callbacks,
                resume_user: req.resume_user,
                cancel,
            })
            .await;

        self.active_cancels.lock().await.remove(&bot_id);

        match turn_res {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                let fallback_presence = match &err {
                    CovenError::Cancelled => BotPresence::Idle,
                    other => BotPresence::Errored {
                        message: sanitize_error_message(&other.to_string()),
                    },
                };
                let _ = self.set_and_emit_presence(&bot_id, fallback_presence).await;
                let _ = self.vm_manager.park_after_turn(&bot_id, false).await;
                Err(err)
            }
        }
    }

    async fn execute_turn_inner(&self, params: TurnExecParams<'_>) -> Result<BotTurnOutcome> {
        let TurnExecParams {
            spec,
            thread_id,
            user_text,
            unattended,
            approval_override,
            callbacks_override,
            resume_user,
            cancel,
        } = params;
        let bot_id = spec.id.clone();

        if let Some(user_index) = resume_user {
            self.store
                .truncate_thread_before_user(&bot_id, thread_id, user_index)
                .await?;
            self.live_loops
                .lock()
                .await
                .remove(&(bot_id.clone(), thread_id.to_owned()));
        }

        // Load prior transcript (preferring in-memory 3-screenshot sliding window; falling back to SQLite scrubbed rows).
        let mut prior_transcript = {
            let live = self.live_transcripts.lock().await;
            live.get(&(bot_id.clone(), thread_id.to_owned())).cloned()
        };
        let mut prior_transcript = match prior_transcript.take() {
            Some(mut cached) => {
                prune_inline_screenshots(&mut cached, DEFAULT_KEEP_LATEST_SCREENSHOTS);
                cached
            }
            None => {
                self.store
                    .load_thread_transcript(&bot_id, thread_id)
                    .await?
            }
        };
        prune_inline_screenshots(&mut prior_transcript, DEFAULT_KEEP_LATEST_SCREENSHOTS);
        if let Some(user_index) = resume_user {
            truncate_chat_before_user(&mut prior_transcript, user_index);
            self.live_transcripts.lock().await.insert(
                (bot_id.clone(), thread_id.to_owned()),
                prior_transcript.clone(),
            );
        }
        let prior_history = turn_messages_from_transcript(&prior_transcript);
        let prior_loop = if resume_user.is_some() {
            None
        } else {
            self.live_loops
                .lock()
                .await
                .get(&(bot_id.clone(), thread_id.to_owned()))
                .cloned()
        };

        let sleep_slot = SleepSlot::new();
        let screenshots = ScreenshotQueue::new();
        let vm_provider = self.vm_manager.provider_for(spec.clone());

        let has_custom_callbacks = callbacks_override.is_some();
        let inner_approval =
            approval_override.unwrap_or_else(|| Arc::clone(&self.default_approval));
        let inner_callbacks = if unattended && callbacks_override.is_none() {
            Arc::new(UnattendedCallbacks) as Arc<dyn BotHostCallbacks>
        } else {
            callbacks_override.unwrap_or_else(|| Arc::clone(&self.default_callbacks))
        };

        let approval: Arc<dyn ApprovalSink> = Arc::new(RosterApprovalSink {
            bot_id: bot_id.clone(),
            store: self.store.clone(),
            inner: inner_approval,
            event_tx: self.event_tx.clone(),
            unattended,
        });
        let callbacks: Arc<dyn BotHostCallbacks> = Arc::new(RosterHostCallbacks {
            bot_id: bot_id.clone(),
            store: self.store.clone(),
            vm_manager: Arc::clone(&self.vm_manager),
            inner: inner_callbacks,
            has_custom_callbacks,
            unattended,
            event_tx: self.event_tx.clone(),
        });

        let model = spec
            .model
            .as_deref()
            .unwrap_or(&self.config.default_model)
            .to_owned();
        let thinking = spec
            .thinking
            .as_deref()
            .unwrap_or(&self.config.default_thinking)
            .to_owned();

        let tools = ToolRegistry::new();
        register_autonomy_tools(&tools, sleep_slot.clone(), Arc::clone(&callbacks))
            .await
            .map_err(|err| CovenError::Turn(err.to_string()))?;

        if spec.vm_mode.supports_coding() {
            register_coding_tools(
                &tools,
                CodingToolsConfig {
                    vm: Arc::clone(&vm_provider),
                    approval: Arc::clone(&approval),
                    host_worktree_dir: spec.worktree_path.clone(),
                },
            )
            .await
            .map_err(|err| CovenError::Turn(err.to_string()))?;
        }

        if spec.vm_mode.supports_browser_desktop() {
            let mut chat_opts = ChatOptions::new(&self.base_url, "", &model);
            chat_opts.provider_credentials = Some(Arc::new(self.snapshot_credentials()));
            let llm_ctx = ToolLlmContext {
                http: self.http.clone(),
                hooks: self.completer.hooks_handle(),
                guardrails: self.completer.guardrails_handle(),
                options: chat_opts,
            };
            register_browser_dom_tools(
                &tools,
                BrowserToolsConfig {
                    vm: Arc::clone(&vm_provider),
                    http: self.http.clone(),
                    approval: Arc::clone(&approval),
                    lockbox: self.lockbox.clone(),
                    credential_aliases: spec.credential_aliases.clone(),
                    llm_context: Some(llm_ctx),
                    cancel: cancel.clone(),
                    search_config: search_config_from_env().unwrap_or_default(),
                    limits: CharlotteToolLimits::default(),
                },
            )
            .await
            .map_err(|err| CovenError::Turn(err.to_string()))?;

            if spec.vm_mode == VmMode::Hybrid {
                register_desktop_tools(
                    &tools,
                    Arc::clone(&vm_provider),
                    screenshots.clone(),
                    Some(Arc::clone(&approval)),
                    Arc::clone(&callbacks),
                    cancel.clone(),
                )
                .await
                .map_err(|err| CovenError::Turn(err.to_string()))?;
            } else {
                register_takeover_tool(
                    &tools,
                    Arc::clone(&vm_provider),
                    Some(Arc::clone(&approval)),
                    Arc::clone(&callbacks),
                    cancel.clone(),
                )
                .await
                .map_err(|err| CovenError::Turn(err.to_string()))?;
            }
        }

        // Optional `porque` memory retrieval under disjoint `AgentScope::Bot(bot_id)`.
        // A missing System One client, embedder, or store must not stall the bot turn.
        let porque_session_id = porque_session_uuid(&bot_id, thread_id);
        let porque_scope = bot_id.porque_scope()?;
        let modality = if unattended { "wake" } else { "text" };
        let porque_packet = if let Some(porque_state) = &self.porque {
            match porque_state
                .turn_engine
                .ensure_session(
                    &porque_scope,
                    porque_session_id,
                    serde_json::json!({
                        "bot_id": bot_id.as_str(),
                        "thread_id": thread_id,
                    }),
                )
                .await
            {
                Ok(_) => match porque_state
                    .turn_engine
                    .prepare_turn_context(
                        &porque_scope,
                        porque_session_id,
                        user_text,
                        modality,
                        None,
                        &[],
                        &[],
                    )
                    .await
                {
                    Ok(packet) => Some(packet),
                    Err(err) => {
                        tracing::warn!(
                            bot_id = %bot_id,
                            error = %err,
                            "porque memory retrieval failed"
                        );
                        None
                    }
                },
                Err(err) => {
                    tracing::warn!(
                        bot_id = %bot_id,
                        error = %err,
                        "porque session ensure failed"
                    );
                    None
                }
            }
        } else {
            None
        };

        let stable = build_stable_blocks(spec, self.lockbox.as_deref());
        let volatile = build_volatile_blocks(
            porque_packet
                .as_ref()
                .map(|pkt| pkt.dynamic_prompt_md.as_str()),
            unattended,
        );

        let creds_snapshot = self.snapshot_credentials();
        let use_multi_lane =
            !self.config.force_sole_driver && creds_snapshot.has_key(ProviderId::TypeSafe);
        let drivers = if use_multi_lane {
            build_multi_lane_drivers(self.config.max_tool_rounds)
        } else {
            build_sole_tool_driver(spec.vm_mode, self.config.max_tool_rounds)
        };
        let workflows = build_coven_workflows(self.config.max_tool_rounds);
        let verifiers = VerifierRegistry::with_builtins();
        let agent_spec = agent_spec_for_mode(spec.vm_mode);

        let mut recorded_entries = vec![TranscriptEntry {
            role: TranscriptRole::User,
            content: user_text.to_owned(),
            tool_name: None,
            tool_ok: None,
            created_at_unix: now_unix(),
        }];

        let event_tx = self.event_tx.clone();
        let stream_bot_id = bot_id.clone();
        let run_outcome = AgentRunner::run(
            &self.completer,
            TurnInput {
                spec: agent_spec,
                drivers: &drivers,
                workflows: &workflows,
                verifiers: &verifiers,
                tools: &tools,
                history: &prior_history,
                transcript: &prior_transcript,
                user_text,
                stable: &stable,
                volatile: &volatile,
                cancel: cancel.clone(),
                single: true,
                unattended,
                server_rounds: self.config.max_tool_rounds,
                swarm_steps: self.config.max_tool_rounds,
                model: &model,
                thinking: &thinking,
                temperature: None,
                steering: Some(screenshots.round_boundary(DEFAULT_KEEP_LATEST_SCREENSHOTS)),
                loop_state: prior_loop,
                engineering: true,
                resume_user,
            },
            |piece| match piece {
                StreamPiece::Text(delta) => {
                    let _ = event_tx.send(BotTurnEvent::TextDelta {
                        bot_id: stream_bot_id.clone(),
                        delta,
                    });
                }
                StreamPiece::Reasoning(delta) => {
                    let _ = event_tx.send(BotTurnEvent::ReasoningDelta {
                        bot_id: stream_bot_id.clone(),
                        delta,
                    });
                }
                StreamPiece::Tool(tool_piece) => match tool_piece.point {
                    ToolPoint::Call => {
                        let _ = event_tx.send(BotTurnEvent::ToolCallStarted {
                            bot_id: stream_bot_id.clone(),
                            call_id: tool_piece.call_id,
                            tool_name: tool_piece.name,
                            arguments: tool_piece.arguments,
                        });
                    }
                    ToolPoint::Result | ToolPoint::Blocked => {
                        let ok = matches!(tool_piece.point, ToolPoint::Result) && tool_piece.ok;
                        recorded_entries.push(TranscriptEntry {
                            role: TranscriptRole::Tool,
                            content: if ok {
                                tool_piece.result.clone()
                            } else {
                                tool_piece.error.clone()
                            },
                            tool_name: Some(tool_piece.name.clone()),
                            tool_ok: Some(ok),
                            created_at_unix: now_unix(),
                        });
                        let _ = event_tx.send(BotTurnEvent::ToolCallFinished {
                            bot_id: stream_bot_id.clone(),
                            call_id: tool_piece.call_id,
                            tool_name: tool_piece.name,
                            ok,
                            result: tool_piece.result,
                            error: tool_piece.error,
                        });
                    }
                },
            },
        )
        .await
        .map_err(|err| match err {
            TurnError::Cancelled => CovenError::Cancelled,
            TurnError::Prompt(reason) => CovenError::Turn(reason.to_owned()),
            TurnError::Failed(reason) => CovenError::Turn(sanitize_error_message(&reason)),
        })?;

        recorded_entries.push(TranscriptEntry {
            role: TranscriptRole::Assistant,
            content: run_outcome.reply.clone(),
            tool_name: None,
            tool_ok: None,
            created_at_unix: now_unix(),
        });

        // Sliding-window prune live transcript to latest 3 inline screenshots, then scrub all base64 for SQLite.
        let mut live_transcript = run_outcome.transcript;
        prune_inline_screenshots(&mut live_transcript, DEFAULT_KEEP_LATEST_SCREENSHOTS);

        self.store
            .save_turn_transcript(
                &bot_id,
                thread_id,
                &spec.name,
                &recorded_entries,
                &live_transcript,
            )
            .await?;

        self.live_transcripts.lock().await.insert(
            (bot_id.clone(), thread_id.to_owned()),
            live_transcript.clone(),
        );
        self.live_loops.lock().await.insert(
            (bot_id.clone(), thread_id.to_owned()),
            run_outcome.loop_state,
        );

        if let (Some(porque_state), Some(pkt)) = (&self.porque, porque_packet.as_ref())
            && let Err(err) = porque_state
                .turn_engine
                .persist_external_turn(
                    &porque_scope,
                    porque_session_id,
                    bot_id.as_str(),
                    user_text,
                    &run_outcome.reply,
                    modality,
                    pkt,
                )
                .await
        {
            tracing::warn!(
                bot_id = %bot_id,
                error = %err,
                "porque memory persist failed"
            );
        }

        let sleep_directive = sleep_slot.take();
        let (final_presence, long_sleep) = match &sleep_directive {
            Some(directive) => {
                self.store
                    .schedule_wake(&bot_id, directive.wake_unix, &directive.note)
                    .await?;
                let now = now_unix();
                let delay = directive.wake_unix.saturating_sub(now);
                let is_long = delay >= self.config.long_sleep_threshold_secs;
                (
                    BotPresence::Sleeping {
                        wake_unix: directive.wake_unix,
                        note: directive.note.clone(),
                    },
                    is_long,
                )
            }
            None => {
                self.store.cancel_wake(&bot_id).await?;
                (BotPresence::Idle, false)
            }
        };

        self.vm_manager.park_after_turn(&bot_id, long_sleep).await?;
        self.set_and_emit_presence(&bot_id, final_presence.clone())
            .await?;

        let _ = self.event_tx.send(BotTurnEvent::TurnFinished {
            bot_id,
            thread_id: thread_id.to_owned(),
            lane: run_outcome.lane.clone(),
            reply: run_outcome.reply.clone(),
        });

        Ok(BotTurnOutcome {
            reply: run_outcome.reply,
            reasoning: run_outcome.reasoning,
            lane: run_outcome.lane,
            workflow_id: run_outcome.workflow_id,
            sleep: sleep_directive,
            presence: final_presence,
            live_transcript,
            usage: run_outcome.usage,
        })
    }

    async fn set_and_emit_presence(&self, bot_id: &BotId, presence: BotPresence) -> Result<()> {
        self.store.set_presence(bot_id, &presence).await?;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: bot_id.clone(),
            presence,
        });
        Ok(())
    }

    /// Claims all due `bot_wakes` rows (`wake_unix <= now`) and spawns unattended self-wake turns.
    pub async fn poll_due_wakes_once(self: &Arc<Self>) -> Result<usize> {
        let due = self.store.claim_due_wakes(now_unix()).await?;
        let count = due.len();
        for wake in due {
            let roster = Arc::clone(self);
            tokio::spawn(async move {
                let prompt = if wake.note.trim().is_empty() {
                    format!(
                        "Scheduled self-wake timer fired at unix {}. Inspect current state and continue.",
                        wake.wake_unix
                    )
                } else {
                    format!(
                        "Scheduled self-wake timer fired (wake_unix = {}). Reminder note: {}",
                        wake.wake_unix, wake.note
                    )
                };
                if let Err(err) = roster
                    .run_turn(BotTurnRequest {
                        bot_id: wake.bot_id.clone(),
                        thread_id: DEFAULT_THREAD_ID.to_owned(),
                        user_text: prompt,
                        unattended: true,
                        approval: None,
                        callbacks: None,
                        resume_user: None,
                    })
                    .await
                {
                    tracing::warn!(bot_id = %wake.bot_id, error = %err, "unattended wake turn failed");
                }
            });
        }
        Ok(count)
    }

    /// Spawns a background loop polling `bot_wakes` every `poll_interval` until `cancel` fires.
    #[must_use]
    pub fn spawn_wake_loop(
        self: &Arc<Self>,
        poll_interval: Duration,
        cancel: CancellationToken,
    ) -> JoinHandle<()> {
        let roster = Arc::clone(self);
        let interval = poll_interval.max(Duration::from_millis(50));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        if let Err(err) = roster.poll_due_wakes_once().await {
                            tracing::warn!(error = %err, "wake loop poll failed");
                        }
                    }
                }
            }
        })
    }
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

fn turn_messages_from_transcript(transcript: &[ChatMessage]) -> Vec<TurnMessage> {
    transcript
        .iter()
        .filter_map(|msg| {
            let role = match msg.role.as_str() {
                "user" => TurnRole::User,
                "assistant" => TurnRole::Assistant,
                _ => return None,
            };
            let text = msg
                .content
                .as_ref()
                .map(MessageContent::text_for_summary)
                .unwrap_or_default();
            if role == TurnRole::Assistant && text.is_empty() {
                return None;
            }
            Some(TurnMessage {
                role,
                text,
                images: Vec::new(),
            })
        })
        .collect()
}

struct TurnExecParams<'a> {
    spec: &'a BotSpec,
    thread_id: &'a str,
    user_text: &'a str,
    unattended: bool,
    approval_override: Option<Arc<dyn ApprovalSink>>,
    callbacks_override: Option<Arc<dyn BotHostCallbacks>>,
    resume_user: Option<u32>,
    cancel: CancellationToken,
}

fn truncate_chat_before_user(transcript: &mut Vec<ChatMessage>, user_index: u32) {
    let mut seen = 0u32;
    let mut cut = transcript.len();
    for (idx, msg) in transcript.iter().enumerate() {
        if msg.role == "user" {
            if seen == user_index {
                cut = idx;
                break;
            }
            seen = seen.saturating_add(1);
        }
    }
    transcript.truncate(cut);
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use coven_tools::PRIOR_SCREENSHOT_OMITTED;
    use kevin::testing::MockServer as KevinMockServer;
    use serde_json::{Value, json};
    use superglue::openai::ContentPart;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer as WireMockServer, Request, ResponseTemplate};

    use super::*;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    fn sse_tool_call(call_id: &str, name: &str, args: &Value) -> String {
        let args_str = serde_json::to_string(args).unwrap_or_default();
        let events = [
            json!({"type": "response.created", "response": {"id": "resp-coven-tool"}}),
            json!({
                "type": "response.function_call_arguments.done",
                "call_id": call_id,
                "name": name,
                "arguments": args_str
            }),
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp-coven-tool",
                    "usage": { "input_tokens": 12, "output_tokens": 6, "total_tokens": 18 },
                    "output": [{
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": args_str
                    }]
                }
            }),
        ];
        events
            .into_iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect()
    }

    fn sse_text_reply(text: &str) -> String {
        let events = [
            json!({"type": "response.created", "response": {"id": "resp-coven-text"}}),
            json!({"type": "response.output_text.delta", "delta": text}),
            json!({
                "type": "response.completed",
                "response": {
                    "id": "resp-coven-text",
                    "usage": { "input_tokens": 15, "output_tokens": 8, "total_tokens": 23 },
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{ "type": "output_text", "text": text }]
                    }]
                }
            }),
        ];
        events
            .into_iter()
            .map(|event| format!("data: {event}\n\n"))
            .collect()
    }

    fn planner_sse(body: &Value) -> Option<String> {
        if body.get("tools").is_some() {
            return None;
        }
        let instruction = body
            .pointer("/input/0/content")
            .and_then(Value::as_str)
            .unwrap_or("");
        let payload = if instruction.starts_with("Return one JSON spec.") {
            json!({
                "goal": "Complete the bot turn",
                "done": "The requested work is finished"
            })
        } else if instruction.starts_with("Return one JSON plan.") {
            json!({
                "tasks": [{
                    "id": "work",
                    "requirements": ["goal"],
                    "verification": "reply",
                    "resources": [],
                    "depends_on": [],
                    "parallel": false
                }]
            })
        } else {
            json!({
                "proposed": "light",
                "facts": {
                    "code_change": false,
                    "side_effect": false,
                    "irreversible": false,
                    "multi_requirement": false,
                    "multi_system": false
                },
                "intent": {
                    "goal": true,
                    "constraints": true,
                    "done": true,
                    "out_of_scope": true
                },
                "clarify_blocked": false,
                "unfamiliar": false,
                "explore_requested": false,
                "clarify_stalled": false,
                "spec_approved": true,
                "plan_approved": true,
                "user_accepted": true
            })
        };
        Some(sse_text_reply(&payload.to_string()))
    }

    fn request_tool_names(body: &Value) -> Vec<String> {
        let Some(tools) = body.get("tools").and_then(Value::as_array) else {
            return Vec::new();
        };
        tools
            .iter()
            .filter_map(|tool| {
                tool.get("name")
                    .or_else(|| tool.pointer("/function/name"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
            })
            .collect()
    }

    fn count_image_parts_in_request(body: &Value) -> (usize, usize) {
        let mut images = 0usize;
        let mut pruned_markers = 0usize;
        let mut visit_parts = |parts: &[Value]| {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("image_url")
                        if part
                            .pointer("/image_url/url")
                            .and_then(Value::as_str)
                            .is_some_and(|u| u.starts_with("data:image/jpeg;base64,")) =>
                    {
                        images += 1;
                    }
                    Some("input_image")
                        if part
                            .get("image_url")
                            .and_then(Value::as_str)
                            .is_some_and(|u| u.starts_with("data:image/jpeg;base64,")) =>
                    {
                        images += 1;
                    }
                    Some("text" | "input_text")
                        if part.get("text").and_then(Value::as_str)
                            == Some(PRIOR_SCREENSHOT_OMITTED) =>
                    {
                        pruned_markers += 1;
                    }
                    _ => {}
                }
            }
        };
        if let Some(messages) = body.get("messages").and_then(Value::as_array) {
            for msg in messages {
                if let Some(parts) = msg.get("content").and_then(Value::as_array) {
                    visit_parts(parts);
                }
            }
        }
        if let Some(items) = body.get("input").and_then(Value::as_array) {
            for item in items {
                if let Some(parts) = item.get("content").and_then(Value::as_array) {
                    visit_parts(parts);
                }
            }
        }
        (images, pruned_markers)
    }

    #[tokio::test]
    async fn end_to_end_hybrid_turn_injects_screenshots_prunes_window_scrubs_sqlite_and_sleeps()
    -> TestResult {
        let kevin_mock = KevinMockServer::start().await;
        let openai_mock = WireMockServer::start().await;

        let tmp = tempfile::tempdir()?;
        let store = BotStore::open(tmp.path().join("coven.sqlite")).await?;
        let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-test-openai-key");
        creds.insert_base_url(ProviderId::OpenAi, openai_mock.uri());

        let roster = BotRoster::new(store.clone(), Arc::clone(&vm_manager))?
            .with_base_url(openai_mock.uri());
        roster.set_credentials(creds);

        let bot_id = BotId::parse("hybrid-scout")?;
        let spec = BotSpec::new(bot_id.clone(), "Hybrid Scout", VmMode::Hybrid);
        roster.create_bot(spec).await?;

        let captured_bodies: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
        let captured_for_mock = Arc::clone(&captured_bodies);
        let round = Arc::new(AtomicUsize::new(0));
        let round_for_mock = Arc::clone(&round);

        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(move |req: &Request| {
                let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                if let Some(sse) = planner_sse(&parsed) {
                    return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
                }
                if let Ok(mut guard) = captured_for_mock.lock() {
                    guard.push(parsed);
                }

                let idx = round_for_mock.fetch_add(1, Ordering::SeqCst);
                let sse = match idx {
                    0 => sse_tool_call("call_exec", "vm_exec", &json!({ "command": "uname -a" })),
                    1 => sse_tool_call(
                        "call_act_1",
                        "computer_action",
                        &json!({ "action": "left_click", "coordinate": [120, 240] }),
                    ),
                    2 => sse_tool_call(
                        "call_act_2",
                        "computer_action",
                        &json!({ "action": "type", "text": "hello world" }),
                    ),
                    3 => sse_tool_call(
                        "call_act_3",
                        "computer_action",
                        &json!({ "action": "key", "text": "Return" }),
                    ),
                    4 => sse_tool_call(
                        "call_act_4",
                        "computer_action",
                        &json!({ "action": "screenshot" }),
                    ),
                    5 => sse_tool_call(
                        "call_sleep",
                        "bot_sleep",
                        &json!({ "delay_secs": 600, "note": "recheck deployment health" }),
                    ),
                    _ => sse_text_reply("Deployment checked; sleeping 10 minutes."),
                };
                ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
            })
            .mount(&openai_mock)
            .await;

        let outcome = roster
            .run_turn(BotTurnRequest::user(
                bot_id.clone(),
                "Check build in VM, click dashboard 4 times, then sleep 10m.",
            ))
            .await?;

        assert_eq!(outcome.reply, "Deployment checked; sleeping 10 minutes.");
        assert!(matches!(
            &outcome.presence,
            BotPresence::Sleeping { note, .. } if note == "recheck deployment health"
        ));

        // Verify `RoundBoundary` screenshot injection across OpenAI calls!
        {
            let bodies = captured_bodies.lock().map_err(|e| e.to_string())?;
            assert_eq!(bodies.len(), 7);
            assert_eq!(count_image_parts_in_request(&bodies[0]), (0, 0));
            assert_eq!(count_image_parts_in_request(&bodies[1]), (0, 0));
            assert_eq!(count_image_parts_in_request(&bodies[2]), (1, 0));
            assert_eq!(count_image_parts_in_request(&bodies[3]), (2, 0));
            assert_eq!(count_image_parts_in_request(&bodies[4]), (3, 0));
            assert_eq!(count_image_parts_in_request(&bodies[5]), (4, 0));
            // A chained Responses round sends only the new tool output.
            // Prior screenshots stay on the server through `previous_response_id`.
            assert!(bodies[6].get("previous_response_id").is_some());
            assert_eq!(count_image_parts_in_request(&bodies[6]), (0, 0));
        }

        // Verify live transcript keeps latest 3 screenshots and replaces the oldest 1.
        let mut live_images = 0usize;
        let mut live_pruned = 0usize;
        for msg in &outcome.live_transcript {
            if let Some(MessageContent::Parts(parts)) = &msg.content {
                for part in parts {
                    match part {
                        ContentPart::ImageUrl { image_url }
                            if image_url.url.starts_with("data:image/jpeg;base64,") =>
                        {
                            live_images += 1;
                        }
                        ContentPart::Text { text } if text == PRIOR_SCREENSHOT_OMITTED => {
                            live_pruned += 1;
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(live_images, 3);
        assert_eq!(live_pruned, 1);

        // Verify SQLite persistence scrubbed ALL `data:image/` payloads!
        let persisted = store
            .load_thread_transcript(&bot_id, DEFAULT_THREAD_ID)
            .await?;
        let serialized_db = serde_json::to_string(&persisted)?;
        assert!(
            !serialized_db.contains("data:image/"),
            "SQLite must never store raw base64 data:image/ URLs"
        );
        assert!(serialized_db.contains("[screenshot omitted]"));

        // Verify bot summary reflects `BotPresence::Sleeping` and `bot_wakes` has the scheduled timer.
        let summary = roster.get_bot(&bot_id).await?;
        assert!(matches!(
            summary.presence,
            BotPresence::Sleeping { ref note, .. } if note == "recheck deployment health"
        ));
        let wake = store
            .get_scheduled_wake(&bot_id)
            .await?
            .ok_or("wake missing")?;
        assert_eq!(wake.note, "recheck deployment health");

        // Run a follow-up turn on the same thread and verify the OpenAI wire payload carries
        // the pruned 3-screenshot sliding window (`3` images + `1` `[prior screenshot omitted]`).
        let followup = roster
            .run_turn(BotTurnRequest::user(bot_id.clone(), "Status update?"))
            .await?;
        assert_eq!(followup.presence, BotPresence::Idle);
        {
            let bodies = captured_bodies.lock().map_err(|e| e.to_string())?;
            assert_eq!(bodies.len(), 8);
            assert_eq!(count_image_parts_in_request(&bodies[7]), (3, 1));
        }
        Ok(())
    }

    #[tokio::test]
    async fn system_one_chooser_selects_desktop_lane_without_phrase_routing() -> TestResult {
        let kevin_mock = KevinMockServer::start().await;
        let api_mock = WireMockServer::start().await;

        let tmp = tempfile::tempdir()?;
        let store = BotStore::open(tmp.path().join("coven-chooser.sqlite")).await?;
        let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

        let mut creds = ProviderCredentials::default();
        creds.set_gateway(api_mock.uri(), "ts-gateway-key");

        let roster = BotRoster::new(store, vm_manager)?.with_base_url(api_mock.uri());
        roster.set_credentials(creds);

        let bot_id = BotId::parse("browser-agent")?;
        roster
            .create_bot(BotSpec::new(
                bot_id.clone(),
                "Browser Agent",
                VmMode::Hybrid,
            ))
            .await?;

        Mock::given(method("POST"))
            .and(path("/v1/systemone"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model": "jev-latest",
                "answers": {
                    "workflow": {
                        "type": "choice",
                        "choice": "coven/desktop-pixel",
                        "probabilities": { "coven/desktop-pixel": 0.94, "coven/code-vm": 0.06 },
                        "confidence": 0.94
                    }
                },
                "usage": { "input_tokens": 64, "output_tokens": 12 }
            })))
            .mount(&api_mock)
            .await;

        let saw_tool_names: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
        let saw_for_mock = Arc::clone(&saw_tool_names);
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(move |req: &Request| {
                let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                if let Some(sse) = planner_sse(&parsed) {
                    return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
                }
                if let Ok(mut names) = saw_for_mock.lock() {
                    names.extend(request_tool_names(&parsed));
                }
                ResponseTemplate::new(200)
                    .set_body_raw(sse_text_reply("Desktop ready."), "text/event-stream")
            })
            .mount(&api_mock)
            .await;

        let outcome = roster
            .run_turn(BotTurnRequest::user(
                bot_id,
                "Inspect this project window on screen",
            ))
            .await?;

        assert_eq!(outcome.lane, "desktop_pixel");
        assert_eq!(outcome.workflow_id, "coven/desktop-pixel");

        let tools_exposed = saw_tool_names.lock().map_err(|e| e.to_string())?.clone();
        assert!(tools_exposed.iter().any(|n| n == "computer_action"));
        assert!(!tools_exposed.iter().any(|n| n == "vm_exec"));
        Ok(())
    }

    #[tokio::test]
    async fn wake_loop_claims_due_wake_and_executes_unattended_turn() -> TestResult {
        let kevin_mock = KevinMockServer::start().await;
        let openai_mock = WireMockServer::start().await;

        let tmp = tempfile::tempdir()?;
        let store = BotStore::open(tmp.path().join("coven-wake.sqlite")).await?;
        let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-wake-test");
        creds.insert_base_url(ProviderId::OpenAi, openai_mock.uri());

        let roster =
            Arc::new(BotRoster::new(store.clone(), vm_manager)?.with_base_url(openai_mock.uri()));
        roster.set_credentials(creds);

        let bot_id = BotId::parse("night-watch")?;
        roster
            .create_bot(BotSpec::new(bot_id.clone(), "Night Watch", VmMode::Coding))
            .await?;

        let exposed_tools: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
        let exposed_for_mock = Arc::clone(&exposed_tools);
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(move |req: &Request| {
                let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                if let Some(sse) = planner_sse(&parsed) {
                    return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
                }
                if let Ok(mut guard) = exposed_for_mock.lock() {
                    guard.extend(request_tool_names(&parsed));
                }
                ResponseTemplate::new(200).set_body_raw(
                    sse_text_reply("Unattended check clean."),
                    "text/event-stream",
                )
            })
            .mount(&openai_mock)
            .await;

        let mut events = roster.subscribe_events();
        store
            .schedule_wake(
                &bot_id,
                now_unix().saturating_sub(5),
                "verify nightly build",
            )
            .await?;

        let claimed = roster.poll_due_wakes_once().await?;
        assert_eq!(claimed, 1);

        // Wait for `TurnFinished` event from the spawned unattended turn.
        let finished = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let Ok(BotTurnEvent::TurnFinished {
                    bot_id: finished_id,
                    reply,
                    ..
                }) = events.recv().await
                    && finished_id == bot_id
                {
                    return reply;
                }
            }
        })
        .await?;

        assert_eq!(finished, "Unattended check clean.");
        let summary = roster.get_bot(&bot_id).await?;
        assert_eq!(summary.presence, BotPresence::Idle);

        // Unattended turns must never expose `ask_user` or `request_human_takeover`.
        let tools_seen = exposed_tools.lock().map_err(|e| e.to_string())?.clone();
        assert!(!tools_seen.iter().any(|t| t == "ask_user"));
        assert!(!tools_seen.iter().any(|t| t == "request_human_takeover"));
        Ok(())
    }

    #[tokio::test]
    async fn interactive_live_view_suspends_computer_action_until_release_takeover() -> TestResult {
        let kevin_mock = KevinMockServer::start().await;
        let openai_mock = WireMockServer::start().await;

        let tmp = tempfile::tempdir()?;
        let store = BotStore::open(tmp.path().join("coven-takeover.sqlite")).await?;
        let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

        let mut creds = ProviderCredentials::new();
        creds.insert_key(ProviderId::OpenAi, "sk-takeover-test");
        creds.insert_base_url(ProviderId::OpenAi, openai_mock.uri());

        let roster = Arc::new(BotRoster::new(store, vm_manager)?.with_base_url(openai_mock.uri()));
        roster.set_credentials(creds);

        let bot_id = BotId::parse("gui-worker")?;
        roster
            .create_bot(BotSpec::new(bot_id.clone(), "GUI Worker", VmMode::Hybrid))
            .await?;

        // Open interactive live view before turn starts -> `kevind` enters HUMAN_IN_CONTROL!
        let live_view = roster.open_live_view(&bot_id, true).await?;
        assert!(live_view.interactive());

        let round = Arc::new(AtomicUsize::new(0));
        let round_for_mock = Arc::clone(&round);
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(move |req: &Request| {
                let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                if let Some(sse) = planner_sse(&parsed) {
                    return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
                }
                let idx = round_for_mock.fetch_add(1, Ordering::SeqCst);
                let sse = if idx == 0 {
                    sse_tool_call(
                        "call_click",
                        "computer_action",
                        &json!({ "action": "left_click", "coordinate": [50, 50] }),
                    )
                } else {
                    sse_text_reply("Clicked after human released control.")
                };
                ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
            })
            .mount(&openai_mock)
            .await;

        let roster_rel = Arc::clone(&roster);
        let bot_rel = bot_id.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            let _ = roster_rel.release_takeover(&bot_rel).await;
        });

        let outcome = roster
            .run_turn(BotTurnRequest::user(bot_id, "Click button at (50, 50)"))
            .await?;
        assert_eq!(outcome.reply, "Clicked after human released control.");
        Ok(())
    }

    #[tokio::test]
    async fn browser_mode_routes_to_browser_dom_without_computer_action_or_answer_lane()
    -> TestResult {
        let kevin_mock = KevinMockServer::start().await;
        let api_mock = WireMockServer::start().await;

        let tmp = tempfile::tempdir()?;
        let store = BotStore::open(tmp.path().join("coven-browser-lane.sqlite")).await?;
        let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

        let mut creds = ProviderCredentials::default();
        creds.set_gateway(api_mock.uri(), "ts-gateway-key");

        let roster = BotRoster::new(store, vm_manager)?.with_base_url(api_mock.uri());
        roster.set_credentials(creds);

        let bot_id = BotId::parse("browser-only")?;
        roster
            .create_bot(BotSpec::new(
                bot_id.clone(),
                "Browser Only",
                VmMode::Browser,
            ))
            .await?;

        let saw_tool_names: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
        let saw_for_mock = Arc::clone(&saw_tool_names);
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(move |req: &Request| {
                let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
                if let Some(sse) = planner_sse(&parsed) {
                    return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
                }
                if let Ok(mut names) = saw_for_mock.lock() {
                    names.extend(request_tool_names(&parsed));
                }
                ResponseTemplate::new(200)
                    .set_body_raw(sse_text_reply("Browser ready."), "text/event-stream")
            })
            .mount(&api_mock)
            .await;

        let outcome = roster
            .run_turn(BotTurnRequest::user(
                bot_id,
                "You are awake. Carry out your role:\n\nfetch weather for fresno ca",
            ))
            .await?;

        assert_eq!(outcome.lane, "browser_dom");
        let tools_exposed = saw_tool_names.lock().map_err(|e| e.to_string())?.clone();
        assert!(tools_exposed.iter().any(|n| n == "web_search"));
        assert!(tools_exposed.iter().any(|n| n == "agentic_crawl"));
        assert!(tools_exposed.iter().any(|n| n == "request_human_takeover"));
        assert!(!tools_exposed.iter().any(|n| n == "computer_action"));
        assert!(!tools_exposed.iter().any(|n| n == "fetch"));
        Ok(())
    }

    async fn cache_eval_roster(
        dir: &std::path::Path,
        vm: &KevinMockServer,
        server: Option<&jig::cache_eval::CaptureServer>,
    ) -> std::result::Result<(BotRoster, BotId), Box<dyn std::error::Error>> {
        let store = BotStore::open(dir.join("coven.sqlite")).await?;
        let vm_manager = Arc::new(VmLeaseManager::new(vm.client(), store.clone()));
        let mut roster = BotRoster::new(store, vm_manager)?.with_config(BotRosterConfig {
            force_sole_driver: true,
            ..BotRosterConfig::default()
        });
        if let Some(server) = server {
            roster = roster.with_base_url(server.url());
            roster.set_credentials(server.credentials());
        }
        let bot_id = BotId::parse("cache-eval")?;
        roster
            .create_bot(BotSpec::new(bot_id.clone(), "Cache Eval", VmMode::Coding))
            .await?;
        Ok((roster, bot_id))
    }

    #[tokio::test]
    async fn cache_eval_consecutive_bot_turns_reuse_the_prefix() -> TestResult {
        use jig::cache_eval::{CaptureServer, Reply, check_turns, engineering_reply};

        let server = CaptureServer::start(|_, call| {
            if let Some(reply) = engineering_reply(call) {
                return reply;
            }
            let start = call.current_user_index().unwrap_or(0);
            if call.has_tools() && !call.history[start..].iter().any(|s| s.tool_result) {
                Reply::tool("vm_exec", json!({ "command": "uname -a" }))
            } else {
                Reply::text("The bot host is ready.")
            }
        })
        .await?;
        let vm = KevinMockServer::start().await;
        let tmp = tempfile::tempdir()?;
        let (roster, bot_id) = cache_eval_roster(tmp.path(), &vm, Some(&server)).await?;
        let mut turns = Vec::new();
        for text in [
            "Check the host.",
            "Check the host again.",
            "Check it once more.",
        ] {
            let outcome = roster
                .run_turn(BotTurnRequest::user(bot_id.clone(), text))
                .await?;
            assert_eq!(outcome.reply, "The bot host is ready.");
            turns.push(server.take());
        }
        check_turns("coven bot", &turns, 15)?;
        Ok(())
    }

    #[tokio::test]
    #[ignore = "calls live providers"]
    async fn cache_eval_live_bot_turns() -> TestResult {
        use jig::cache_eval::{
            RECALL_FACT, UsageLog, check_context_followed, check_recall, engineering_prompts,
        };

        let provider = superglue::providers::parse_model_ref(crate::models::DEFAULT_MODEL).provider;
        if !crate::models::provider_credentials_from_env().has_key(provider) {
            return Err(format!("set {}", provider.env_var_for_key()).into());
        }
        let vm = KevinMockServer::start().await;
        let tmp = tempfile::tempdir()?;
        let (roster, bot_id) = cache_eval_roster(tmp.path(), &vm, None).await?;
        let log = UsageLog::attach_live(roster.completer());
        let [fact, recall, tool, bye] = engineering_prompts(
            &format!("Remember this dock code: {RECALL_FACT}. Reply briefly."),
            "What dock code did I give you? Include that code in a short reply.",
            "Call the vm_exec tool with the command `uname -a` and report the output.",
        );
        for (index, prompt) in [fact, recall, tool, bye].iter().enumerate() {
            log.label(format!("turn {}", index + 1));
            let outcome = roster
                .run_turn(BotTurnRequest::user(bot_id.clone(), prompt.as_str()))
                .await?;
            let reply = &outcome.reply;
            if index == 1 {
                check_recall(reply)?;
            }
            if index == 2 {
                let called = outcome
                    .live_transcript
                    .iter()
                    .flat_map(|message| message.tool_calls.iter().flatten())
                    .any(|call| call.function.name == "vm_exec");
                assert!(called, "{reply}");
            }
            check_context_followed(reply)?;
        }
        log.finish("coven bot")?;
        Ok(())
    }
}
