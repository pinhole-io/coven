use super::*;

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

    pub(super) fn snapshot_credentials(&self) -> ProviderCredentials {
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

    pub(super) async fn set_and_emit_presence(
        &self,
        bot_id: &BotId,
        presence: BotPresence,
    ) -> Result<()> {
        self.store.set_presence(bot_id, &presence).await?;
        let _ = self.event_tx.send(BotTurnEvent::PresenceChanged {
            bot_id: bot_id.clone(),
            presence,
        });
        Ok(())
    }
}

pub(super) struct TurnExecParams<'a> {
    pub(super) spec: &'a BotSpec,
    pub(super) thread_id: &'a str,
    pub(super) user_text: &'a str,
    pub(super) unattended: bool,
    pub(super) approval_override: Option<Arc<dyn ApprovalSink>>,
    pub(super) callbacks_override: Option<Arc<dyn BotHostCallbacks>>,
    pub(super) resume_user: Option<u32>,
    pub(super) cancel: CancellationToken,
}

pub(super) fn truncate_chat_before_user(transcript: &mut Vec<ChatMessage>, user_index: u32) {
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
