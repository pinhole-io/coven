use super::*;

impl BotSpec {
    /// Creates a [`BotSpec`] with sensible mode defaults.
    #[must_use]
    pub fn new(id: BotId, name: impl Into<String>, vm_mode: VmMode) -> Self {
        Self {
            id,
            name: name.into(),
            vm_mode,
            image: None,
            vcpus: None,
            memory_mib: None,
            disk_mib: None,
            profile_id: None,
            worktree_path: None,
            credential_aliases: Vec::new(),
            system_prompt: String::new(),
            model: None,
            thinking: None,
        }
    }

    /// Attaches a persistent encrypted Chromium profile ID (`Browser` / `Hybrid`).
    #[must_use]
    pub fn with_profile_id(mut self, profile_id: impl Into<String>) -> Self {
        self.profile_id = Some(profile_id.into());
        self
    }

    /// Binds a host git worktree directory for staging and diff export.
    #[must_use]
    pub fn with_worktree_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.worktree_path = Some(path.into());
        self
    }

    /// Assigns permitted [`lockbox::Lockbox`] credential profile aliases.
    #[must_use]
    pub fn with_credential_aliases<I, S>(mut self, aliases: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.credential_aliases = aliases.into_iter().map(Into::into).collect();
        self
    }

    /// Sets custom system prompt instructions for this bot.
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = prompt.into();
        self
    }

    /// Overrides the model used for this bot's turns.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Overrides guest memory in MiB.
    #[must_use]
    pub const fn with_memory_mib(mut self, memory_mib: u32) -> Self {
        self.memory_mib = Some(memory_mib);
        self
    }

    /// Overrides guest vCPU count.
    #[must_use]
    pub const fn with_vcpus(mut self, vcpus: u32) -> Self {
        self.vcpus = Some(vcpus);
        self
    }

    /// Overrides the guest microVM image tag.
    #[must_use]
    pub fn with_image(mut self, image: impl Into<String>) -> Self {
        self.image = Some(image.into());
        self
    }

    /// Returns the resolved image tag (`self.image` or `self.vm_mode.default_image()`).
    #[must_use]
    pub fn effective_image(&self) -> &str {
        self.image
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| self.vm_mode.default_image())
    }

    /// Returns the resolved guest RAM in MiB (`self.memory_mib` or `self.vm_mode.default_memory_mib()`).
    #[must_use]
    pub fn effective_memory_mib(&self) -> u32 {
        self.memory_mib
            .unwrap_or_else(|| self.vm_mode.default_memory_mib())
    }

    /// Returns the resolved vCPU count.
    #[must_use]
    pub fn effective_vcpus(&self) -> u32 {
        self.vcpus.unwrap_or_else(|| self.vm_mode.default_vcpus())
    }

    /// Returns the resolved overlay disk size in MiB.
    #[must_use]
    pub fn effective_disk_mib(&self) -> u32 {
        self.disk_mib.unwrap_or(4096)
    }

    /// Validates cross-field invariants on this [`BotSpec`].
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            return Err(CovenError::InvalidSpec(
                "bot name must not be empty".to_owned(),
            ));
        }
        if self.vm_mode == VmMode::Coding && self.profile_id.is_some() {
            return Err(CovenError::InvalidSpec(
                "VmMode::Coding bots cannot attach a persistent browser profile_id".to_owned(),
            ));
        }
        if let Some(pid) = &self.profile_id {
            ProfileId::parse(pid.clone())
                .map_err(|err| CovenError::InvalidSpec(format!("invalid profile_id: {err}")))?;
        }
        let vcpus = self.effective_vcpus();
        if !(1..=16).contains(&vcpus) {
            return Err(CovenError::InvalidSpec(
                "vcpus must be between 1 and 16".to_owned(),
            ));
        }
        let mem = self.effective_memory_mib();
        if !(512..=16_384).contains(&mem) {
            return Err(CovenError::InvalidSpec(
                "memory_mib must be between 512 and 16384".to_owned(),
            ));
        }
        Ok(())
    }

    /// Builds a [`kevin::SessionSpec`] configured with `ttl`.
    pub fn to_session_spec(&self, ttl: Duration) -> Result<SessionSpec> {
        self.validate()?;
        let base = match self.vm_mode {
            VmMode::Coding => SessionSpec::coding(self.effective_image()),
            VmMode::Browser | VmMode::Hybrid => SessionSpec::desktop(self.effective_image()),
        };
        let mut spec = base
            .vcpus(self.effective_vcpus())
            .memory_mib(self.effective_memory_mib())
            .disk_mib(self.effective_disk_mib())
            .ttl(ttl)
            .record(Recording::none());
        if let Some(profile_id) = &self.profile_id {
            spec = spec.profile(profile_id.clone());
            spec = spec.warm_pool(false);
        }
        Ok(spec)
    }
}

/// Real-time event emitted by `BotRoster` during turn execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BotTurnEvent {
    /// Turn execution began.
    TurnStarted {
        /// Target bot ID.
        bot_id: BotId,
        /// Conversation thread ID.
        thread_id: String,
        /// `true` when triggered by background wake timer.
        unattended: bool,
    },
    /// Streaming assistant text delta.
    TextDelta {
        /// Target bot ID.
        bot_id: BotId,
        /// Streamed text fragment.
        delta: String,
    },
    /// Streaming reasoning/thinking delta.
    ReasoningDelta {
        /// Target bot ID.
        bot_id: BotId,
        /// Streamed reasoning fragment.
        delta: String,
    },
    /// Tool execution started.
    ToolCallStarted {
        /// Target bot ID.
        bot_id: BotId,
        /// Stable invocation ID pairing start and finish events.
        call_id: String,
        /// Invoked tool name.
        tool_name: String,
        /// Preview of JSON arguments.
        arguments: String,
    },
    /// Tool execution finished.
    ToolCallFinished {
        /// Target bot ID.
        bot_id: BotId,
        /// Stable invocation ID pairing start and finish events.
        call_id: String,
        /// Invoked tool name.
        tool_name: String,
        /// Whether execution succeeded.
        ok: bool,
        /// Preview of JSON result.
        result: String,
        /// Error preview when `!ok`.
        error: String,
    },
    /// Interactive approval requested from host.
    ApprovalRequested {
        /// Target bot ID.
        bot_id: BotId,
        /// Approval payload.
        request: ToolApprovalRequest,
    },
    /// Interactive human live-view takeover requested.
    TakeoverRequested {
        /// Target bot ID.
        bot_id: BotId,
        /// Scoped live-view URLs and reason.
        notice: TakeoverNotice,
    },
    /// Human released interactive live-view control.
    TakeoverReleased {
        /// Target bot ID.
        bot_id: BotId,
    },
    /// Bot presence transitioned.
    PresenceChanged {
        /// Target bot ID.
        bot_id: BotId,
        /// Updated presence value.
        presence: BotPresence,
    },
    /// Turn finished cleanly.
    TurnFinished {
        /// Target bot ID.
        bot_id: BotId,
        /// Conversation thread ID.
        thread_id: String,
        /// Selected `jig` lane identifier.
        lane: String,
        /// Final assistant reply text.
        reply: String,
    },
}
