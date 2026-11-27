//! Validated bot identifiers, microVM mode specs, presence states, and streaming turn events.

// std
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

// external crates
use coven_tools::{TakeoverNotice, ToolApprovalRequest};
use kevin::{ProfileId, Recording, SessionSpec};
use porque::{AgentId, AgentScope};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;

// local crate
use crate::error::{CovenError, Result};

/// Maximum byte length of a [`BotId`].
pub const MAX_BOT_ID_LEN: usize = 32;

/// Reserved scope identifiers that a [`BotId`] may never claim.
pub const RESERVED_BOT_IDS: &[&str] = &["owner", "chief", "mine"];

/// Default image tag for [`VmMode::Coding`].
pub const DEFAULT_CODING_IMAGE: &str = "debian-coding:2026.12";

/// Default image tag for [`VmMode::Browser`].
pub const DEFAULT_BROWSER_IMAGE: &str = "debian-xfce-chromium:2026.12";

/// Default image tag for [`VmMode::Hybrid`].
pub const DEFAULT_HYBRID_IMAGE: &str = "debian-workstation:2026.12";

/// Validation failure when constructing a [`BotId`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum BotIdError {
    /// Empty string supplied.
    #[error("bot id must not be empty")]
    Empty,

    /// Byte length exceeded [`MAX_BOT_ID_LEN`].
    #[error("bot id length {len} exceeds maximum of {MAX_BOT_ID_LEN} bytes")]
    TooLong {
        /// Observed length in bytes.
        len: usize,
    },

    /// Character outside `[a-z0-9-]` encountered.
    #[error("bot id contains invalid character {ch:?}; expected ASCII [a-z0-9-]")]
    InvalidChar {
        /// Offending character.
        ch: char,
    },

    /// Name collides with a reserved scope (`owner`, `chief`, `mine`).
    #[error("bot id {name:?} is reserved")]
    Reserved {
        /// Reserved identifier.
        name: String,
    },
}

/// Validated Coven bot identifier (`1..=32` ASCII `[a-z0-9-]`, excluding `"owner"`, `"chief"`, `"mine"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BotId(String);

impl BotId {
    /// Validates and constructs a [`BotId`].
    pub fn new(raw: impl Into<String>) -> std::result::Result<Self, BotIdError> {
        let s = raw.into();
        if s.is_empty() {
            return Err(BotIdError::Empty);
        }
        if s.len() > MAX_BOT_ID_LEN {
            return Err(BotIdError::TooLong { len: s.len() });
        }
        for ch in s.chars() {
            if !(ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-') {
                return Err(BotIdError::InvalidChar { ch });
            }
        }
        if RESERVED_BOT_IDS.contains(&s.as_str()) {
            return Err(BotIdError::Reserved { name: s });
        }
        Ok(Self(s))
    }

    /// Alias for [`Self::new`].
    pub fn parse(raw: impl Into<String>) -> std::result::Result<Self, BotIdError> {
        Self::new(raw)
    }

    /// Returns the underlying string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Converts this validated [`BotId`] into its disjoint [`porque::AgentScope::Bot`] partition.
    pub fn porque_scope(&self) -> Result<AgentScope> {
        let agent_id =
            AgentId::new(self.0.clone()).map_err(|err| CovenError::Porque(err.to_string()))?;
        Ok(AgentScope::Bot(agent_id))
    }
}

impl AsRef<str> for BotId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for BotId {
    type Err = BotIdError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl TryFrom<&str> for BotId {
    type Error = BotIdError;

    fn try_from(value: &str) -> std::result::Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl TryFrom<String> for BotId {
    type Error = BotIdError;

    fn try_from(value: String) -> std::result::Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl Serialize for BotId {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for BotId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

/// MicroVM capability profile assigned to a Coven bot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VmMode {
    /// Headless coding microVM (`/workspace` + shell/git/rg).
    Coding,
    /// Graphical desktop + Chromium microVM (CDP DOM + X11 pixels + persistent profile).
    Browser,
    /// Combined workstation microVM with both coding workspace and graphical Chromium desktop.
    Hybrid,
}

impl VmMode {
    /// Returns the default pinned Kevin image tag for this mode.
    #[must_use]
    pub const fn default_image(self) -> &'static str {
        match self {
            Self::Coding => DEFAULT_CODING_IMAGE,
            Self::Browser => DEFAULT_BROWSER_IMAGE,
            Self::Hybrid => DEFAULT_HYBRID_IMAGE,
        }
    }

    /// Returns the default guest RAM size in MiB (`2048` for `Coding`/`Browser`, `4096` for `Hybrid`).
    #[must_use]
    pub const fn default_memory_mib(self) -> u32 {
        match self {
            Self::Coding | Self::Browser => 2048,
            Self::Hybrid => 4096,
        }
    }

    /// Returns the default vCPU count (`2`).
    #[must_use]
    pub const fn default_vcpus(self) -> u32 {
        2
    }

    /// Returns `true` if coding `/workspace` tools are registered in this mode.
    #[must_use]
    pub const fn supports_coding(self) -> bool {
        matches!(self, Self::Coding | Self::Hybrid)
    }

    /// Returns `true` if browser DOM and desktop pixel tools are registered in this mode.
    #[must_use]
    pub const fn supports_browser_desktop(self) -> bool {
        matches!(self, Self::Browser | Self::Hybrid)
    }
}

/// Declarative configuration persisted per Coven bot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotSpec {
    /// Unique validated bot identifier.
    pub id: BotId,
    /// Human-readable display name.
    pub name: String,
    /// MicroVM capability mode (`Coding`, `Browser`, `Hybrid`).
    pub vm_mode: VmMode,
    /// Optional explicit image tag override; defaults to `vm_mode.default_image()`.
    pub image: Option<String>,
    /// Optional explicit vCPU count; defaults to `2`.
    pub vcpus: Option<u32>,
    /// Optional explicit guest RAM in MiB; defaults to `vm_mode.default_memory_mib()`.
    pub memory_mib: Option<u32>,
    /// Optional writable disk overlay capacity in MiB; defaults to `4096`.
    pub disk_mib: Option<u32>,
    /// Optional persistent encrypted Chromium profile ID (`Browser` and `Hybrid` only).
    pub profile_id: Option<String>,
    /// Optional bound host git worktree directory for staging and diff export.
    pub worktree_path: Option<PathBuf>,
    /// Lockbox credential profile aliases permitted for this bot.
    #[serde(default)]
    pub credential_aliases: Vec<String>,
    /// Additional role/identity instructions appended to the bot's system prompt.
    #[serde(default)]
    pub system_prompt: String,
    /// Optional model identifier override.
    pub model: Option<String>,
    /// Optional reasoning effort override (`"none"`, `"low"`, `"medium"`, `"high"`).
    pub thinking: Option<String>,
}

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

/// Live operational presence state of a Coven bot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum BotPresence {
    /// Ready and waiting for instructions.
    Idle,
    /// Actively running a model/tool turn.
    Working,
    /// Paused awaiting interactive tool approval or user clarification.
    WaitingApproval,
    /// Paused in interactive noVNC desktop takeover.
    HumanTakeover {
        /// Reason the bot requested assistance.
        reason: String,
        /// Scoped HTML5 viewer URL.
        view_url: String,
        /// Scoped RFB WebSocket URL.
        ws_url: String,
    },
    /// Parked until `wake_unix` (seconds since epoch) for an unattended self-wake.
    Sleeping {
        /// Scheduled wake timestamp (Unix seconds).
        wake_unix: u64,
        /// Bot-supplied wake reminder note.
        note: String,
    },
    /// Last turn terminated with an unrecovered error.
    Errored {
        /// Sanitized error summary.
        message: String,
    },
}

/// Read-only roster summary for UI listing and status inspection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BotSummary {
    /// Persisted bot specification.
    pub spec: BotSpec,
    /// Current presence state.
    pub presence: BotPresence,
    /// Active `kevin` session ID, if leased in memory.
    pub active_session_id: Option<String>,
    /// Latest saved snapshot ID (`Coding` bots), if any.
    pub latest_snapshot_id: Option<String>,
    /// Next scheduled wake Unix timestamp, if pending.
    pub next_wake_unix: Option<u64>,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix: u64,
    /// Last update timestamp (Unix seconds).
    pub updated_at_unix: u64,
}

/// UI-friendly role tag stored in [`TranscriptEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranscriptRole {
    /// Human or wake-timer prompt.
    User,
    /// Assistant model reply.
    Assistant,
    /// Tool invocation / result summary.
    Tool,
}

/// UI-friendly conversation row persisted alongside scrubbed `ChatMessage` rows in `bot_messages`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptEntry {
    /// Entry speaker or event role.
    pub role: TranscriptRole,
    /// Display text (never contains raw base64 screenshots).
    pub content: String,
    /// Populated when `role == TranscriptRole::Tool`.
    pub tool_name: Option<String>,
    /// Whether the tool succeeded (`Some(true)` / `Some(false)` for tool rows).
    pub tool_ok: Option<bool>,
    /// Creation timestamp (Unix seconds).
    pub created_at_unix: u64,
}

/// Scheduled self-wake record stored in `bot_wakes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledWake {
    /// Target bot identifier.
    pub bot_id: BotId,
    /// Target Unix timestamp (seconds since epoch).
    pub wake_unix: u64,
    /// Bot reminder note for the wake turn.
    pub note: String,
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

#[cfg(test)]
mod tests {
    use super::*;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn bot_id_validates_charset_length_and_rejects_reserved_names() -> TestResult {
        assert_eq!(BotId::new("a")?.as_str(), "a");
        let max_id = "a234567890-234567890-23456789012";
        assert_eq!(max_id.len(), 32);
        assert_eq!(BotId::new(max_id)?.as_str(), max_id);

        for reserved in ["owner", "chief", "mine"] {
            assert_eq!(
                BotId::new(reserved),
                Err(BotIdError::Reserved {
                    name: reserved.to_owned()
                })
            );
            assert!(serde_json::from_str::<BotId>(&format!("\"{reserved}\"")).is_err());
        }

        assert_eq!(BotId::new(""), Err(BotIdError::Empty));
        assert_eq!(
            BotId::new("x".repeat(33)),
            Err(BotIdError::TooLong { len: 33 })
        );
        assert_eq!(
            BotId::new("Upper"),
            Err(BotIdError::InvalidChar { ch: 'U' })
        );
        assert_eq!(
            BotId::new("snake_case"),
            Err(BotIdError::InvalidChar { ch: '_' })
        );
        Ok(())
    }

    #[test]
    fn vm_mode_defaults_match_2026_12_images_and_memory_sizing() -> TestResult {
        assert_eq!(VmMode::Coding.default_image(), "debian-coding:2026.12");
        assert_eq!(VmMode::Coding.default_memory_mib(), 2048);

        assert_eq!(
            VmMode::Browser.default_image(),
            "debian-xfce-chromium:2026.12"
        );
        assert_eq!(VmMode::Browser.default_memory_mib(), 2048);

        assert_eq!(VmMode::Hybrid.default_image(), "debian-workstation:2026.12");
        assert_eq!(VmMode::Hybrid.default_memory_mib(), 4096);

        let bad_coding_profile =
            BotSpec::new(BotId::new("coder-1")?, "Coder", VmMode::Coding).with_profile_id("prof-1");
        assert!(bad_coding_profile.validate().is_err());
        Ok(())
    }
}
