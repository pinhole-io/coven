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

mod bot_turn_event;

pub use bot_turn_event::BotTurnEvent;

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

#[cfg(test)]
mod tests;
