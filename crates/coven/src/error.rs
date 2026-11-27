//! Typed error surface for the `coven` bot roster, store, lease manager, and runtime.

// external crates
use coven_tools::CovenToolsError;
use thiserror::Error;

// local crate
use crate::spec::BotIdError;

/// Result alias using [`CovenError`].
pub type Result<T> = std::result::Result<T, CovenError>;

/// Errors returned by `coven` operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CovenError {
    /// Invalid or reserved [`crate::BotId`].
    #[error(transparent)]
    InvalidBotId(#[from] BotIdError),

    /// Invalid [`crate::BotSpec`] field combination.
    #[error("invalid bot spec: {0}")]
    InvalidSpec(String),

    /// Requested bot or thread does not exist.
    #[error("not found: {0}")]
    NotFound(String),

    /// Bot with the same ID already exists.
    #[error("already exists: {0}")]
    AlreadyExists(String),

    /// Another turn is already active on the target bot.
    #[error("bot '{0}' is already running an active turn")]
    Busy(String),

    /// SQLite persistence or blocking task failure.
    #[error("database error: {0}")]
    Database(String),

    /// JSON serialization or deserialization failure.
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),

    /// Underlying `kevin` microVM daemon error.
    #[error("vm error: {0}")]
    Vm(#[from] kevin::Error),

    /// Underlying `coven-tools` error.
    #[error("tools error: {0}")]
    Tools(#[from] CovenToolsError),

    /// Agent turn execution failure.
    #[error("turn failed: {0}")]
    Turn(String),

    /// Turn or operation was cancelled.
    #[error("operation cancelled")]
    Cancelled,

    /// Embedded `porque` memory layer failure.
    #[error("memory error: {0}")]
    Porque(String),

    /// Filesystem or OS error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
