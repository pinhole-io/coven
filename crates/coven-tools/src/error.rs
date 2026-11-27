//! Typed errors and SuperGlue tool error conversion for `coven-tools`.

// std
use std::path::PathBuf;

// external crates
use superglue::tools::ToolInvokeError;
use thiserror::Error;

/// Result alias using [`CovenToolsError`].
pub type Result<T> = std::result::Result<T, CovenToolsError>;

/// Errors produced by Coven VM, browser, desktop, and worktree tools.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CovenToolsError {
    /// Guest or host path failed `/workspace` or symlink boundary validation.
    #[error("invalid path '{path}': {reason}")]
    InvalidPath {
        /// Offending path string.
        path: String,
        /// Human-readable validation failure reason.
        reason: &'static str,
    },

    /// Tool argument failed schema or range validation.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Patch text failed parsing or atomic hunk application.
    #[error("patch failed: {0}")]
    Patch(String),

    /// Host approval sink denied or blocked execution.
    #[error("tool '{tool_name}' denied: {reason}")]
    ApprovalDenied {
        /// Name of the gated tool.
        tool_name: String,
        /// Sanitized denial message.
        reason: String,
    },

    /// Host directory staging rejected an unsafe filesystem entry.
    #[error("refusing unsafe host entry '{path}': {reason}")]
    UnsafeHostEntry {
        /// Path inside the host directory.
        path: PathBuf,
        /// Reason the entry was rejected.
        reason: &'static str,
    },

    /// Guest repository had no diff relative to `HEAD`.
    #[error("guest workspace has no changes relative to HEAD")]
    EmptyDiff,

    /// Guest diff exceeded the 4 MiB export ceiling.
    #[error("guest diff size ({bytes} bytes) exceeds maximum ({max_bytes} bytes)")]
    DiffTooLarge {
        /// Observed diff byte count.
        bytes: usize,
        /// Maximum allowed byte count.
        max_bytes: usize,
    },

    /// Host git command failed while applying or committing exported changes.
    #[error("host git {step} failed: {stderr}")]
    HostGitFailed {
        /// Git subcommand step (`apply` or `commit`).
        step: &'static str,
        /// Sanitized stderr output.
        stderr: String,
    },

    /// Underlying `kevin` microVM SDK error.
    #[error("vm error: {0}")]
    Vm(#[from] kevin::Error),

    /// Host filesystem or process I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Charlotte browser attachment or tool setup error.
    #[error("browser error: {0}")]
    Browser(String),

    /// Operation cancelled by caller token.
    #[error("operation cancelled")]
    Cancelled,
}

impl CovenToolsError {
    /// Converts this error into a sanitized [`ToolInvokeError`].
    #[must_use]
    pub fn into_tool_error(self) -> ToolInvokeError {
        let code = match &self {
            Self::InvalidPath { .. } => "invalid_path",
            Self::InvalidArgument(_) => "invalid_argument",
            Self::Patch(_) => "patch_failed",
            Self::ApprovalDenied { .. } => "approval",
            Self::UnsafeHostEntry { .. } => "unsafe_host_entry",
            Self::EmptyDiff => "empty_diff",
            Self::DiffTooLarge { .. } => "diff_too_large",
            Self::HostGitFailed { .. } => "git_failed",
            Self::Vm(_) => "vm_error",
            Self::Io(_) => "io_error",
            Self::Browser(_) => "browser_error",
            Self::Cancelled => "cancelled",
        };
        ToolInvokeError::handler(
            sanitize_error_message(&self.to_string()),
            Some(code.to_owned()),
        )
    }
}

/// Redacts credential-shaped tokens and control characters from error strings.
#[must_use]
pub fn sanitize_error_message(raw: &str) -> String {
    let lower = raw.to_ascii_lowercase();
    let bytes = raw.as_bytes();
    let mut out = String::new();
    let mut idx = 0;
    while idx < bytes.len() {
        if let Some(next_idx) = redact_secret_span(&lower, idx) {
            out.push_str("[REDACTED]");
            idx = next_idx;
            continue;
        }
        let ch = raw[idx..].chars().next().unwrap_or(' ');
        out.push(if ch.is_control() { ' ' } else { ch });
        idx += ch.len_utf8();
        if out.chars().count() >= 512 {
            break;
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        "tool operation failed".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn redact_secret_span(lower: &str, idx: usize) -> Option<usize> {
    let rest = lower.get(idx..)?;
    for marker in [
        "bearer ",
        "sk-",
        "api_key=",
        "api-key=",
        "password=",
        "token=",
    ] {
        if rest.starts_with(marker) {
            let start = idx + marker.len();
            let tail = lower.get(start..).unwrap_or("");
            let end = tail
                .find(|ch: char| {
                    ch.is_whitespace() || matches!(ch, '"' | '\'' | '&' | ',' | ';' | ')')
                })
                .map_or(lower.len(), |offset| start + offset);
            return Some(end);
        }
    }
    None
}
