//! Approval sink and interactive host callback traits for Coven bot tools.

// external crates
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

// local crate
use crate::error::{CovenToolsError, Result, sanitize_error_message};

/// Authorization outcome returned by an [`ApprovalSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Authorize this single tool call.
    Allow,
    /// Authorize this call and persist a scoped allow rule when permitted by policy.
    AllowAlways,
    /// Reject this tool call.
    Deny,
}

/// Structured approval request presented to [`ApprovalSink::request_approval`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolApprovalRequest {
    /// Registered tool name requesting execution.
    pub tool_name: String,
    /// Canonical bounded resource identifier (for example `/workspace/src/lib.rs`).
    pub resource: String,
    /// Human-readable summary of the requested action.
    pub title: String,
    /// Shell command string when `tool_name == "vm_exec"`.
    pub command: Option<String>,
    /// Resolved guest or host path target, if applicable.
    pub path: Option<String>,
    /// Redacted JSON representation of the tool input suitable for audit display.
    pub input_json: String,
    /// Whether interactive human confirmation is mandatory (never bypassed by unattended rules).
    pub requires_human: bool,
}

/// Host authorization sink invoked before side-effecting tool execution.
#[async_trait]
pub trait ApprovalSink: Send + Sync {
    /// Requests authorization to execute `req`.
    async fn request_approval(
        &self,
        req: ToolApprovalRequest,
    ) -> std::result::Result<ApprovalDecision, String>;
}

/// Interactive desktop takeover details delivered to the host UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TakeoverNotice {
    /// Reason the bot requested human assistance.
    pub reason: String,
    /// Scoped HTML5 live-view URL for the user's browser.
    pub view_url: String,
    /// Scoped noVNC WebSocket URL for direct RFB clients.
    pub ws_url: String,
}

/// Host callbacks for interactive human takeover and clarification prompts.
#[async_trait]
pub trait BotHostCallbacks: Send + Sync {
    /// Notifies the host that an interactive live view was opened and agent input is paused.
    async fn on_takeover_requested(&self, notice: TakeoverNotice);

    /// Suspends until the human releases interactive control or `cancel` fires.
    async fn wait_takeover_released(
        &self,
        cancel: CancellationToken,
    ) -> std::result::Result<(), String>;

    /// Prompts the human user with a clarifying question and optional answer choices.
    async fn ask_user(
        &self,
        question: String,
        options: Vec<String>,
    ) -> std::result::Result<String, String>;
}

/// Helper that checks `sink` and returns `Ok(ApprovalDecision)` or `Err(CovenToolsError::ApprovalDenied)`.
pub async fn enforce_approval(
    sink: &dyn ApprovalSink,
    req: ToolApprovalRequest,
) -> Result<ApprovalDecision> {
    let tool_name = req.tool_name.clone();
    match sink.request_approval(req).await {
        Ok(decision @ (ApprovalDecision::Allow | ApprovalDecision::AllowAlways)) => Ok(decision),
        Ok(ApprovalDecision::Deny) => Err(CovenToolsError::ApprovalDenied {
            tool_name,
            reason: "denied by approval policy".to_owned(),
        }),
        Err(reason) => Err(CovenToolsError::ApprovalDenied {
            tool_name,
            reason: sanitize_error_message(&reason),
        }),
    }
}

/// Default fail-closed unattended host callbacks implementation when no interactive UI is attached.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnattendedCallbacks;

#[async_trait]
impl BotHostCallbacks for UnattendedCallbacks {
    async fn on_takeover_requested(&self, _notice: TakeoverNotice) {}

    async fn wait_takeover_released(
        &self,
        _cancel: CancellationToken,
    ) -> std::result::Result<(), String> {
        Err("human takeover is unavailable during unattended execution".to_owned())
    }

    async fn ask_user(
        &self,
        _question: String,
        _options: Vec<String>,
    ) -> std::result::Result<String, String> {
        Err("ask_user is unavailable during unattended execution".to_owned())
    }
}

/// Approval sink that authorizes non-human-mandatory requests and denies `requires_human` requests
/// unless `allow_human_required` is explicitly enabled (useful in controlled unit tests).
#[derive(Debug, Clone, Copy)]
pub struct AutoApproveSink {
    /// Whether requests marked `requires_human = true` are also approved.
    pub allow_human_required: bool,
}

impl AutoApproveSink {
    /// Approves standard requests while rejecting `requires_human` requests.
    #[must_use]
    pub const fn standard() -> Self {
        Self {
            allow_human_required: false,
        }
    }

    /// Approves all requests (for local tests simulating an interactive human).
    #[must_use]
    pub const fn permissive_for_tests() -> Self {
        Self {
            allow_human_required: true,
        }
    }
}

#[async_trait]
impl ApprovalSink for AutoApproveSink {
    async fn request_approval(
        &self,
        req: ToolApprovalRequest,
    ) -> std::result::Result<ApprovalDecision, String> {
        if req.requires_human && !self.allow_human_required {
            return Ok(ApprovalDecision::Deny);
        }
        Ok(ApprovalDecision::Allow)
    }
}
