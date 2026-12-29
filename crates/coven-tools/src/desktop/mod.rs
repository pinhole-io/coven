//! Desktop pixel computer-use (`computer_action`), live-view human takeover (`request_human_takeover`),
//! `RoundBoundary` screenshot injection, and base64 screenshot pruning/scrubbing.

// std
use std::sync::{Arc, Mutex};
use std::time::Duration;

// external crates
use async_trait::async_trait;
use base64::Engine;
use kevin::{Action, ErrorCode, ScreenshotOptions};
use serde_json::{Value, json};
use superglue::chat::RoundBoundary;
use superglue::openai::{ChatMessage, ContentPart, ImageUrl, MessageContent};
use superglue::tools::{
    OnToolError, Tool, ToolContextPolicy, ToolInvokeError, ToolRegistry, ToolRetryPolicy, ToolSpec,
};
use tokio_util::sync::CancellationToken;

// local crate
use crate::approval::{
    ApprovalSink, BotHostCallbacks, TakeoverNotice, ToolApprovalRequest, enforce_approval,
};
use crate::error::{CovenToolsError, sanitize_error_message};
use crate::lease::VmSessionProvider;

mod tool;

pub use tool::{RequestHumanTakeoverTool, register_desktop_tools, register_takeover_tool};

/// Registered tool name for desktop X11 pixel actions.
pub const COMPUTER_ACTION_TOOL: &str = "computer_action";

/// Registered tool name for interactive human noVNC takeover.
pub const REQUEST_HUMAN_TAKEOVER_TOOL: &str = "request_human_takeover";

/// Desktop tool names registered for `Browser` and `Hybrid` modes.
pub const DESKTOP_TOOL_NAMES: &[&str] = &[COMPUTER_ACTION_TOOL, REQUEST_HUMAN_TAKEOVER_TOOL];

/// Default sliding-window size for inline screenshots kept in live model context.
pub const DEFAULT_KEEP_LATEST_SCREENSHOTS: usize = 3;

/// Replacement placeholder for older inline screenshots pruned from live context.
pub const PRIOR_SCREENSHOT_OMITTED: &str = "[prior screenshot omitted]";

/// Replacement placeholder for all inline screenshots scrubbed before SQLite storage.
pub const STORAGE_SCREENSHOT_OMITTED: &str = "[screenshot omitted]";

/// Shared buffer collecting post-action desktop screenshots for injection at a safe [`RoundBoundary`].
#[derive(Debug, Clone, Default)]
pub struct ScreenshotQueue {
    inner: Arc<Mutex<Vec<ChatMessage>>>,
}

impl ScreenshotQueue {
    /// Creates an empty [`ScreenshotQueue`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a screenshot [`ChatMessage`] to be injected at the next round boundary.
    pub fn push(&self, message: ChatMessage) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.push(message);
    }

    /// Drains all queued screenshot messages in FIFO order.
    #[must_use]
    pub fn drain(&self) -> Vec<ChatMessage> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        std::mem::take(&mut *guard)
    }

    /// Returns the number of currently queued screenshot messages.
    #[must_use]
    pub fn len(&self) -> usize {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.len()
    }

    /// Returns `true` if no screenshot messages are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Builds a [`RoundBoundary`] closure that drains queued screenshots and bounds each batch to `keep_latest`.
    #[must_use]
    pub fn round_boundary(&self, keep_latest: usize) -> RoundBoundary {
        let queue = self.clone();
        Arc::new(move || {
            let mut batch = queue.drain();
            prune_inline_screenshots(&mut batch, keep_latest);
            Box::pin(async move { Ok(batch) })
        })
    }
}

/// Prunes older inline `data:image/` [`ContentPart::ImageUrl`] parts across `messages`,
/// preserving at most the `keep_latest` most recent screenshots and replacing older ones
/// with `ContentPart::Text { text: "[prior screenshot omitted]" }`.
pub fn prune_inline_screenshots(messages: &mut [ChatMessage], keep_latest: usize) {
    let total = count_inline_screenshots(messages);
    if total <= keep_latest {
        return;
    }
    let omit_count = total - keep_latest;
    let mut seen = 0usize;

    for msg in messages.iter_mut() {
        let Some(MessageContent::Parts(parts)) = msg.content.as_mut() else {
            continue;
        };
        for part in parts.iter_mut() {
            if is_inline_data_image(part) {
                seen += 1;
                if seen <= omit_count {
                    *part = ContentPart::Text {
                        text: PRIOR_SCREENSHOT_OMITTED.to_owned(),
                    };
                }
            }
        }
    }
}

/// Clones `messages` and replaces **all** `data:image/` [`ContentPart::ImageUrl`] parts
/// with `ContentPart::Text { text: "[screenshot omitted]" }` prior to SQLite persistence.
#[must_use]
pub fn scrub_transcript_images_for_storage(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut scrubbed = messages.to_vec();
    for msg in &mut scrubbed {
        let Some(MessageContent::Parts(parts)) = msg.content.as_mut() else {
            continue;
        };
        for part in parts.iter_mut() {
            if is_inline_data_image(part) {
                *part = ContentPart::Text {
                    text: STORAGE_SCREENSHOT_OMITTED.to_owned(),
                };
            }
        }
    }
    scrubbed
}

fn count_inline_screenshots(messages: &[ChatMessage]) -> usize {
    let mut total = 0usize;
    for msg in messages {
        if let Some(MessageContent::Parts(parts)) = msg.content.as_ref() {
            total += parts.iter().filter(|p| is_inline_data_image(p)).count();
        }
    }
    total
}

fn is_inline_data_image(part: &ContentPart) -> bool {
    matches!(
        part,
        ContentPart::ImageUrl { image_url } if image_url.url.starts_with("data:image/")
    )
}

/// Parses an Anthropic (`action`), OpenAI (`type`), or direct [`kevin::Action`] JSON payload.
pub fn parse_computer_action_input(input: &Value) -> Result<Action, CovenToolsError> {
    if input.get("action").is_some_and(Value::is_string) {
        return Action::from_anthropic_tool_input(input).map_err(CovenToolsError::Vm);
    }
    if input.get("type").is_some_and(Value::is_string) {
        return Action::from_openai_computer_call(input).map_err(CovenToolsError::Vm);
    }
    if let Some(nested) = input.get("action").filter(|v| v.is_object()) {
        return parse_computer_action_input(nested);
    }
    serde_json::from_value::<Action>(input.clone()).map_err(|err| {
        CovenToolsError::InvalidArgument(format!("invalid computer_action payload: {err}"))
    })
}

/// Desktop X11 pixel action tool backed by [`kevin::Session::act`] and [`ScreenshotQueue`].
pub struct ComputerActionTool {
    vm: Arc<dyn VmSessionProvider>,
    screenshots: ScreenshotQueue,
    callbacks: Arc<dyn BotHostCallbacks>,
    cancel: CancellationToken,
}

impl ComputerActionTool {
    /// Creates a [`ComputerActionTool`].
    #[must_use]
    pub fn new(
        vm: Arc<dyn VmSessionProvider>,
        screenshots: ScreenshotQueue,
        callbacks: Arc<dyn BotHostCallbacks>,
        cancel: CancellationToken,
    ) -> Self {
        Self {
            vm,
            screenshots,
            callbacks,
            cancel,
        }
    }
}

#[cfg(test)]
mod tests;
