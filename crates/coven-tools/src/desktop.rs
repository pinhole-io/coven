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

#[async_trait]
impl Tool for ComputerActionTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            COMPUTER_ACTION_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Anthropic-style action name: screenshot, mouse_move, left_click, right_click, middle_click, double_click, triple_click, left_click_drag, scroll, key, type, cursor_position, wait."
                    },
                    "type": {
                        "type": "string",
                        "description": "OpenAI-style action type: screenshot, move, click, double_click, drag, scroll, type, keypress, wait."
                    },
                    "coordinate": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "minItems": 2,
                        "maxItems": 2
                    },
                    "start_coordinate": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0 },
                        "minItems": 2,
                        "maxItems": 2
                    },
                    "x": { "type": "integer", "minimum": 0 },
                    "y": { "type": "integer", "minimum": 0 },
                    "button": { "type": "string" },
                    "text": {
                        "type": "string",
                        "description": "Text to type for action='type' or type='type', or key chord for action='key' (for example 'Return' or 'ctrl+l')."
                    },
                    "keys": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Key names for type='keypress' or action='key' (for example ['Return'] or ['Control', 'l'])."
                    },
                    "scroll_direction": {
                        "type": "string",
                        "description": "Scroll direction for action='scroll': 'up', 'down', 'left', or 'right'."
                    },
                    "scroll_amount": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 6,
                        "description": "Mouse wheel notches (~100 px each). Use small steps of 2 to 4 and inspect the screenshot before scrolling again."
                    },
                    "delta_x": {
                        "type": "integer",
                        "description": "Horizontal wheel notches (capped at 6 per call)."
                    },
                    "delta_y": {
                        "type": "integer",
                        "description": "Vertical wheel notches (positive down, negative up; capped at 6 per call). Use 2 to 4 and check the screenshot before continuing."
                    },
                    "scroll_x": {
                        "type": "integer",
                        "description": "OpenAI-style horizontal scroll in pixels (converted to wheel notches, capped at ~600 px per call)."
                    },
                    "scroll_y": {
                        "type": "integer",
                        "description": "OpenAI-style vertical scroll in pixels (positive down, negative up; use ~250 to 400 px per call and inspect the screenshot before scrolling again)."
                    },
                    "duration_ms": { "type": "integer", "minimum": 0, "maximum": 60000 },
                    "delay_ms": { "type": "integer", "minimum": 0, "maximum": 1000 }
                },
                "additionalProperties": true
            }),
        )
        .with_description(
            "Execute a desktop mouse/keyboard/screenshot action inside the graphical VM and attach a fresh desktop screenshot on the next round. When scrolling, move in small steps (2-4 wheel ticks or ~300 px) and inspect the screenshot before deciding the next action.",
        )
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let action =
            parse_computer_action_input(&arguments).map_err(CovenToolsError::into_tool_error)?;
        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let outcome = match session.act(action.clone()).await {
            Ok(outcome) => outcome,
            Err(err) if err.code() == ErrorCode::HumanInControl => {
                self.callbacks
                    .wait_takeover_released(self.cancel.clone())
                    .await
                    .map_err(|reason| {
                        ToolInvokeError::handler(
                            sanitize_error_message(&reason),
                            Some("human_in_control".to_owned()),
                        )
                    })?;
                session
                    .act(action)
                    .await
                    .map_err(|retry_err| CovenToolsError::Vm(retry_err).into_tool_error())?
            }
            Err(err) => return Err(CovenToolsError::Vm(err).into_tool_error()),
        };

        session
            .wait_for_settle(Duration::from_millis(200), Duration::from_millis(2_000))
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let screenshot = session
            .screenshot_with(ScreenshotOptions::jpeg(80))
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let encoded = base64::engine::general_purpose::STANDARD.encode(&screenshot.data);
        let msg = ChatMessage {
            role: "user".to_owned(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: format!(
                        "Desktop screenshot ({}x{}) after computer_action (cursor at [{}, {}]).",
                        screenshot.width, screenshot.height, outcome.cursor_x, outcome.cursor_y
                    ),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: format!("data:image/jpeg;base64,{encoded}"),
                        detail: None,
                    },
                },
            ])),
            ..Default::default()
        };
        self.screenshots.push(msg);

        Ok(json!({
            "ok": true,
            "cursor_x": outcome.cursor_x,
            "cursor_y": outcome.cursor_y,
            "width": screenshot.width,
            "height": screenshot.height,
            "event_seq": outcome.event_seq,
        }))
    }
}

/// Interactive human takeover tool that mints a 15-minute interactive noVNC token and waits for release.
pub struct RequestHumanTakeoverTool {
    vm: Arc<dyn VmSessionProvider>,
    approval: Option<Arc<dyn ApprovalSink>>,
    callbacks: Arc<dyn BotHostCallbacks>,
    cancel: CancellationToken,
}

impl RequestHumanTakeoverTool {
    /// Creates a [`RequestHumanTakeoverTool`].
    #[must_use]
    pub fn new(
        vm: Arc<dyn VmSessionProvider>,
        approval: Option<Arc<dyn ApprovalSink>>,
        callbacks: Arc<dyn BotHostCallbacks>,
        cancel: CancellationToken,
    ) -> Self {
        Self {
            vm,
            approval,
            callbacks,
            cancel,
        }
    }
}

#[async_trait]
impl Tool for RequestHumanTakeoverTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            REQUEST_HUMAN_TAKEOVER_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Clear explanation of what the human needs to complete (for example 2FA, CAPTCHA, or manual sign-in)."
                    }
                },
                "required": ["reason"],
                "additionalProperties": false
            }),
        )
        .with_description(
            "Open an interactive live desktop view for the human user, pause agent actions until they release control, and resume afterward.",
        )
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let reason = arguments
            .get("reason")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "reason must be a non-empty string",
                    Some("invalid_argument".to_owned()),
                )
            })?
            .to_owned();

        if let Some(sink) = &self.approval {
            enforce_approval(
                sink.as_ref(),
                ToolApprovalRequest {
                    tool_name: REQUEST_HUMAN_TAKEOVER_TOOL.to_owned(),
                    resource: "desktop://human-takeover".to_owned(),
                    title: format!("Request interactive human takeover: {reason}"),
                    command: None,
                    path: None,
                    input_json: json!({ "reason": &reason }).to_string(),
                    requires_human: true,
                },
            )
            .await
            .map_err(CovenToolsError::into_tool_error)?;
        }

        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let live_view = session
            .live_view()
            .interactive()
            .ttl(Duration::from_secs(900))
            .create()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        self.callbacks
            .on_takeover_requested(TakeoverNotice {
                reason,
                view_url: live_view.view_url().to_owned(),
                ws_url: live_view.ws_url().to_owned(),
            })
            .await;

        self.callbacks
            .wait_takeover_released(self.cancel.clone())
            .await
            .map_err(|err| {
                ToolInvokeError::handler(
                    sanitize_error_message(&err),
                    Some("takeover_cancelled".to_owned()),
                )
            })?;

        Ok(Value::String("human_takeover_completed".to_owned()))
    }
}

/// Registers `request_human_takeover` onto `registry` without registering `computer_action`.
pub async fn register_takeover_tool(
    registry: &ToolRegistry,
    vm: Arc<dyn VmSessionProvider>,
    approval: Option<Arc<dyn ApprovalSink>>,
    callbacks: Arc<dyn BotHostCallbacks>,
    cancel: CancellationToken,
) -> Result<(), ToolInvokeError> {
    let policy = ToolRetryPolicy {
        on_error: OnToolError::Skip,
    };
    registry
        .register_with_policy(
            Arc::new(RequestHumanTakeoverTool::new(
                vm, approval, callbacks, cancel,
            )),
            policy,
        )
        .await?;
    Ok(())
}

/// Registers `computer_action` and `request_human_takeover` onto `registry`.
pub async fn register_desktop_tools(
    registry: &ToolRegistry,
    vm: Arc<dyn VmSessionProvider>,
    screenshots: ScreenshotQueue,
    approval: Option<Arc<dyn ApprovalSink>>,
    callbacks: Arc<dyn BotHostCallbacks>,
    cancel: CancellationToken,
) -> Result<(), ToolInvokeError> {
    let policy = ToolRetryPolicy {
        on_error: OnToolError::Skip,
    };
    registry
        .register_with_policy(
            Arc::new(ComputerActionTool::new(
                Arc::clone(&vm),
                screenshots,
                Arc::clone(&callbacks),
                cancel.clone(),
            )),
            policy,
        )
        .await?;
    register_takeover_tool(registry, vm, approval, callbacks, cancel).await
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use kevin::SessionSpec;
    use kevin::testing::MockServer;

    use super::*;
    use crate::lease::VmLease;

    fn sample_screenshot_msg(idx: usize) -> ChatMessage {
        ChatMessage {
            role: "user".to_owned(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: format!("shot {idx}"),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: format!("data:image/jpeg;base64,AAEC{idx}"),
                        detail: None,
                    },
                },
            ])),
            ..Default::default()
        }
    }

    #[test]
    fn prune_keeps_latest_three_and_scrub_removes_all_inline_images()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mut msgs = vec![
            sample_screenshot_msg(1),
            sample_screenshot_msg(2),
            sample_screenshot_msg(3),
            sample_screenshot_msg(4),
            sample_screenshot_msg(5),
        ];

        prune_inline_screenshots(&mut msgs, 3);

        for omitted in &msgs[..2] {
            let Some(MessageContent::Parts(parts)) = &omitted.content else {
                panic!("expected parts");
            };
            assert!(matches!(
                &parts[1],
                ContentPart::Text { text } if text == PRIOR_SCREENSHOT_OMITTED
            ));
        }
        for kept in &msgs[2..] {
            let Some(MessageContent::Parts(parts)) = &kept.content else {
                panic!("expected parts");
            };
            assert!(matches!(
                &parts[1],
                ContentPart::ImageUrl { image_url } if image_url.url.starts_with("data:image/jpeg;base64,")
            ));
        }

        let scrubbed = scrub_transcript_images_for_storage(&msgs);
        let serialized = serde_json::to_string(&scrubbed)?;
        assert!(!serialized.contains("data:image/"));
        assert!(serialized.contains(STORAGE_SCREENSHOT_OMITTED));
        Ok(())
    }

    struct ReleasingCallbacks {
        session: kevin::Session,
        releases: AtomicUsize,
    }

    #[async_trait]
    impl BotHostCallbacks for ReleasingCallbacks {
        async fn on_takeover_requested(&self, _notice: TakeoverNotice) {}

        async fn wait_takeover_released(
            &self,
            _cancel: CancellationToken,
        ) -> std::result::Result<(), String> {
            self.releases.fetch_add(1, Ordering::SeqCst);
            self.session
                .release_human_control()
                .await
                .map_err(|e| e.to_string())
        }

        async fn ask_user(
            &self,
            _question: String,
            _options: Vec<String>,
        ) -> std::result::Result<String, String> {
            Ok("ok".to_owned())
        }
    }

    #[tokio::test]
    async fn computer_action_retries_once_after_human_in_control_and_queues_screenshot()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let mock = MockServer::start().await;
        let client = mock.client();
        let spec = SessionSpec::desktop("debian-xfce-chromium:2026.12");
        let session = client.sessions().create(spec.clone()).await?;
        let _live = session.live_view().interactive().create().await?;

        let lease = Arc::new(VmLease::with_session(client, spec, session.clone()));
        let queue = ScreenshotQueue::new();
        let callbacks = Arc::new(ReleasingCallbacks {
            session,
            releases: AtomicUsize::new(0),
        });
        let tool = ComputerActionTool::new(
            lease,
            queue.clone(),
            Arc::clone(&callbacks) as Arc<dyn BotHostCallbacks>,
            CancellationToken::new(),
        );

        let result = tool
            .call(json!({
                "action": "left_click",
                "coordinate": [320, 240]
            }))
            .await?;

        assert_eq!(result["cursor_x"], 320);
        assert_eq!(result["cursor_y"], 240);
        assert_eq!(callbacks.releases.load(Ordering::SeqCst), 1);
        assert_eq!(queue.len(), 1);
        let queued = queue.drain();
        let raw = serde_json::to_string(&queued)?;
        assert!(raw.contains("data:image/jpeg;base64,"));
        Ok(())
    }
}
