use super::*;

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
    pub(super) vm: Arc<dyn VmSessionProvider>,
    pub(super) approval: Option<Arc<dyn ApprovalSink>>,
    pub(super) callbacks: Arc<dyn BotHostCallbacks>,
    pub(super) cancel: CancellationToken,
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
