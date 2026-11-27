//! Autonomy tools (`bot_sleep` and `ask_user`) available across all Coven VM modes.

// std
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

// external crates
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use superglue::tools::{
    OnToolError, Tool, ToolContextPolicy, ToolInvokeError, ToolRegistry, ToolRetryPolicy, ToolSpec,
};

// local crate
use crate::approval::BotHostCallbacks;
use crate::error::sanitize_error_message;

/// Minimum allowed `bot_sleep` delay in seconds (10 seconds).
pub const MIN_SLEEP_DELAY_SECS: u64 = 10;

/// Maximum allowed `bot_sleep` delay in seconds (7 days).
pub const MAX_SLEEP_DELAY_SECS: u64 = 604_800;

const MAX_NOTE_BYTES: usize = 4_096;
const MAX_QUESTION_BYTES: usize = 4_096;
const MAX_OPTIONS: usize = 8;

/// Registered tool name for self-wake scheduling.
pub const BOT_SLEEP_TOOL: &str = "bot_sleep";

/// Registered tool name for asking the human user a clarifying question.
pub const ASK_USER_TOOL: &str = "ask_user";

/// Autonomy tool names registered across all modes.
pub const AUTONOMY_TOOL_NAMES: &[&str] = &[BOT_SLEEP_TOOL, ASK_USER_TOOL];

/// Self-wake directive recorded by [`BotSleepTool`] during a turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SleepDirective {
    /// Target Unix timestamp (seconds since epoch) when the bot should wake.
    pub wake_unix: u64,
    /// Bot-authored reminder note passed to the next unattended wake turn.
    pub note: String,
}

/// Shared per-turn slot storing an optional [`SleepDirective`].
#[derive(Debug, Clone, Default)]
pub struct SleepSlot {
    inner: Arc<Mutex<Option<SleepDirective>>>,
}

impl SleepSlot {
    /// Creates an empty [`SleepSlot`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stores `directive`, replacing any earlier directive from the same turn.
    pub fn set(&self, directive: SleepDirective) {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(directive);
    }

    /// Reads a clone of the recorded [`SleepDirective`], if any.
    #[must_use]
    pub fn get(&self) -> Option<SleepDirective> {
        let guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    }

    /// Takes the recorded [`SleepDirective`], leaving the slot empty.
    #[must_use]
    pub fn take(&self) -> Option<SleepDirective> {
        let mut guard = match self.inner.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.take()
    }
}

/// Tool allowing a bot to park itself until a future wake timestamp.
pub struct BotSleepTool {
    slot: SleepSlot,
}

impl BotSleepTool {
    /// Creates a [`BotSleepTool`] writing into `slot`.
    #[must_use]
    pub fn new(slot: SleepSlot) -> Self {
        Self { slot }
    }
}

#[async_trait]
impl Tool for BotSleepTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            BOT_SLEEP_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "delay_secs": {
                        "type": "integer",
                        "minimum": MIN_SLEEP_DELAY_SECS,
                        "maximum": MAX_SLEEP_DELAY_SECS,
                        "description": "Seconds to sleep before waking automatically (10..=604800)."
                    },
                    "note": {
                        "type": "string",
                        "description": "Reminder note delivered when the bot wakes up."
                    }
                },
                "required": ["delay_secs", "note"],
                "additionalProperties": false
            }),
        )
        .with_description(
            "Schedule an unattended self-wake after delay_secs (10s to 7 days) and transition this bot to Sleeping when the turn finishes.",
        )
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let delay_secs = arguments
            .get("delay_secs")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "delay_secs must be an integer between 10 and 604800",
                    Some("invalid_argument".to_owned()),
                )
            })?;
        if !(MIN_SLEEP_DELAY_SECS..=MAX_SLEEP_DELAY_SECS).contains(&delay_secs) {
            return Err(ToolInvokeError::handler(
                format!(
                    "delay_secs ({delay_secs}) must be between {MIN_SLEEP_DELAY_SECS} and {MAX_SLEEP_DELAY_SECS}"
                ),
                Some("invalid_argument".to_owned()),
            ));
        }

        let note = arguments
            .get("note")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        if note.len() > MAX_NOTE_BYTES {
            return Err(ToolInvokeError::handler(
                format!("note exceeds maximum length of {MAX_NOTE_BYTES} bytes"),
                Some("invalid_argument".to_owned()),
            ));
        }

        let now_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let wake_unix = now_unix.saturating_add(delay_secs);

        self.slot.set(SleepDirective {
            wake_unix,
            note: note.clone(),
        });

        Ok(json!({
            "ok": true,
            "wake_unix": wake_unix,
            "delay_secs": delay_secs,
            "note": note,
        }))
    }
}

/// Tool allowing an attended bot to ask the human user a clarifying question.
pub struct AskUserTool {
    callbacks: Arc<dyn BotHostCallbacks>,
}

impl AskUserTool {
    /// Creates an [`AskUserTool`] delegating to `callbacks`.
    #[must_use]
    pub fn new(callbacks: Arc<dyn BotHostCallbacks>) -> Self {
        Self { callbacks }
    }
}

#[async_trait]
impl Tool for AskUserTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            ASK_USER_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Concise clarifying question for the human user."
                    },
                    "options": {
                        "type": "array",
                        "items": { "type": "string" },
                        "maxItems": MAX_OPTIONS,
                        "description": "Optional short multiple-choice options."
                    }
                },
                "required": ["question"],
                "additionalProperties": false
            }),
        )
        .with_description("Ask the human user a clarifying question and wait for their reply.")
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let question = arguments
            .get("question")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "question must be a non-empty string",
                    Some("invalid_argument".to_owned()),
                )
            })?
            .to_owned();
        if question.len() > MAX_QUESTION_BYTES {
            return Err(ToolInvokeError::handler(
                format!("question exceeds maximum length of {MAX_QUESTION_BYTES} bytes"),
                Some("invalid_argument".to_owned()),
            ));
        }

        let mut options = Vec::new();
        if let Some(raw_opts) = arguments.get("options") {
            let arr = raw_opts.as_array().ok_or_else(|| {
                ToolInvokeError::handler(
                    "options must be an array of strings",
                    Some("invalid_argument".to_owned()),
                )
            })?;
            if arr.len() > MAX_OPTIONS {
                return Err(ToolInvokeError::handler(
                    format!("options cannot contain more than {MAX_OPTIONS} choices"),
                    Some("invalid_argument".to_owned()),
                ));
            }
            for item in arr {
                let opt = item.as_str().ok_or_else(|| {
                    ToolInvokeError::handler(
                        "every entry in options must be a string",
                        Some("invalid_argument".to_owned()),
                    )
                })?;
                options.push(opt.to_owned());
            }
        }

        let answer = self
            .callbacks
            .ask_user(question, options)
            .await
            .map_err(|err| ToolInvokeError::handler(sanitize_error_message(&err), None))?;

        Ok(json!({
            "ok": true,
            "answer": answer,
        }))
    }
}

/// Registers `bot_sleep` and `ask_user` onto `registry`.
pub async fn register_autonomy_tools(
    registry: &ToolRegistry,
    sleep_slot: SleepSlot,
    callbacks: Arc<dyn BotHostCallbacks>,
) -> Result<(), ToolInvokeError> {
    let policy = ToolRetryPolicy {
        on_error: OnToolError::Skip,
    };
    registry
        .register_with_policy(Arc::new(BotSleepTool::new(sleep_slot)), policy.clone())
        .await?;
    registry
        .register_with_policy(Arc::new(AskUserTool::new(callbacks)), policy)
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::approval::UnattendedCallbacks;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    #[tokio::test]
    async fn bot_sleep_validates_delay_bounds_and_records_directive() -> TestResult {
        let slot = SleepSlot::new();
        let tool = BotSleepTool::new(slot.clone());

        let too_short = tool
            .call(json!({"delay_secs": 5, "note": "too soon"}))
            .await;
        assert!(too_short.is_err());
        assert!(slot.get().is_none());

        let too_long = tool
            .call(json!({"delay_secs": 604_801, "note": "too late"}))
            .await;
        assert!(too_long.is_err());
        assert!(slot.get().is_none());

        let ok = tool
            .call(json!({"delay_secs": 60, "note": "check PR status"}))
            .await?;
        assert_eq!(ok["ok"], true);
        let directive = slot.take().ok_or("directive not recorded")?;
        assert_eq!(directive.note, "check PR status");
        assert!(directive.wake_unix >= 60);
        Ok(())
    }

    #[tokio::test]
    async fn ask_user_fails_cleanly_when_unattended() {
        let tool = AskUserTool::new(Arc::new(UnattendedCallbacks));
        let Err(err) = tool.call(json!({"question": "Which branch?"})).await else {
            panic!("unattended ask_user must fail");
        };
        assert!(err.to_string().contains("unattended"));
    }
}
