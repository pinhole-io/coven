use super::*;

/// Executes `["bash", "-lc", cmd]` inside guest `/workspace`, gated by [`ApprovalSink`].
pub struct VmExecTool {
    pub(super) vm: Arc<dyn VmSessionProvider>,
    pub(super) approval: Arc<dyn ApprovalSink>,
}

impl VmExecTool {
    /// Creates a [`VmExecTool`].
    #[must_use]
    pub fn new(vm: Arc<dyn VmSessionProvider>, approval: Arc<dyn ApprovalSink>) -> Self {
        Self { vm, approval }
    }
}

#[async_trait]
impl Tool for VmExecTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_EXEC_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "Shell command executed via bash -lc inside /workspace." },
                    "cwd": { "type": "string", "default": GUEST_WORKSPACE_ROOT, "description": "Working directory under /workspace." },
                    "timeout_secs": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_EXEC_TIMEOUT_SECS,
                        "default": 120,
                        "description": "Execution timeout in seconds (1..=3600)."
                    }
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        )
        .with_description("Execute a shell command inside the guest microVM /workspace.")
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::OffloadWhenLarge
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let cmd = arguments
            .get("command")
            .and_then(Value::as_str)
            .filter(|c| !c.trim().is_empty())
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "command must be a non-empty string",
                    Some("invalid_argument".to_owned()),
                )
            })?
            .to_owned();
        let raw_cwd = arguments
            .get("cwd")
            .and_then(Value::as_str)
            .unwrap_or(GUEST_WORKSPACE_ROOT);
        let guest_cwd =
            resolve_workspace_path(raw_cwd).map_err(CovenToolsError::into_tool_error)?;

        let timeout_secs = match arguments.get("timeout_secs") {
            Some(val) => {
                let secs = val.as_u64().ok_or_else(|| {
                    ToolInvokeError::handler(
                        "timeout_secs must be an integer between 1 and 3600",
                        Some("invalid_argument".to_owned()),
                    )
                })?;
                if !(1..=MAX_EXEC_TIMEOUT_SECS).contains(&secs) {
                    return Err(ToolInvokeError::handler(
                        format!(
                            "timeout_secs ({secs}) must be between 1 and {MAX_EXEC_TIMEOUT_SECS}"
                        ),
                        Some("invalid_argument".to_owned()),
                    ));
                }
                secs
            }
            None => 120,
        };

        let destructive = is_destructive_vm_command(&cmd);
        enforce_approval(
            self.approval.as_ref(),
            ToolApprovalRequest {
                tool_name: VM_EXEC_TOOL.to_owned(),
                resource: if destructive {
                    "vm://workspace/destructive-exec".to_owned()
                } else {
                    "vm://workspace/exec".to_owned()
                },
                title: format!("Run command in {guest_cwd}"),
                command: Some(cmd.clone()),
                path: Some(guest_cwd.clone()),
                input_json: json!({
                    "cwd": &guest_cwd,
                    "timeout_secs": timeout_secs,
                })
                .to_string(),
                requires_human: destructive,
            },
        )
        .await
        .map_err(CovenToolsError::into_tool_error)?;

        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;
        let out = session
            .exec_command(
                ExecCommand::new(["bash", "-lc", &cmd])
                    .cwd(&guest_cwd)
                    .timeout(Duration::from_secs(timeout_secs)),
            )
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let (stdout, stdout_truncated) =
            truncate_utf8_bytes(&out.stdout_lossy(), MAX_VM_OUTPUT_BYTES);
        let (stderr, stderr_truncated) =
            truncate_utf8_bytes(&out.stderr_lossy(), MAX_VM_OUTPUT_BYTES);

        Ok(json!({
            "ok": !out.timed_out && out.exit_code == 0,
            "exit_code": out.exit_code,
            "timed_out": out.timed_out,
            "stdout": stdout,
            "stderr": stderr,
            "stdout_truncated": stdout_truncated,
            "stderr_truncated": stderr_truncated,
        }))
    }
}
