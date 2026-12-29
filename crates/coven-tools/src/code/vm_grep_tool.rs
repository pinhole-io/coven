use super::*;

/// Runs `rg --line-number --color=never` inside `/workspace`, bounded at 200 matches and 256 KiB.
pub struct VmGrepTool {
    pub(super) vm: Arc<dyn VmSessionProvider>,
}

impl VmGrepTool {
    /// Creates a [`VmGrepTool`].
    #[must_use]
    pub fn new(vm: Arc<dyn VmSessionProvider>) -> Self {
        Self { vm }
    }
}

#[async_trait]
impl Tool for VmGrepTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_GREP_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "description": "Regular expression pattern to search for." },
                    "path": { "type": "string", "default": GUEST_WORKSPACE_ROOT, "description": "Target path under /workspace." },
                    "glob": { "type": "string", "description": "Optional file glob filter (for example '*.rs')." },
                    "case_insensitive": { "type": "boolean", "default": false }
                },
                "required": ["pattern"],
                "additionalProperties": false
            }),
        )
        .with_description("Search files under /workspace using ripgrep (bounded at 200 matches / 256 KiB).")
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::OffloadWhenLarge
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let pattern = arguments
            .get("pattern")
            .and_then(Value::as_str)
            .filter(|p| !p.is_empty())
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "pattern must be a non-empty string",
                    Some("invalid_argument".to_owned()),
                )
            })?;
        let raw_path = arguments
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(GUEST_WORKSPACE_ROOT);
        let guest_path =
            resolve_workspace_path(raw_path).map_err(CovenToolsError::into_tool_error)?;

        let mut argv = vec![
            "rg".to_owned(),
            "--line-number".to_owned(),
            "--color=never".to_owned(),
            format!("--max-count={MAX_GREP_MATCHES}"),
        ];
        if arguments
            .get("case_insensitive")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            argv.push("-i".to_owned());
        }
        if let Some(glob) = arguments
            .get("glob")
            .and_then(Value::as_str)
            .filter(|g| !g.is_empty())
        {
            argv.push("-g".to_owned());
            argv.push(glob.to_owned());
        }
        argv.push("--".to_owned());
        argv.push(pattern.to_owned());
        argv.push(guest_path.clone());

        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;
        let out = session
            .exec_command(
                ExecCommand::new(argv)
                    .cwd(GUEST_WORKSPACE_ROOT)
                    .timeout(Duration::from_secs(30)),
            )
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        if out.timed_out {
            return Err(ToolInvokeError::handler(
                "vm_grep timed out",
                Some("timeout".to_owned()),
            ));
        }
        if out.exit_code != 0 && out.exit_code != 1 {
            return Err(ToolInvokeError::handler(
                format!(
                    "rg exited {}: {}",
                    out.exit_code,
                    sanitize_error_message(&out.stderr_lossy())
                ),
                Some("grep_failed".to_owned()),
            ));
        }

        let raw_stdout = out.stdout_lossy();
        let all_lines: Vec<&str> = raw_stdout.lines().collect();
        let line_capped = all_lines.len() > MAX_GREP_MATCHES;
        let kept = &all_lines[..all_lines.len().min(MAX_GREP_MATCHES)];
        let joined = kept.join("\n");
        let (matches_text, byte_capped) = truncate_utf8_bytes(&joined, MAX_VM_OUTPUT_BYTES);

        Ok(json!({
            "ok": true,
            "path": guest_path,
            "match_count": kept.len(),
            "matches": matches_text,
            "truncated": line_capped || byte_capped,
        }))
    }
}
