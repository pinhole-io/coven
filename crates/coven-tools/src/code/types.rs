use super::*;

// ---------------------------------------------------------------------------
// Patch parser & atomic applier (`*** Begin Patch` ... `*** End Patch`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(super) enum PatchOp {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<PatchHunk>,
    },
}

#[derive(Debug, Clone)]
pub(super) enum HunkLine {
    Context(String),
    Remove(String),
    Add(String),
}

#[derive(Debug, Clone, Default)]
pub(super) struct PatchHunk {
    pub(super) lines: Vec<HunkLine>,
}

// ---------------------------------------------------------------------------
// Tool implementations
// ---------------------------------------------------------------------------

/// Configuration for registering Coding VM tools onto a bot's [`ToolRegistry`].
#[derive(Clone)]
pub struct CodingToolsConfig {
    /// Shared VM session provider.
    pub vm: Arc<dyn VmSessionProvider>,
    /// Host approval sink gating writes, patches, exec, staging, and diff export.
    pub approval: Arc<dyn ApprovalSink>,
    /// Optional bound host git worktree directory for `vm_stage_worktree` and `vm_export_diff`.
    pub host_worktree_dir: Option<PathBuf>,
}

/// Reads a bounded line window (capped at 256 KiB) from a guest file under `/workspace`.
pub struct VmReadTool {
    pub(super) vm: Arc<dyn VmSessionProvider>,
}

impl VmReadTool {
    /// Creates a [`VmReadTool`].
    #[must_use]
    pub fn new(vm: Arc<dyn VmSessionProvider>) -> Self {
        Self { vm }
    }
}

#[async_trait]
impl Tool for VmReadTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_READ_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path inside /workspace."
                    },
                    "offset_line": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 1,
                        "description": "1-indexed starting line number."
                    },
                    "limit_lines": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 2000,
                        "default": 200,
                        "description": "Maximum number of lines to read."
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        )
        .with_description(
            "Read a bounded line window (capped at 256 KiB) from a file under /workspace.",
        )
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::OffloadWhenLarge
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let raw_path = arguments
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "path must be a string",
                    Some("invalid_argument".to_owned()),
                )
            })?;
        let guest_path =
            resolve_workspace_file_path(raw_path).map_err(CovenToolsError::into_tool_error)?;
        let offset_line = arguments
            .get("offset_line")
            .and_then(Value::as_u64)
            .unwrap_or(1)
            .max(1) as usize;
        let limit_lines = arguments
            .get("limit_lines")
            .and_then(Value::as_u64)
            .unwrap_or(200)
            .clamp(1, 2_000) as usize;

        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;
        let raw_bytes = session
            .files()
            .read(&guest_path)
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let text = String::from_utf8_lossy(&raw_bytes);
        let all_lines: Vec<&str> = text.lines().collect();
        let total_lines = all_lines.len();
        let start_idx = offset_line.saturating_sub(1).min(total_lines);
        let end_idx = start_idx.saturating_add(limit_lines).min(total_lines);
        let windowed = all_lines[start_idx..end_idx].join("\n");
        let (content, byte_truncated) = truncate_utf8_bytes(&windowed, MAX_VM_OUTPUT_BYTES);

        Ok(json!({
            "ok": true,
            "path": guest_path,
            "content": content,
            "start_line": if total_lines == 0 { 0 } else { start_idx + 1 },
            "end_line": end_idx,
            "total_lines": total_lines,
            "truncated": byte_truncated || end_idx < total_lines,
        }))
    }
}

/// Writes a UTF-8 file under `/workspace`, gated by [`ApprovalSink`].
pub struct VmWriteTool {
    pub(super) vm: Arc<dyn VmSessionProvider>,
    pub(super) approval: Arc<dyn ApprovalSink>,
}

impl VmWriteTool {
    /// Creates a [`VmWriteTool`].
    #[must_use]
    pub fn new(vm: Arc<dyn VmSessionProvider>, approval: Arc<dyn ApprovalSink>) -> Self {
        Self { vm, approval }
    }
}

#[async_trait]
impl Tool for VmWriteTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_WRITE_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Destination file path under /workspace." },
                    "content": { "type": "string", "description": "Full UTF-8 file content to write." }
                },
                "required": ["path", "content"],
                "additionalProperties": false
            }),
        )
        .with_description("Write a text file under /workspace inside the coding VM.")
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let raw_path = arguments
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "path must be a string",
                    Some("invalid_argument".to_owned()),
                )
            })?;
        let content = arguments
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "content must be a string",
                    Some("invalid_argument".to_owned()),
                )
            })?;
        let guest_path =
            resolve_workspace_file_path(raw_path).map_err(CovenToolsError::into_tool_error)?;

        enforce_approval(
            self.approval.as_ref(),
            ToolApprovalRequest {
                tool_name: VM_WRITE_TOOL.to_owned(),
                resource: guest_path.clone(),
                title: format!("Write {}", guest_path),
                command: None,
                path: Some(guest_path.clone()),
                input_json: json!({
                    "path": &guest_path,
                    "bytes": content.len(),
                })
                .to_string(),
                requires_human: false,
            },
        )
        .await
        .map_err(CovenToolsError::into_tool_error)?;

        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;
        session
            .files()
            .write(&guest_path, content.as_bytes())
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        Ok(json!({
            "ok": true,
            "path": guest_path,
            "bytes_written": content.len(),
        }))
    }
}

/// Lists directory entries under `/workspace`.
pub struct VmLsTool {
    pub(super) vm: Arc<dyn VmSessionProvider>,
}

impl VmLsTool {
    /// Creates a [`VmLsTool`].
    #[must_use]
    pub fn new(vm: Arc<dyn VmSessionProvider>) -> Self {
        Self { vm }
    }
}

#[async_trait]
impl Tool for VmLsTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_LS_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "default": GUEST_WORKSPACE_ROOT,
                        "description": "Directory path under /workspace."
                    }
                },
                "additionalProperties": false
            }),
        )
        .with_description("List directory entries under /workspace inside the coding VM.")
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::OffloadWhenLarge
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let raw_path = arguments
            .get("path")
            .and_then(Value::as_str)
            .unwrap_or(GUEST_WORKSPACE_ROOT);
        let guest_path =
            resolve_workspace_path(raw_path).map_err(CovenToolsError::into_tool_error)?;

        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;
        let mut entries = session
            .files()
            .list(&guest_path)
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;
        entries.sort_by(|a, b| a.name.cmp(&b.name));

        let mut items = Vec::new();
        let mut approx_bytes = 0usize;
        let mut truncated = false;
        for entry in entries {
            let item = json!({
                "name": entry.name,
                "is_dir": entry.is_dir,
                "size_bytes": entry.size_bytes,
                "mode": entry.mode,
            });
            let encoded_len = item.to_string().len();
            if approx_bytes + encoded_len > MAX_VM_OUTPUT_BYTES {
                truncated = true;
                break;
            }
            approx_bytes += encoded_len;
            items.push(item);
        }

        Ok(json!({
            "ok": true,
            "path": guest_path,
            "entries": items,
            "truncated": truncated,
        }))
    }
}

/// Tool wrapper around [`stage_host_directory`] bound to the bot's configured host worktree.
pub struct VmStageWorktreeTool {
    pub(super) vm: Arc<dyn VmSessionProvider>,
    pub(super) approval: Arc<dyn ApprovalSink>,
    pub(super) host_worktree_dir: Option<PathBuf>,
}

impl VmStageWorktreeTool {
    /// Creates a [`VmStageWorktreeTool`].
    #[must_use]
    pub fn new(
        vm: Arc<dyn VmSessionProvider>,
        approval: Arc<dyn ApprovalSink>,
        host_worktree_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            vm,
            approval,
            host_worktree_dir,
        }
    }
}
