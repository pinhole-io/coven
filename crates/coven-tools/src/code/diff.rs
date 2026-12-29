use super::*;

#[async_trait]
impl Tool for VmStageWorktreeTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_STAGE_WORKTREE_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "guest_dir": {
                        "type": "string",
                        "default": GUEST_WORKSPACE_ROOT,
                        "description": "Destination directory under /workspace."
                    }
                },
                "additionalProperties": false
            }),
        )
        .with_description("Stage the bot's bound host git worktree into guest /workspace.")
    }

    fn is_available(&self) -> bool {
        self.host_worktree_dir.is_some()
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let host_dir = self.host_worktree_dir.as_ref().ok_or_else(|| {
            ToolInvokeError::handler(
                "no host worktree is configured for this bot",
                Some("unavailable".to_owned()),
            )
        })?;
        let raw_guest = arguments
            .get("guest_dir")
            .and_then(Value::as_str)
            .unwrap_or(GUEST_WORKSPACE_ROOT);
        let guest_dir =
            resolve_workspace_path(raw_guest).map_err(CovenToolsError::into_tool_error)?;

        enforce_approval(
            self.approval.as_ref(),
            ToolApprovalRequest {
                tool_name: VM_STAGE_WORKTREE_TOOL.to_owned(),
                resource: guest_dir.clone(),
                title: format!("Stage host worktree into {guest_dir}"),
                command: None,
                path: Some(guest_dir.clone()),
                input_json: json!({ "guest_dir": &guest_dir }).to_string(),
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
        let summary = stage_host_directory(&session, host_dir, &guest_dir)
            .await
            .map_err(CovenToolsError::into_tool_error)?;

        Ok(json!({
            "ok": true,
            "guest_dir": summary.guest_dir,
            "files_staged": summary.files_staged,
            "archive_bytes": summary.archive_bytes,
            "parts_uploaded": summary.parts_uploaded,
        }))
    }
}

/// Tool wrapper around [`export_guest_diff_to_worktree_with_message`] bound to the bot's host worktree.
pub struct VmExportDiffTool {
    pub(super) vm: Arc<dyn VmSessionProvider>,
    pub(super) approval: Arc<dyn ApprovalSink>,
    pub(super) host_worktree_dir: Option<PathBuf>,
}

impl VmExportDiffTool {
    /// Creates a [`VmExportDiffTool`].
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

#[async_trait]
impl Tool for VmExportDiffTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_EXPORT_DIFF_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "guest_dir": {
                        "type": "string",
                        "default": GUEST_WORKSPACE_ROOT,
                        "description": "Source git directory under /workspace."
                    },
                    "commit_message": {
                        "type": "string",
                        "default": "Apply Coven VM changes",
                        "description": "Commit message recorded on the host worktree branch."
                    }
                },
                "additionalProperties": false
            }),
        )
        .with_description(
            "Export git changes from guest /workspace and commit them onto the bound host worktree branch.",
        )
    }

    fn is_available(&self) -> bool {
        self.host_worktree_dir.is_some()
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let host_dir = self.host_worktree_dir.as_ref().ok_or_else(|| {
            ToolInvokeError::handler(
                "no host worktree is configured for this bot",
                Some("unavailable".to_owned()),
            )
        })?;
        let raw_guest = arguments
            .get("guest_dir")
            .and_then(Value::as_str)
            .unwrap_or(GUEST_WORKSPACE_ROOT);
        let guest_dir =
            resolve_workspace_path(raw_guest).map_err(CovenToolsError::into_tool_error)?;
        let commit_message = arguments
            .get("commit_message")
            .and_then(Value::as_str)
            .unwrap_or("Apply Coven VM changes");

        enforce_approval(
            self.approval.as_ref(),
            ToolApprovalRequest {
                tool_name: VM_EXPORT_DIFF_TOOL.to_owned(),
                resource: "worktree://export-diff".to_owned(),
                title: format!("Export VM diff from {guest_dir} to host worktree"),
                command: None,
                path: Some(guest_dir.clone()),
                input_json: json!({
                    "guest_dir": &guest_dir,
                    "commit_message": commit_message,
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
        let summary = export_guest_diff_to_worktree_with_message(
            &session,
            &guest_dir,
            host_dir,
            commit_message,
        )
        .await
        .map_err(CovenToolsError::into_tool_error)?;

        Ok(json!({
            "ok": true,
            "guest_dir": summary.guest_dir,
            "diff_bytes": summary.diff_bytes,
            "commit_sha": summary.commit_sha,
        }))
    }
}
