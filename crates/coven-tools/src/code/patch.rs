use super::file::{apply_hunks_to_text, is_file_directive};
use super::types::{HunkLine, PatchHunk, PatchOp};
use super::*;

pub(super) fn parse_patch(raw: &str) -> Result<Vec<PatchOp>> {
    let normalized = raw.replace("\r\n", "\n");
    let lines: Vec<&str> = normalized.lines().collect();
    let begin_idx = lines
        .iter()
        .position(|line| line.trim() == "*** Begin Patch")
        .ok_or_else(|| CovenToolsError::Patch("missing '*** Begin Patch' header".to_owned()))?;
    let end_rel = lines[begin_idx + 1..]
        .iter()
        .position(|line| line.trim() == "*** End Patch")
        .ok_or_else(|| CovenToolsError::Patch("missing '*** End Patch' footer".to_owned()))?;
    let body = &lines[begin_idx + 1..begin_idx + 1 + end_rel];

    let mut ops = Vec::new();
    let mut i = 0usize;
    while i < body.len() {
        let line = body[i];
        if line.trim().is_empty() {
            i += 1;
            continue;
        }
        if let Some(raw_path) = line.strip_prefix("*** Add File:") {
            let path = resolve_workspace_file_path(raw_path.trim())?;
            i += 1;
            let mut added = Vec::new();
            while i < body.len() && !body[i].starts_with("*** ") {
                let Some(stripped) = body[i].strip_prefix('+') else {
                    return Err(CovenToolsError::Patch(format!(
                        "Add File '{path}' lines must start with '+'"
                    )));
                };
                added.push(stripped.to_owned());
                i += 1;
            }
            let content = if added.is_empty() {
                String::new()
            } else {
                let mut text = added.join("\n");
                text.push('\n');
                text
            };
            ops.push(PatchOp::Add { path, content });
        } else if let Some(raw_path) = line.strip_prefix("*** Delete File:") {
            let path = resolve_workspace_file_path(raw_path.trim())?;
            i += 1;
            ops.push(PatchOp::Delete { path });
        } else if let Some(raw_path) = line.strip_prefix("*** Update File:") {
            let path = resolve_workspace_file_path(raw_path.trim())?;
            i += 1;
            let mut move_to = None;
            if i < body.len()
                && let Some(dest) = body[i].strip_prefix("*** Move to:")
            {
                move_to = Some(resolve_workspace_file_path(dest.trim())?);
                i += 1;
            }

            let mut hunks: Vec<PatchHunk> = Vec::new();
            let mut current = PatchHunk::default();
            while i < body.len() && !is_file_directive(body[i]) {
                let hline = body[i];
                if hline == "*** End of File" {
                    i += 1;
                    continue;
                }
                if hline.starts_with("@@") {
                    if !current.lines.is_empty() {
                        hunks.push(current);
                        current = PatchHunk::default();
                    }
                    i += 1;
                    continue;
                }
                if let Some(rest) = hline.strip_prefix('+') {
                    current.lines.push(HunkLine::Add(rest.to_owned()));
                } else if let Some(rest) = hline.strip_prefix('-') {
                    current.lines.push(HunkLine::Remove(rest.to_owned()));
                } else if let Some(rest) = hline.strip_prefix(' ') {
                    current.lines.push(HunkLine::Context(rest.to_owned()));
                } else if hline.is_empty() {
                    current.lines.push(HunkLine::Context(String::new()));
                } else {
                    return Err(CovenToolsError::Patch(format!(
                        "invalid hunk line in '{path}': {hline}"
                    )));
                }
                i += 1;
            }
            if !current.lines.is_empty() {
                hunks.push(current);
            }
            if hunks.is_empty() && move_to.is_none() {
                return Err(CovenToolsError::Patch(format!(
                    "Update File '{path}' contains no hunks"
                )));
            }
            ops.push(PatchOp::Update {
                path,
                move_to,
                hunks,
            });
        } else {
            return Err(CovenToolsError::Patch(format!(
                "unexpected patch directive: {line}"
            )));
        }
    }

    if ops.is_empty() {
        return Err(CovenToolsError::Patch(
            "patch contains no file operations".to_owned(),
        ));
    }
    Ok(ops)
}

impl VmApplyPatchTool {
    /// Creates a [`VmApplyPatchTool`].
    #[must_use]
    pub fn new(vm: Arc<dyn VmSessionProvider>, approval: Arc<dyn ApprovalSink>) -> Self {
        Self { vm, approval }
    }
}

#[async_trait]
impl Tool for VmApplyPatchTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec::new(
            VM_APPLY_PATCH_TOOL,
            json!({
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "string",
                        "description": "Patch body enclosed in '*** Begin Patch' and '*** End Patch'."
                    }
                },
                "required": ["patch"],
                "additionalProperties": false
            }),
        )
        .with_description("Atomically apply a structured multi-file patch under /workspace.")
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::Inline
    }

    async fn call(&self, arguments: Value) -> std::result::Result<Value, ToolInvokeError> {
        let raw_patch = arguments
            .get("patch")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                ToolInvokeError::handler(
                    "patch must be a string",
                    Some("invalid_argument".to_owned()),
                )
            })?;
        let ops = parse_patch(raw_patch).map_err(CovenToolsError::into_tool_error)?;

        let touched_paths: Vec<String> = ops
            .iter()
            .map(|op| match op {
                PatchOp::Add { path, .. }
                | PatchOp::Delete { path }
                | PatchOp::Update { path, .. } => path.clone(),
            })
            .collect();
        let resource = if touched_paths.len() == 1 {
            touched_paths[0].clone()
        } else {
            GUEST_WORKSPACE_ROOT.to_owned()
        };

        enforce_approval(
            self.approval.as_ref(),
            ToolApprovalRequest {
                tool_name: VM_APPLY_PATCH_TOOL.to_owned(),
                resource,
                title: format!("Apply patch across {} file(s)", touched_paths.len()),
                command: None,
                path: touched_paths.first().cloned(),
                input_json: json!({ "files": &touched_paths }).to_string(),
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

        // Phase 1: Read current state and compute all target mutations in memory before writing anything.
        let mut working_tree: HashMap<String, Option<Vec<u8>>> = HashMap::new();
        let mut backups: HashMap<String, Option<Vec<u8>>> = HashMap::new();

        for op in &ops {
            match op {
                PatchOp::Add { path, content } => {
                    if !backups.contains_key(path) {
                        let existing = match session.files().read(path).await {
                            Ok(bytes) => Some(bytes.to_vec()),
                            Err(err) if err.code() == ErrorCode::NotFound => None,
                            Err(err) => return Err(CovenToolsError::Vm(err).into_tool_error()),
                        };
                        backups.insert(path.clone(), existing.clone());
                        working_tree.insert(path.clone(), existing);
                    }
                    if working_tree.get(path).and_then(Option::as_ref).is_some() {
                        return Err(CovenToolsError::Patch(format!(
                            "cannot Add File '{path}': file already exists"
                        ))
                        .into_tool_error());
                    }
                    working_tree.insert(path.clone(), Some(content.as_bytes().to_vec()));
                }
                PatchOp::Delete { path } => {
                    if !backups.contains_key(path) {
                        let existing = match session.files().read(path).await {
                            Ok(bytes) => Some(bytes.to_vec()),
                            Err(err) if err.code() == ErrorCode::NotFound => None,
                            Err(err) => return Err(CovenToolsError::Vm(err).into_tool_error()),
                        };
                        backups.insert(path.clone(), existing.clone());
                        working_tree.insert(path.clone(), existing);
                    }
                    if working_tree.get(path).and_then(Option::as_ref).is_none() {
                        return Err(CovenToolsError::Patch(format!(
                            "cannot Delete File '{path}': file does not exist"
                        ))
                        .into_tool_error());
                    }
                    working_tree.insert(path.clone(), None);
                }
                PatchOp::Update {
                    path,
                    move_to,
                    hunks,
                } => {
                    if !backups.contains_key(path) {
                        let bytes = session
                            .files()
                            .read(path)
                            .await
                            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;
                        backups.insert(path.clone(), Some(bytes.to_vec()));
                        working_tree.insert(path.clone(), Some(bytes.to_vec()));
                    }
                    let current_bytes = working_tree
                        .get(path)
                        .and_then(Option::as_ref)
                        .ok_or_else(|| {
                            CovenToolsError::Patch(format!(
                                "cannot Update File '{path}': file was deleted earlier in patch"
                            ))
                            .into_tool_error()
                        })?;
                    let current_str = std::str::from_utf8(current_bytes).map_err(|_| {
                        CovenToolsError::Patch(format!("file '{path}' is not valid UTF-8"))
                            .into_tool_error()
                    })?;
                    let updated = apply_hunks_to_text(current_str, path, hunks)
                        .map_err(CovenToolsError::into_tool_error)?;
                    if let Some(dest) = move_to
                        && dest != path
                    {
                        if !backups.contains_key(dest) {
                            let dest_existing = match session.files().read(dest).await {
                                Ok(bytes) => Some(bytes.to_vec()),
                                Err(err) if err.code() == ErrorCode::NotFound => None,
                                Err(err) => return Err(CovenToolsError::Vm(err).into_tool_error()),
                            };
                            backups.insert(dest.clone(), dest_existing);
                        }
                        working_tree.insert(path.clone(), None);
                        working_tree.insert(dest.clone(), Some(updated.into_bytes()));
                    } else {
                        working_tree.insert(path.clone(), Some(updated.into_bytes()));
                    }
                }
            }
        }

        // Phase 2: Commit computed file states, rolling back on mid-flight error.
        let mut committed_paths: Vec<String> = Vec::new();
        for (path, next_state) in &working_tree {
            let write_res = match next_state {
                Some(bytes) => session.files().write(path, bytes).await,
                None => session.files().delete(path, false).await,
            };
            if let Err(err) = write_res {
                for rollback_path in &committed_paths {
                    if let Some(orig) = backups.get(rollback_path) {
                        match orig {
                            Some(orig_bytes) => {
                                let _ = session.files().write(rollback_path, orig_bytes).await;
                            }
                            None => {
                                let _ = session.files().delete(rollback_path, false).await;
                            }
                        }
                    }
                }
                return Err(CovenToolsError::Vm(err).into_tool_error());
            }
            committed_paths.push(path.clone());
        }
        committed_paths.sort();

        Ok(json!({
            "ok": true,
            "files_modified": committed_paths,
        }))
    }
}
