//! Coding microVM tools (`vm_read`, `vm_write`, `vm_apply_patch`, `vm_ls`, `vm_grep`,
//! `vm_exec`, `vm_stage_worktree`, `vm_export_diff`) and host<->guest git worktree helpers.

// std
use std::collections::HashMap;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

// external crates
use async_trait::async_trait;
use flate2::Compression;
use flate2::write::GzEncoder;
use kevin::{ErrorCode, ExecCommand, Session};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use superglue::tools::{
    OnToolError, Tool, ToolContextPolicy, ToolInvokeError, ToolRegistry, ToolRetryPolicy, ToolSpec,
};
use tokio::process::Command;

// local crate
use crate::approval::{ApprovalSink, ToolApprovalRequest, enforce_approval};
use crate::error::{CovenToolsError, Result, sanitize_error_message};
use crate::lease::VmSessionProvider;

mod diff;
mod file;
mod guest;
mod patch;
mod types;
mod vm_exec_tool;
mod vm_grep_tool;

pub use diff::VmExportDiffTool;
pub use file::register_coding_tools;
use file::walk_and_append_dir;
pub use guest::{export_guest_diff_to_worktree, export_guest_diff_to_worktree_with_message};
pub use types::{CodingToolsConfig, VmLsTool, VmReadTool, VmStageWorktreeTool, VmWriteTool};
pub use vm_exec_tool::VmExecTool;
pub use vm_grep_tool::VmGrepTool;

/// Canonical guest workspace root inside Coding and Hybrid microVMs.
pub const GUEST_WORKSPACE_ROOT: &str = "/workspace";

/// Maximum byte size returned by `vm_read`, `vm_ls`, `vm_grep`, and `vm_exec` streams (256 KiB).
pub const MAX_VM_OUTPUT_BYTES: usize = 256 * 1024;

/// Maximum match lines returned by `vm_grep`.
pub const MAX_GREP_MATCHES: usize = 200;

/// Maximum `vm_exec` timeout in seconds (1 hour).
pub const MAX_EXEC_TIMEOUT_SECS: u64 = 3_600;

/// Maximum archive chunk size uploaded in a single `upload_stream` RPC (15 MiB).
pub const MAX_STAGE_PART_BYTES: usize = 15 * 1024 * 1024;

/// Maximum binary git diff size exported from a guest VM (4 MiB).
pub const MAX_EXPORT_DIFF_BYTES: usize = 4 * 1024 * 1024;

const STAGE_ARCHIVE_PATH: &str = "/workspace/.coven-stage.tar.gz";
const EXPORT_PATCH_FILENAME: &str = ".coven-export.patch";
const SKIPPED_HOST_DIRS: &[&str] = &[".git", "target", "node_modules"];

/// Tool name constants for Coding and Hybrid modes.
pub const VM_READ_TOOL: &str = "vm_read";
/// Tool name for writing a file under `/workspace`.
pub const VM_WRITE_TOOL: &str = "vm_write";
/// Tool name for atomic multi-file patching under `/workspace`.
pub const VM_APPLY_PATCH_TOOL: &str = "vm_apply_patch";
/// Tool name for listing a directory under `/workspace`.
pub const VM_LS_TOOL: &str = "vm_ls";
/// Tool name for searching `/workspace` with `rg`.
pub const VM_GREP_TOOL: &str = "vm_grep";
/// Tool name for running a shell command inside `/workspace`.
pub const VM_EXEC_TOOL: &str = "vm_exec";
/// Tool name for staging the bound host worktree into `/workspace`.
pub const VM_STAGE_WORKTREE_TOOL: &str = "vm_stage_worktree";
/// Tool name for exporting guest git changes back to the bound host worktree.
pub const VM_EXPORT_DIFF_TOOL: &str = "vm_export_diff";

/// Coding tool names registered on `Coding` and `Hybrid` bots.
pub const CODING_TOOL_NAMES: &[&str] = &[
    VM_READ_TOOL,
    VM_WRITE_TOOL,
    VM_APPLY_PATCH_TOOL,
    VM_LS_TOOL,
    VM_GREP_TOOL,
    VM_EXEC_TOOL,
    VM_STAGE_WORKTREE_TOOL,
    VM_EXPORT_DIFF_TOOL,
];

/// Resolves a relative or `/workspace`-rooted guest directory/file path, rejecting `..` escapes.
pub fn resolve_workspace_path(raw: &str) -> Result<String> {
    if raw.contains('\0') || raw.chars().any(char::is_control) {
        return Err(CovenToolsError::InvalidPath {
            path: raw.to_owned(),
            reason: "path must not contain NUL or control characters",
        });
    }

    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == GUEST_WORKSPACE_ROOT {
        return Ok(GUEST_WORKSPACE_ROOT.to_owned());
    }

    let rel_part = if trimmed.starts_with('/') {
        let path = Path::new(trimmed);
        path.strip_prefix(GUEST_WORKSPACE_ROOT)
            .map_err(|_| CovenToolsError::InvalidPath {
                path: raw.to_owned(),
                reason: "absolute path must reside under /workspace",
            })?
    } else {
        Path::new(trimmed)
    };

    let mut segments: Vec<String> = Vec::new();
    for comp in rel_part.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(os) => {
                let seg = os.to_str().ok_or_else(|| CovenToolsError::InvalidPath {
                    path: raw.to_owned(),
                    reason: "path must be valid UTF-8",
                })?;
                if seg.is_empty() || seg.contains('/') || seg.contains('\\') {
                    return Err(CovenToolsError::InvalidPath {
                        path: raw.to_owned(),
                        reason: "path contains invalid separator",
                    });
                }
                segments.push(seg.to_owned());
            }
            Component::ParentDir => {
                if segments.pop().is_none() {
                    return Err(CovenToolsError::InvalidPath {
                        path: raw.to_owned(),
                        reason: "path escapes /workspace via '..'",
                    });
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(CovenToolsError::InvalidPath {
                    path: raw.to_owned(),
                    reason: "unexpected root or prefix component",
                });
            }
        }
    }

    if segments.is_empty() {
        Ok(GUEST_WORKSPACE_ROOT.to_owned())
    } else {
        Ok(format!("{GUEST_WORKSPACE_ROOT}/{}", segments.join("/")))
    }
}

/// Resolves a file path strictly inside `/workspace` (rejecting `/workspace` root itself).
pub fn resolve_workspace_file_path(raw: &str) -> Result<String> {
    let resolved = resolve_workspace_path(raw)?;
    if resolved == GUEST_WORKSPACE_ROOT {
        return Err(CovenToolsError::InvalidPath {
            path: raw.to_owned(),
            reason: "expected a file path inside /workspace, not the root directory",
        });
    }
    Ok(resolved)
}

/// Truncates `text` to at most `max_bytes` on a valid UTF-8 character boundary.
#[must_use]
pub fn truncate_utf8_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_owned(), false);
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    (text[..end].to_owned(), true)
}

/// Detects concrete destructive shell commands inside `/workspace` that must require interactive human approval.
#[must_use]
pub fn is_destructive_vm_command(command: &str) -> bool {
    let normalized = command.to_ascii_lowercase();
    for pattern in [
        "rm -rf /workspace",
        "rm -fr /workspace",
        "rm -r /workspace",
        "rm -rf /",
        "rm -fr /",
        "rm -rf *",
        "rm -rf .",
        "git reset --hard",
        "git clean -fd",
        "git clean -xfd",
        "git clean -df",
        "mkfs",
        "dd if=",
        "shutdown",
        "poweroff",
        "reboot",
    ] {
        if normalized.contains(pattern) {
            return true;
        }
    }
    false
}

/// Summary returned by [`stage_host_directory`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageSummary {
    /// Target directory inside the guest VM.
    pub guest_dir: String,
    /// Number of regular files packed into the archive.
    pub files_staged: usize,
    /// Compressed `.tar.gz` payload size in bytes.
    pub archive_bytes: usize,
    /// Number of upload chunks/parts transferred.
    pub parts_uploaded: usize,
}

/// Summary returned by [`export_guest_diff_to_worktree`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportDiffSummary {
    /// Guest directory diffed against `HEAD`.
    pub guest_dir: String,
    /// Host git worktree directory where the commit was created.
    pub host_worktree_dir: PathBuf,
    /// Size of the binary unified diff in bytes.
    pub diff_bytes: usize,
    /// Resulting git commit SHA on the host worktree branch.
    pub commit_sha: String,
}

/// Walks `host_dir` in `spawn_blocking` (skipping `.git`, `target`, `node_modules` and rejecting symlinks,
/// FIFOs, devices, and `..`), packs a deterministic `.tar.gz`, uploads it to `/workspace/.coven-stage.tar.gz`
/// (splitting into parts when `> 15 MiB`), extracts into `guest_dir`, and deletes the archive.
pub async fn stage_host_directory(
    session: &Session,
    host_dir: &Path,
    guest_dir: &str,
) -> Result<StageSummary> {
    let resolved_guest = resolve_workspace_path(guest_dir)?;
    let host_root = host_dir.to_path_buf();

    let (archive_bytes, files_staged) =
        tokio::task::spawn_blocking(move || pack_deterministic_tar_gz(&host_root))
            .await
            .map_err(|err| CovenToolsError::Io(std::io::Error::other(err.to_string())))??;

    let total_bytes = archive_bytes.len();
    let parts_uploaded = if total_bytes <= MAX_STAGE_PART_BYTES {
        session
            .files()
            .upload_stream(STAGE_ARCHIVE_PATH, &archive_bytes, 0o600)
            .await?;
        1
    } else {
        let mut part_paths = Vec::new();
        for (idx, chunk) in archive_bytes.chunks(MAX_STAGE_PART_BYTES).enumerate() {
            let part_path = format!("{STAGE_ARCHIVE_PATH}.part{idx:04}");
            session
                .files()
                .upload_stream(&part_path, chunk, 0o600)
                .await?;
            part_paths.push(part_path);
        }
        let mut cat_argv = vec![
            "bash".to_owned(),
            "-lc".to_owned(),
            "cat \"$@\" > /workspace/.coven-stage.tar.gz && rm -f \"$@\"".to_owned(),
            "coven-cat".to_owned(),
        ];
        cat_argv.extend(part_paths.iter().cloned());
        session
            .exec_command(ExecCommand::new(cat_argv).timeout(Duration::from_secs(120)))
            .await?
            .ensure_success("concatenate stage archive parts")?;
        for part_path in &part_paths {
            let _ = session.files().delete(part_path, false).await;
        }
        part_paths.len()
    };

    let extract_script = concat!(
        "mkdir -p -- \"$1\" && ",
        "tar -xzf /workspace/.coven-stage.tar.gz -C \"$1\" && ",
        "rm -f /workspace/.coven-stage.tar.gz && ",
        "if [ ! -d \"$1/.git\" ]; then ",
        "git -C \"$1\" init -q && ",
        "git -C \"$1\" config user.name 'Coven Stage' && ",
        "git -C \"$1\" config user.email 'stage@mancer.local' && ",
        "git -C \"$1\" add -A && ",
        "git -C \"$1\" commit -q --allow-empty -m 'stage baseline'; ",
        "fi"
    );
    let extract_res = session
        .exec_command(
            ExecCommand::new([
                "bash",
                "-lc",
                extract_script,
                "coven-stage",
                &resolved_guest,
            ])
            .timeout(Duration::from_secs(120)),
        )
        .await;

    // Always delete the uploaded archive via the files RPC as well so both real VMs and MockServer clean up.
    let _ = session.files().delete(STAGE_ARCHIVE_PATH, false).await;
    extract_res?.ensure_success("extract staged archive")?;

    Ok(StageSummary {
        guest_dir: resolved_guest,
        files_staged,
        archive_bytes: total_bytes,
        parts_uploaded,
    })
}

fn pack_deterministic_tar_gz(host_root: &Path) -> Result<(Vec<u8>, usize)> {
    let root_meta = std::fs::symlink_metadata(host_root).map_err(CovenToolsError::Io)?;
    if root_meta.file_type().is_symlink() {
        return Err(CovenToolsError::UnsafeHostEntry {
            path: host_root.to_path_buf(),
            reason: "host root directory must not be a symlink",
        });
    }
    if !root_meta.is_dir() {
        return Err(CovenToolsError::UnsafeHostEntry {
            path: host_root.to_path_buf(),
            reason: "host root path is not a directory",
        });
    }

    let encoder = GzEncoder::new(Vec::new(), Compression::default());
    let mut tar_builder = tar::Builder::new(encoder);
    tar_builder.follow_symlinks(false);

    let mut files_staged = 0usize;
    walk_and_append_dir(
        host_root,
        Path::new(""),
        &mut tar_builder,
        &mut files_staged,
    )?;

    let encoder = tar_builder.into_inner().map_err(CovenToolsError::Io)?;
    let compressed = encoder.finish().map_err(CovenToolsError::Io)?;
    Ok((compressed, files_staged))
}

/// Applies a `*** Begin Patch` ... `*** End Patch` multi-file patch atomically under `/workspace`.
pub struct VmApplyPatchTool {
    vm: Arc<dyn VmSessionProvider>,
    approval: Arc<dyn ApprovalSink>,
}

#[cfg(test)]
mod tests;
