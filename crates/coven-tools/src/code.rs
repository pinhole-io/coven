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

fn walk_and_append_dir<W: Write>(
    host_root: &Path,
    rel_dir: &Path,
    builder: &mut tar::Builder<W>,
    files_staged: &mut usize,
) -> Result<()> {
    let current_dir = if rel_dir.as_os_str().is_empty() {
        host_root.to_path_buf()
    } else {
        host_root.join(rel_dir)
    };

    let mut entries: Vec<std::fs::DirEntry> =
        std::fs::read_dir(&current_dir)?.collect::<std::result::Result<Vec<_>, _>>()?;
    entries.sort_by_key(std::fs::DirEntry::file_name);

    for entry in entries {
        let entry_path = entry.path();
        let file_name_os = entry.file_name();
        let Some(name) = file_name_os.to_str() else {
            return Err(CovenToolsError::UnsafeHostEntry {
                path: entry_path,
                reason: "non-UTF-8 file name",
            });
        };
        if name == "." || name == ".." {
            return Err(CovenToolsError::UnsafeHostEntry {
                path: entry_path,
                reason: "parent directory traversal component",
            });
        }

        let file_type = entry.file_type()?;
        if file_type.is_symlink() {
            return Err(CovenToolsError::UnsafeHostEntry {
                path: entry_path,
                reason: "symlinks are forbidden when staging into a VM",
            });
        }

        if SKIPPED_HOST_DIRS.contains(&name) {
            continue;
        }

        let rel_path = if rel_dir.as_os_str().is_empty() {
            PathBuf::from(name)
        } else {
            rel_dir.join(name)
        };
        if rel_path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        }) {
            return Err(CovenToolsError::UnsafeHostEntry {
                path: entry_path,
                reason: "relative archive path contains disallowed component",
            });
        }

        if file_type.is_dir() {
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Directory);
            header.set_size(0);
            header.set_mode(0o755);
            header.set_uid(0);
            header.set_gid(0);
            header.set_mtime(0);
            header.set_cksum();
            builder.append_data(&mut header, &rel_path, std::io::empty())?;
            walk_and_append_dir(host_root, &rel_path, builder, files_staged)?;
        } else if file_type.is_file() {
            let metadata = entry.metadata()?;
            let data = std::fs::read(&entry_path)?;
            let mut header = tar::Header::new_gnu();
            header.set_entry_type(tar::EntryType::Regular);
            header.set_size(data.len() as u64);
            header.set_mode(deterministic_file_mode(&metadata));
            header.set_uid(0);
            header.set_gid(0);
            header.set_mtime(0);
            header.set_cksum();
            builder.append_data(&mut header, &rel_path, data.as_slice())?;
            *files_staged += 1;
        } else {
            return Err(CovenToolsError::UnsafeHostEntry {
                path: entry_path,
                reason: "special files (FIFOs, sockets, devices) are forbidden",
            });
        }
    }
    Ok(())
}

#[cfg(unix)]
fn deterministic_file_mode(meta: &std::fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    if meta.permissions().mode() & 0o111 != 0 {
        0o755
    } else {
        0o644
    }
}

#[cfg(not(unix))]
fn deterministic_file_mode(_meta: &std::fs::Metadata) -> u32 {
    0o644
}

/// Exports uncommitted and staged binary git changes from `guest_dir` inside `session`,
/// applies them to `host_worktree_dir` with `core.hooksPath=/dev/null` and `core.symlinks=false`,
/// and records a clean commit authored by `"Coven Bot <bot@mancer.local>"`.
pub async fn export_guest_diff_to_worktree(
    session: &Session,
    guest_dir: &str,
    host_worktree_dir: &Path,
) -> Result<ExportDiffSummary> {
    export_guest_diff_to_worktree_with_message(
        session,
        guest_dir,
        host_worktree_dir,
        "Apply Coven VM changes",
    )
    .await
}

/// Like [`export_guest_diff_to_worktree`] with a custom commit message.
pub async fn export_guest_diff_to_worktree_with_message(
    session: &Session,
    guest_dir: &str,
    host_worktree_dir: &Path,
    commit_message: &str,
) -> Result<ExportDiffSummary> {
    let resolved_guest = resolve_workspace_path(guest_dir)?;
    let worktree_meta = std::fs::symlink_metadata(host_worktree_dir)?;
    if worktree_meta.file_type().is_symlink() || !worktree_meta.is_dir() {
        return Err(CovenToolsError::UnsafeHostEntry {
            path: host_worktree_dir.to_path_buf(),
            reason: "host worktree path must be a real directory",
        });
    }

    let guest_patch_path = format!("{resolved_guest}/{EXPORT_PATCH_FILENAME}");
    let diff_cmd = "git -C \"$1\" add -N . && git -C \"$1\" diff HEAD --binary > \"$2\"";
    let exec_out = session
        .exec_command(
            ExecCommand::new([
                "bash",
                "-lc",
                diff_cmd,
                "coven-diff",
                &resolved_guest,
                &guest_patch_path,
            ])
            .cwd(&resolved_guest)
            .timeout(Duration::from_secs(120)),
        )
        .await?
        .ensure_success("git diff HEAD --binary")?;

    let downloaded = match session.files().download_stream(&guest_patch_path).await {
        Ok(bytes) => {
            let _ = session.files().delete(&guest_patch_path, false).await;
            bytes.to_vec()
        }
        Err(err) if err.code() == ErrorCode::NotFound => {
            if exec_out.stdout.starts_with(b"diff --git ") {
                exec_out.stdout.to_vec()
            } else {
                return Err(CovenToolsError::EmptyDiff);
            }
        }
        Err(err) => return Err(CovenToolsError::Vm(err)),
    };

    if downloaded.len() > MAX_EXPORT_DIFF_BYTES {
        return Err(CovenToolsError::DiffTooLarge {
            bytes: downloaded.len(),
            max_bytes: MAX_EXPORT_DIFF_BYTES,
        });
    }
    if downloaded.iter().all(u8::is_ascii_whitespace) {
        return Err(CovenToolsError::EmptyDiff);
    }

    let mut patch_bytes = downloaded;
    if !patch_bytes.ends_with(b"\n") {
        patch_bytes.push(b'\n');
    }
    let diff_bytes = patch_bytes.len();

    let temp_patch = tokio::task::spawn_blocking(move || -> std::io::Result<tempfile::TempPath> {
        let mut tmp = tempfile::NamedTempFile::new()?;
        tmp.write_all(&patch_bytes)?;
        tmp.flush()?;
        Ok(tmp.into_temp_path())
    })
    .await
    .map_err(|err| CovenToolsError::Io(std::io::Error::other(err.to_string())))??;

    let apply_out = Command::new("git")
        .arg("-C")
        .arg(host_worktree_dir)
        .args([
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.symlinks=false",
            "apply",
            "--index",
            "--binary",
        ])
        .arg(temp_patch.as_os_str())
        .output()
        .await?;
    if !apply_out.status.success() {
        return Err(CovenToolsError::HostGitFailed {
            step: "apply",
            stderr: sanitize_error_message(&String::from_utf8_lossy(&apply_out.stderr)),
        });
    }

    let clean_msg = {
        let trimmed = commit_message.trim();
        if trimmed.is_empty() {
            "Apply Coven VM changes"
        } else {
            trimmed
        }
    };

    let commit_out = Command::new("git")
        .arg("-C")
        .arg(host_worktree_dir)
        .args([
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Coven Bot",
            "-c",
            "user.email=bot@mancer.local",
            "commit",
            "-m",
            clean_msg,
        ])
        .output()
        .await?;
    if !commit_out.status.success() {
        return Err(CovenToolsError::HostGitFailed {
            step: "commit",
            stderr: sanitize_error_message(&String::from_utf8_lossy(&commit_out.stderr)),
        });
    }

    let rev_out = Command::new("git")
        .arg("-C")
        .arg(host_worktree_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .await?;
    let commit_sha = String::from_utf8_lossy(&rev_out.stdout).trim().to_owned();

    Ok(ExportDiffSummary {
        guest_dir: resolved_guest,
        host_worktree_dir: host_worktree_dir.to_path_buf(),
        diff_bytes,
        commit_sha,
    })
}

// ---------------------------------------------------------------------------
// Patch parser & atomic applier (`*** Begin Patch` ... `*** End Patch`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum PatchOp {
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
enum HunkLine {
    Context(String),
    Remove(String),
    Add(String),
}

#[derive(Debug, Clone, Default)]
struct PatchHunk {
    lines: Vec<HunkLine>,
}

fn parse_patch(raw: &str) -> Result<Vec<PatchOp>> {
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

fn is_file_directive(line: &str) -> bool {
    line.starts_with("*** Add File:")
        || line.starts_with("*** Delete File:")
        || line.starts_with("*** Update File:")
}

fn apply_hunks_to_text(original: &str, path: &str, hunks: &[PatchHunk]) -> Result<String> {
    let had_trailing_newline = original.ends_with('\n');
    let mut file_lines: Vec<String> = original.lines().map(str::to_owned).collect();
    let mut cursor = 0usize;

    for (hunk_idx, hunk) in hunks.iter().enumerate() {
        let old_pattern: Vec<&str> = hunk
            .lines
            .iter()
            .filter_map(|line| match line {
                HunkLine::Context(s) | HunkLine::Remove(s) => Some(s.as_str()),
                HunkLine::Add(_) => None,
            })
            .collect();
        let replacement: Vec<String> = hunk
            .lines
            .iter()
            .filter_map(|line| match line {
                HunkLine::Context(s) | HunkLine::Add(s) => Some(s.clone()),
                HunkLine::Remove(_) => None,
            })
            .collect();

        if old_pattern.is_empty() {
            file_lines.splice(cursor..cursor, replacement.iter().cloned());
            cursor += replacement.len();
            continue;
        }

        let match_pos = find_subslice(&file_lines, &old_pattern, cursor, false)
            .or_else(|| find_subslice(&file_lines, &old_pattern, cursor, true))
            .ok_or_else(|| {
                CovenToolsError::Patch(format!(
                    "hunk {} failed to match context in '{path}'",
                    hunk_idx + 1
                ))
            })?;

        let end_pos = match_pos + old_pattern.len();
        let rep_len = replacement.len();
        file_lines.splice(match_pos..end_pos, replacement);
        cursor = match_pos + rep_len;
    }

    if file_lines.is_empty() {
        return Ok(String::new());
    }
    let mut out = file_lines.join("\n");
    if had_trailing_newline || !original.is_empty() {
        out.push('\n');
    }
    Ok(out)
}

fn find_subslice(
    haystack: &[String],
    needle: &[&str],
    start: usize,
    trim_end: bool,
) -> Option<usize> {
    if needle.len() > haystack.len() || start > haystack.len() - needle.len() {
        return None;
    }
    (start..=haystack.len() - needle.len()).find(|&pos| {
        haystack[pos..pos + needle.len()]
            .iter()
            .zip(needle.iter())
            .all(|(a, b)| {
                if trim_end {
                    a.trim_end() == b.trim_end()
                } else {
                    a.as_str() == *b
                }
            })
    })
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
    vm: Arc<dyn VmSessionProvider>,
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
    vm: Arc<dyn VmSessionProvider>,
    approval: Arc<dyn ApprovalSink>,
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

/// Applies a `*** Begin Patch` ... `*** End Patch` multi-file patch atomically under `/workspace`.
pub struct VmApplyPatchTool {
    vm: Arc<dyn VmSessionProvider>,
    approval: Arc<dyn ApprovalSink>,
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

/// Lists directory entries under `/workspace`.
pub struct VmLsTool {
    vm: Arc<dyn VmSessionProvider>,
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

/// Runs `rg --line-number --color=never` inside `/workspace`, bounded at 200 matches and 256 KiB.
pub struct VmGrepTool {
    vm: Arc<dyn VmSessionProvider>,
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

/// Executes `["bash", "-lc", cmd]` inside guest `/workspace`, gated by [`ApprovalSink`].
pub struct VmExecTool {
    vm: Arc<dyn VmSessionProvider>,
    approval: Arc<dyn ApprovalSink>,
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

/// Tool wrapper around [`stage_host_directory`] bound to the bot's configured host worktree.
pub struct VmStageWorktreeTool {
    vm: Arc<dyn VmSessionProvider>,
    approval: Arc<dyn ApprovalSink>,
    host_worktree_dir: Option<PathBuf>,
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
    vm: Arc<dyn VmSessionProvider>,
    approval: Arc<dyn ApprovalSink>,
    host_worktree_dir: Option<PathBuf>,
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

/// Registers all Coding VM tools onto `registry`.
pub async fn register_coding_tools(
    registry: &ToolRegistry,
    config: CodingToolsConfig,
) -> std::result::Result<(), ToolInvokeError> {
    let policy = ToolRetryPolicy {
        on_error: OnToolError::Skip,
    };
    registry
        .register_with_policy(
            Arc::new(VmReadTool::new(Arc::clone(&config.vm))),
            policy.clone(),
        )
        .await?;
    registry
        .register_with_policy(
            Arc::new(VmWriteTool::new(
                Arc::clone(&config.vm),
                Arc::clone(&config.approval),
            )),
            policy.clone(),
        )
        .await?;
    registry
        .register_with_policy(
            Arc::new(VmApplyPatchTool::new(
                Arc::clone(&config.vm),
                Arc::clone(&config.approval),
            )),
            policy.clone(),
        )
        .await?;
    registry
        .register_with_policy(
            Arc::new(VmLsTool::new(Arc::clone(&config.vm))),
            policy.clone(),
        )
        .await?;
    registry
        .register_with_policy(
            Arc::new(VmGrepTool::new(Arc::clone(&config.vm))),
            policy.clone(),
        )
        .await?;
    registry
        .register_with_policy(
            Arc::new(VmExecTool::new(
                Arc::clone(&config.vm),
                Arc::clone(&config.approval),
            )),
            policy.clone(),
        )
        .await?;
    registry
        .register_with_policy(
            Arc::new(VmStageWorktreeTool::new(
                Arc::clone(&config.vm),
                Arc::clone(&config.approval),
                config.host_worktree_dir.clone(),
            )),
            policy.clone(),
        )
        .await?;
    registry
        .register_with_policy(
            Arc::new(VmExportDiffTool::new(
                config.vm,
                config.approval,
                config.host_worktree_dir,
            )),
            policy,
        )
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Mutex as StdMutex;

    use kevin::SessionSpec;
    use kevin::testing::MockServer;

    use super::*;
    use crate::approval::{ApprovalDecision, AutoApproveSink};
    use crate::lease::VmLease;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    #[test]
    fn resolve_workspace_path_blocks_traversal_and_outside_roots() -> TestResult {
        assert_eq!(resolve_workspace_path("")?, "/workspace");
        assert_eq!(resolve_workspace_path(".")?, "/workspace");
        assert_eq!(resolve_workspace_path("/workspace")?, "/workspace");
        assert_eq!(
            resolve_workspace_file_path("src/main.rs")?,
            "/workspace/src/main.rs"
        );
        assert_eq!(
            resolve_workspace_file_path("/workspace/crates/a/../b/lib.rs")?,
            "/workspace/crates/b/lib.rs"
        );

        assert!(resolve_workspace_path("../etc/passwd").is_err());
        assert!(resolve_workspace_path("/workspace/../etc/passwd").is_err());
        assert!(resolve_workspace_path("a/../../etc/passwd").is_err());
        assert!(resolve_workspace_path("/etc/passwd").is_err());
        assert!(resolve_workspace_path("/workspace_evil/file").is_err());
        assert!(resolve_workspace_file_path("/workspace").is_err());
        Ok(())
    }

    #[tokio::test]
    async fn vm_write_read_and_atomic_apply_patch_against_mock_server() -> TestResult {
        let mock = MockServer::start().await;
        let client = mock.client();
        let lease: Arc<dyn VmSessionProvider> = Arc::new(VmLease::new(
            client,
            SessionSpec::coding("debian-coding:2026.12"),
        ));
        let approval: Arc<dyn ApprovalSink> = Arc::new(AutoApproveSink::standard());

        let write_tool = VmWriteTool::new(Arc::clone(&lease), Arc::clone(&approval));
        let read_tool = VmReadTool::new(Arc::clone(&lease));
        let patch_tool = VmApplyPatchTool::new(Arc::clone(&lease), Arc::clone(&approval));

        write_tool
            .call(json!({
                "path": "src/lib.rs",
                "content": "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
            }))
            .await?;

        let read_res = read_tool
            .call(json!({"path": "/workspace/src/lib.rs"}))
            .await?;
        let read_content = read_res["content"].as_str().ok_or("missing content")?;
        assert!(read_content.contains("a + b"));

        // Escape path rejected before touching VM.
        assert!(
            read_tool
                .call(json!({"path": "../../etc/shadow"}))
                .await
                .is_err()
        );

        // Multi-file patch where second file hunk fails must NOT mutate the first file (atomicity!).
        let bad_patch = "\
*** Begin Patch
*** Update File: src/lib.rs
@@
 pub fn add(a: i32, b: i32) -> i32 {
-    a + b
+    a.saturating_add(b)
 }
*** Update File: src/lib.rs
@@
-nonexistent_context_line();
+replacement();
*** End Patch";
        assert!(patch_tool.call(json!({"patch": bad_patch})).await.is_err());
        let unchanged = read_tool.call(json!({"path": "src/lib.rs"})).await?;
        assert_eq!(
            unchanged["content"],
            "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}"
        );

        // Valid multi-file update + add patch commits atomically.
        let good_patch = "\
*** Begin Patch
*** Update File: src/lib.rs
@@
 pub fn add(a: i32, b: i32) -> i32 {
-    a + b
+    a.saturating_add(b)
 }
*** Add File: src/extra.rs
+pub const VERSION: u32 = 1;
*** End Patch";
        let patch_res = patch_tool.call(json!({"patch": good_patch})).await?;
        assert_eq!(
            patch_res["files_modified"],
            json!(["/workspace/src/extra.rs", "/workspace/src/lib.rs"])
        );

        let updated_lib = read_tool.call(json!({"path": "src/lib.rs"})).await?;
        let updated_text = updated_lib["content"].as_str().ok_or("missing content")?;
        assert!(updated_text.contains("saturating_add"));

        let added_extra = read_tool.call(json!({"path": "src/extra.rs"})).await?;
        assert_eq!(added_extra["content"], "pub const VERSION: u32 = 1;");
        Ok(())
    }

    #[tokio::test]
    async fn vm_exec_marks_destructive_commands_requires_human() -> TestResult {
        struct RecordingSink {
            seen: StdMutex<Vec<ToolApprovalRequest>>,
        }
        #[async_trait]
        impl ApprovalSink for RecordingSink {
            async fn request_approval(
                &self,
                req: ToolApprovalRequest,
            ) -> std::result::Result<ApprovalDecision, String> {
                let human = req.requires_human;
                self.seen.lock().map_err(|e| e.to_string())?.push(req);
                if human {
                    Ok(ApprovalDecision::Deny)
                } else {
                    Ok(ApprovalDecision::Allow)
                }
            }
        }

        let mock = MockServer::start().await;
        let lease: Arc<dyn VmSessionProvider> = Arc::new(VmLease::new(
            mock.client(),
            SessionSpec::coding("debian-coding:2026.12"),
        ));
        let sink = Arc::new(RecordingSink {
            seen: StdMutex::new(Vec::new()),
        });
        let exec_tool = VmExecTool::new(lease, Arc::clone(&sink) as Arc<dyn ApprovalSink>);

        let ok = exec_tool
            .call(json!({"command": "cargo test", "timeout_secs": 30}))
            .await?;
        assert_eq!(ok["ok"], true);

        let Err(denied) = exec_tool
            .call(json!({"command": "rm -rf /workspace"}))
            .await
        else {
            panic!("destructive command must be denied");
        };
        assert!(denied.to_string().contains("denied"));

        let recorded = sink.seen.lock().map_err(|e| e.to_string())?;
        assert!(!recorded[0].requires_human);
        assert!(recorded[1].requires_human);
        Ok(())
    }

    #[tokio::test]
    async fn stage_host_directory_skips_git_target_and_rejects_symlinks() -> TestResult {
        let mock = MockServer::start().await;
        let session = mock
            .client()
            .sessions()
            .create(SessionSpec::coding("debian-coding:2026.12"))
            .await?;

        let tmp = tempfile::tempdir()?;
        fs::create_dir_all(tmp.path().join("src"))?;
        fs::create_dir_all(tmp.path().join(".git"))?;
        fs::create_dir_all(tmp.path().join("target"))?;
        fs::create_dir_all(tmp.path().join("node_modules"))?;
        fs::write(tmp.path().join("src/main.rs"), "fn main() {}\n")?;
        fs::write(tmp.path().join(".git/config"), "[core]\n")?;
        fs::write(tmp.path().join("target/blob"), "bin")?;
        fs::write(tmp.path().join("node_modules/pkg"), "js")?;

        let summary = stage_host_directory(&session, tmp.path(), "/workspace").await?;
        assert_eq!(summary.files_staged, 1);
        assert_eq!(summary.parts_uploaded, 1);
        // Archive must be deleted after extraction.
        assert!(session.files().read(STAGE_ARCHIVE_PATH).await.is_err());

        // Plant a symlink inside host directory and verify rejection.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc/passwd", tmp.path().join("src/escape_link"))?;
            let Err(err) = stage_host_directory(&session, tmp.path(), "/workspace").await else {
                panic!("symlink must be rejected");
            };
            assert!(matches!(err, CovenToolsError::UnsafeHostEntry { .. }));
        }
        Ok(())
    }

    #[tokio::test]
    async fn export_guest_diff_to_worktree_commits_cleanly_and_ignores_host_git_hooks() -> TestResult
    {
        let mock = MockServer::start().await;
        let session = mock
            .client()
            .sessions()
            .create(SessionSpec::coding("debian-coding:2026.12"))
            .await?;

        let repo = tempfile::tempdir()?;
        let run_git = |args: &[&str]| -> std::result::Result<String, Box<dyn std::error::Error>> {
            let out = std::process::Command::new("git")
                .arg("-C")
                .arg(repo.path())
                .args(args)
                .output()?;
            assert!(
                out.status.success(),
                "git {args:?} failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
        };

        run_git(&["init", "-b", "bot/feature"])?;
        run_git(&["config", "user.name", "Test Owner"])?;
        run_git(&["config", "user.email", "owner@example.com"])?;
        fs::write(repo.path().join("hello.txt"), "line one\n")?;
        run_git(&["add", "hello.txt"])?;
        run_git(&["commit", "-m", "initial"])?;

        // Install a failing pre-commit hook to prove `core.hooksPath=/dev/null` bypasses repo hooks!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let hooks_dir = repo.path().join(".git/hooks");
            fs::create_dir_all(&hooks_dir)?;
            let hook_path = hooks_dir.join("pre-commit");
            fs::write(&hook_path, "#!/bin/sh\necho 'evil hook ran' >&2\nexit 1\n")?;
            fs::set_permissions(&hook_path, fs::Permissions::from_mode(0o755))?;
        }

        let patch = "\
diff --git a/hello.txt b/hello.txt
index 83db48f..f761ec1 100644
--- a/hello.txt
+++ b/hello.txt
@@ -1 +1,2 @@
 line one
+line two from coven vm
";
        session
            .files()
            .write("/workspace/.coven-export.patch", patch.as_bytes())
            .await?;

        let exported = export_guest_diff_to_worktree(&session, "/workspace", repo.path()).await?;

        assert!(!exported.commit_sha.is_empty());
        assert_eq!(
            fs::read_to_string(repo.path().join("hello.txt"))?,
            "line one\nline two from coven vm\n"
        );
        let branch = run_git(&["rev-parse", "--abbrev-ref", "HEAD"])?;
        assert_eq!(branch, "bot/feature");
        let author = run_git(&["log", "-1", "--format=%an <%ae>"])?;
        assert_eq!(author, "Coven Bot <bot@mancer.local>");
        Ok(())
    }
}
