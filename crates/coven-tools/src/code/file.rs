use super::types::{HunkLine, PatchHunk};
use super::*;

pub(super) fn walk_and_append_dir<W: Write>(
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
pub(super) fn deterministic_file_mode(meta: &std::fs::Metadata) -> u32 {
    use std::os::unix::fs::PermissionsExt;
    if meta.permissions().mode() & 0o111 != 0 {
        0o755
    } else {
        0o644
    }
}

#[cfg(not(unix))]
pub(super) fn deterministic_file_mode(_meta: &std::fs::Metadata) -> u32 {
    0o644
}

pub(super) fn is_file_directive(line: &str) -> bool {
    line.starts_with("*** Add File:")
        || line.starts_with("*** Delete File:")
        || line.starts_with("*** Update File:")
}

pub(super) fn apply_hunks_to_text(
    original: &str,
    path: &str,
    hunks: &[PatchHunk],
) -> Result<String> {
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

pub(super) fn find_subslice(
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
