use super::*;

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
