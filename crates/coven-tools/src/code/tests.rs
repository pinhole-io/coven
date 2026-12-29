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
async fn export_guest_diff_to_worktree_commits_cleanly_and_ignores_host_git_hooks() -> TestResult {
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
