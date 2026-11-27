//! MicroVM coding, browser DOM, desktop pixel, takeover, and autonomy tools for Coven bots.

#![warn(missing_docs)]

pub mod approval;
pub mod autonomy;
pub mod browser;
pub mod code;
pub mod desktop;
pub mod error;
pub mod lease;

pub use approval::{
    ApprovalDecision, ApprovalSink, AutoApproveSink, BotHostCallbacks, TakeoverNotice,
    ToolApprovalRequest, UnattendedCallbacks, enforce_approval,
};
pub use autonomy::{
    ASK_USER_TOOL, AUTONOMY_TOOL_NAMES, AskUserTool, BOT_SLEEP_TOOL, BotSleepTool,
    MAX_SLEEP_DELAY_SECS, MIN_SLEEP_DELAY_SECS, SleepDirective, SleepSlot, register_autonomy_tools,
};
pub use browser::{
    BROWSER_DOM_TOOL_NAMES, BrowserToolsConfig, CharlotteApprovalAdapter, build_browser_dom_tools,
    register_browser_dom_tools,
};
pub use code::{
    CODING_TOOL_NAMES, CodingToolsConfig, ExportDiffSummary, GUEST_WORKSPACE_ROOT,
    MAX_EXEC_TIMEOUT_SECS, MAX_EXPORT_DIFF_BYTES, MAX_GREP_MATCHES, MAX_STAGE_PART_BYTES,
    MAX_VM_OUTPUT_BYTES, StageSummary, VM_APPLY_PATCH_TOOL, VM_EXEC_TOOL, VM_EXPORT_DIFF_TOOL,
    VM_GREP_TOOL, VM_LS_TOOL, VM_READ_TOOL, VM_STAGE_WORKTREE_TOOL, VM_WRITE_TOOL,
    VmApplyPatchTool, VmExecTool, VmExportDiffTool, VmGrepTool, VmLsTool, VmReadTool,
    VmStageWorktreeTool, VmWriteTool, export_guest_diff_to_worktree,
    export_guest_diff_to_worktree_with_message, is_destructive_vm_command, register_coding_tools,
    resolve_workspace_file_path, resolve_workspace_path, stage_host_directory, truncate_utf8_bytes,
};
pub use desktop::{
    COMPUTER_ACTION_TOOL, ComputerActionTool, DEFAULT_KEEP_LATEST_SCREENSHOTS, DESKTOP_TOOL_NAMES,
    PRIOR_SCREENSHOT_OMITTED, REQUEST_HUMAN_TAKEOVER_TOOL, RequestHumanTakeoverTool,
    STORAGE_SCREENSHOT_OMITTED, ScreenshotQueue, parse_computer_action_input,
    prune_inline_screenshots, register_desktop_tools, register_takeover_tool,
    scrub_transcript_images_for_storage,
};
pub use error::{CovenToolsError, Result, sanitize_error_message};
pub use lease::{VmLease, VmSessionProvider};
