//! `jig` `AgentSpec`, `StaticDriver` lanes, and `WorkflowRegistry` definitions for Coven bots.
//!
//! Zero phrase-list routing (`0-c-no-phrase-routing.mdc`): `BotSpec.vm_mode` selects the static
//! `AgentSpec` and allowed `StaticDriver` lanes (`answer` + `code_vm` for `Coding`;
//! `answer` + `browser_dom` + `desktop_pixel` for `Browser`; all four for `Hybrid`).

// std
use std::sync::Arc;

// external crates
use charlotte::host::{CredentialScope, ready_prompt};
use jig::control::WorkflowSpec;
use jig::{
    AgentSpec, Budget, CoordinationSource, DoneCheck, EngineDriver, RoundBudget, StaticDriver,
    TaskType, ToolPolicy, ToolSet, WorkflowRegistry,
};
use lockbox::Lockbox;

// local crate
use crate::spec::{BotSpec, VmMode};

/// Lane ID for tool-free direct conversational replies.
pub const ANSWER_LANE_ID: &str = "answer";

/// Lane ID for `/workspace` coding microVM execution.
pub const CODE_VM_LANE_ID: &str = "code_vm";

/// Lane ID for Charlotte CDP browser DOM search/fetch/crawl.
pub const BROWSER_DOM_LANE_ID: &str = "browser_dom";

/// Lane ID for desktop X11 pixel actions and interactive live-view takeover.
pub const DESKTOP_PIXEL_LANE_ID: &str = "desktop_pixel";

const CODING_ATTENDED_TOOLS: &[&str] = &[
    "vm_read",
    "vm_write",
    "vm_apply_patch",
    "vm_ls",
    "vm_grep",
    "vm_exec",
    "vm_stage_worktree",
    "vm_export_diff",
    "bot_sleep",
    "ask_user",
];

const CODING_UNATTENDED_TOOLS: &[&str] = &[
    "vm_read",
    "vm_write",
    "vm_apply_patch",
    "vm_ls",
    "vm_grep",
    "vm_exec",
    "vm_stage_worktree",
    "vm_export_diff",
    "bot_sleep",
];

const BROWSER_ATTENDED_TOOLS: &[&str] = &[
    "web_search",
    "fetch",
    "agentic_crawl",
    "computer_action",
    "request_human_takeover",
    "bot_sleep",
    "ask_user",
];

const BROWSER_UNATTENDED_TOOLS: &[&str] = &[
    "web_search",
    "fetch",
    "agentic_crawl",
    "computer_action",
    "bot_sleep",
];

const HYBRID_ATTENDED_TOOLS: &[&str] = &[
    "vm_read",
    "vm_write",
    "vm_apply_patch",
    "vm_ls",
    "vm_grep",
    "vm_exec",
    "vm_stage_worktree",
    "vm_export_diff",
    "web_search",
    "fetch",
    "agentic_crawl",
    "computer_action",
    "request_human_takeover",
    "bot_sleep",
    "ask_user",
];

const HYBRID_UNATTENDED_TOOLS: &[&str] = &[
    "vm_read",
    "vm_write",
    "vm_apply_patch",
    "vm_ls",
    "vm_grep",
    "vm_exec",
    "vm_stage_worktree",
    "vm_export_diff",
    "web_search",
    "fetch",
    "agentic_crawl",
    "computer_action",
    "bot_sleep",
];

const BROWSER_DOM_LANE_ALLOWLIST: &[&str] = &[
    "web_search",
    "fetch",
    "agentic_crawl",
    "bot_sleep",
    "ask_user",
];

const DESKTOP_PIXEL_LANE_ALLOWLIST: &[&str] = &[
    "computer_action",
    "request_human_takeover",
    "bot_sleep",
    "ask_user",
];

const CODING_DRIVERS: &[&str] = &[CODE_VM_LANE_ID, ANSWER_LANE_ID];
const BROWSER_DRIVERS: &[&str] = &[DESKTOP_PIXEL_LANE_ID, BROWSER_DOM_LANE_ID, ANSWER_LANE_ID];
const HYBRID_DRIVERS: &[&str] = &[
    CODE_VM_LANE_ID,
    BROWSER_DOM_LANE_ID,
    DESKTOP_PIXEL_LANE_ID,
    ANSWER_LANE_ID,
];

/// Static `jig` [`AgentSpec`] for [`VmMode::Coding`] bots.
pub static CODING_AGENT_SPEC: AgentSpec = AgentSpec {
    id: "coven-coding",
    prompt: "You are an autonomous Coven coding bot operating inside an isolated Linux microVM rooted at /workspace. Prefer reading and inspecting before editing, verify changes with vm_exec, and use bot_sleep when waiting on future checks.",
    instructions: "",
    tools: ToolPolicy {
        single_attended: ToolSet::Only(CODING_ATTENDED_TOOLS),
        single_unattended: ToolSet::Only(CODING_UNATTENDED_TOOLS),
        orchestrate_attended: ToolSet::Only(CODING_ATTENDED_TOOLS),
        orchestrate_unattended: ToolSet::Only(CODING_UNATTENDED_TOOLS),
    },
    max_tool_rounds: RoundBudget::Server,
    coordination: CoordinationSource::Single,
    drivers: CODING_DRIVERS,
    worktree: true,
    done_check: DoneCheck::None,
    children: &[],
    swarm: false,
    primary: true,
    awaits_verify: false,
    tools_error: "requested tool is unavailable in VmMode::Coding",
};

/// Static `jig` [`AgentSpec`] for [`VmMode::Browser`] bots.
pub static BROWSER_AGENT_SPEC: AgentSpec = AgentSpec {
    id: "coven-browser",
    prompt: "You are an autonomous Coven browser and desktop bot operating an isolated graphical Linux microVM. Prefer web_search, fetch, and agentic_crawl for structured web reading, computer_action for graphical desktop interaction, and request_human_takeover when human authentication or 2FA is required.",
    instructions: "",
    tools: ToolPolicy {
        single_attended: ToolSet::Only(BROWSER_ATTENDED_TOOLS),
        single_unattended: ToolSet::Only(BROWSER_UNATTENDED_TOOLS),
        orchestrate_attended: ToolSet::Only(BROWSER_ATTENDED_TOOLS),
        orchestrate_unattended: ToolSet::Only(BROWSER_UNATTENDED_TOOLS),
    },
    max_tool_rounds: RoundBudget::Server,
    coordination: CoordinationSource::Single,
    drivers: BROWSER_DRIVERS,
    worktree: false,
    done_check: DoneCheck::None,
    children: &[],
    swarm: false,
    primary: true,
    awaits_verify: false,
    tools_error: "requested tool is unavailable in VmMode::Browser",
};

/// Static `jig` [`AgentSpec`] for [`VmMode::Hybrid`] bots.
pub static HYBRID_AGENT_SPEC: AgentSpec = AgentSpec {
    id: "coven-hybrid",
    prompt: "You are an autonomous Coven workstation bot operating an isolated Linux microVM with both /workspace coding tools and a graphical Chromium desktop. Choose the cleanest tool surface for each step, never expose secrets in plain text, and use bot_sleep when scheduling follow-ups.",
    instructions: "",
    tools: ToolPolicy {
        single_attended: ToolSet::Only(HYBRID_ATTENDED_TOOLS),
        single_unattended: ToolSet::Only(HYBRID_UNATTENDED_TOOLS),
        orchestrate_attended: ToolSet::Only(HYBRID_ATTENDED_TOOLS),
        orchestrate_unattended: ToolSet::Only(HYBRID_UNATTENDED_TOOLS),
    },
    max_tool_rounds: RoundBudget::Server,
    coordination: CoordinationSource::Single,
    drivers: HYBRID_DRIVERS,
    worktree: true,
    done_check: DoneCheck::None,
    children: &[],
    swarm: false,
    primary: true,
    awaits_verify: false,
    tools_error: "requested tool is unavailable in VmMode::Hybrid",
};

/// Returns the static [`AgentSpec`] corresponding to `mode`.
#[must_use]
pub const fn agent_spec_for_mode(mode: VmMode) -> &'static AgentSpec {
    match mode {
        VmMode::Coding => &CODING_AGENT_SPEC,
        VmMode::Browser => &BROWSER_AGENT_SPEC,
        VmMode::Hybrid => &HYBRID_AGENT_SPEC,
    }
}

/// Builds the full multi-lane [`StaticDriver`] table (`code_vm`, `browser_dom`, `desktop_pixel`, `answer`)
/// so `jig` narrows to `AgentSpec::drivers` and invokes its chooser when `drivers.len() > 1`.
#[must_use]
pub fn build_multi_lane_drivers(max_rounds: u32) -> Vec<Arc<dyn EngineDriver>> {
    vec![
        Arc::new(StaticDriver {
            id: CODE_VM_LANE_ID,
            chooser_line: "Inspect, edit, build, test, or stage/export code inside the /workspace Linux VM.",
            budget: Budget::code(),
            task: Some(TaskType::Code),
            allowlist: CODING_ATTENDED_TOOLS,
            prompt: "",
            rounds: Some(max_rounds),
            deny_tools: false,
        }),
        Arc::new(StaticDriver {
            id: BROWSER_DOM_LANE_ID,
            chooser_line: "Search the web, fetch pages, or run DOM-level agentic_crawl in Chromium.",
            budget: Budget::research(),
            task: Some(TaskType::Research),
            allowlist: BROWSER_DOM_LANE_ALLOWLIST,
            prompt: "",
            rounds: Some(max_rounds),
            deny_tools: false,
        }),
        Arc::new(StaticDriver {
            id: DESKTOP_PIXEL_LANE_ID,
            chooser_line: "Drive the graphical X11 desktop with mouse/keyboard screenshots or request human takeover.",
            budget: Budget::tool_loop(),
            task: None,
            allowlist: DESKTOP_PIXEL_LANE_ALLOWLIST,
            prompt: "",
            rounds: Some(max_rounds),
            deny_tools: false,
        }),
        Arc::new(StaticDriver {
            id: ANSWER_LANE_ID,
            chooser_line: "Reply directly in conversation when no VM, browser, or autonomy tool is needed.",
            budget: Budget::answer(),
            task: Some(TaskType::Chat),
            allowlist: &[],
            prompt: "",
            rounds: Some(1),
            deny_tools: true,
        }),
    ]
}

/// Builds a single unified tool [`StaticDriver`] for `mode` so `jig` uses `sole_decision`
/// when 1 tool driver is configured (for example when System One chooser credentials are absent).
#[must_use]
pub fn build_sole_tool_driver(mode: VmMode, max_rounds: u32) -> Vec<Arc<dyn EngineDriver>> {
    let primary_id = match mode {
        VmMode::Coding | VmMode::Hybrid => CODE_VM_LANE_ID,
        VmMode::Browser => DESKTOP_PIXEL_LANE_ID,
    };
    vec![Arc::new(StaticDriver {
        id: primary_id,
        chooser_line: "Execute tools permitted by this bot's microVM mode.",
        budget: Budget::code(),
        task: None,
        allowlist: &[],
        prompt: "",
        rounds: Some(max_rounds),
        deny_tools: false,
    })]
}

/// Builds the [`WorkflowRegistry`] mapping structured `coven/*` workflow IDs to Coven lane IDs
/// for `jig`'s `SystemOne` chooser.
#[must_use]
pub fn build_coven_workflows(max_rounds: u32) -> WorkflowRegistry {
    let rounds = max_rounds.max(1);
    let mut registry = WorkflowRegistry::with_chat(rounds);

    for (id, description, lane, task_type, max_r) in [
        (
            "coven/code-vm",
            "Read, write, patch, search, or run commands inside the coding microVM /workspace.",
            CODE_VM_LANE_ID,
            TaskType::Code,
            rounds,
        ),
        (
            "coven/browser-dom",
            "Search public web results, fetch Markdown pages, or run DOM agentic_crawl.",
            BROWSER_DOM_LANE_ID,
            TaskType::Research,
            rounds,
        ),
        (
            "coven/desktop-pixel",
            "Control the graphical X11 desktop via screenshots, clicks, typing, or human takeover.",
            DESKTOP_PIXEL_LANE_ID,
            TaskType::Chat,
            rounds,
        ),
        (
            "coven/answer",
            "Answer directly from conversation context without invoking tools.",
            ANSWER_LANE_ID,
            TaskType::Chat,
            1,
        ),
    ] {
        let _ = registry.register(WorkflowSpec {
            id: id.to_owned(),
            description: description.to_owned(),
            lane: lane.to_owned(),
            tools: Vec::new(),
            task_type,
            verifier_id: jig::control::UNCHECKED_ID.to_owned(),
            criteria: "the reply addresses the user request".to_owned(),
            prompt: String::new(),
            max_rounds: max_r,
            outline: Vec::new(),
        });
    }

    registry
}

/// Assembles per-turn volatile prompt blocks for `spec` (custom bot prompt, Charlotte credential
/// profile guide when `Browser`/`Hybrid`, and optional `porque` memory context).
#[must_use]
pub fn build_volatile_blocks(
    spec: &BotSpec,
    lockbox: Option<&Lockbox>,
    porque_dynamic_md: Option<&str>,
    unattended: bool,
) -> Vec<String> {
    let mut blocks = Vec::new();
    if !spec.system_prompt.trim().is_empty() {
        blocks.push(spec.system_prompt.trim().to_owned());
    }
    if spec.vm_mode.supports_browser_desktop() {
        let scope = CredentialScope::from_aliases(&spec.credential_aliases);
        blocks.push(ready_prompt(lockbox, &scope));
    }
    if unattended {
        blocks.push(
            "## Unattended wake turn\nYou were woken automatically by your scheduled wake timer. No human is actively watching unless notified; do not call ask_user or request_human_takeover. Complete your check and call bot_sleep again if another follow-up is needed."
                .to_owned(),
        );
    }
    if let Some(mem_md) = porque_dynamic_md.map(str::trim).filter(|s| !s.is_empty()) {
        blocks.push(mem_md.to_owned());
    }
    blocks
}
