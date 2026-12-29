//! `jig` `AgentSpec`, `StaticDriver` lanes, and `WorkflowRegistry` definitions for Coven bots.
//!
//! Zero phrase-list routing (`0-c-no-phrase-routing.mdc`): `BotSpec.vm_mode` selects the static
//! `AgentSpec` and allowed `StaticDriver` lanes (`answer` + `code_vm` for `Coding`;
//! `answer` + `browser_dom` + `desktop_pixel` for `Browser`; all four for `Hybrid`).

// std
use std::sync::Arc;

// external crates
use charlotte::host::CredentialScope;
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
    "agentic_crawl",
    "request_human_takeover",
    "bot_sleep",
    "ask_user",
];

const BROWSER_UNATTENDED_TOOLS: &[&str] = &["web_search", "agentic_crawl", "bot_sleep"];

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
    "agentic_crawl",
    "computer_action",
    "bot_sleep",
];

const BROWSER_DOM_LANE_ALLOWLIST: &[&str] = &[
    "web_search",
    "agentic_crawl",
    "request_human_takeover",
    "bot_sleep",
    "ask_user",
];

const DESKTOP_PIXEL_LANE_ALLOWLIST: &[&str] = &[
    "computer_action",
    "request_human_takeover",
    "bot_sleep",
    "ask_user",
];

const CODING_DRIVERS: &[&str] = &[CODE_VM_LANE_ID];
const BROWSER_DRIVERS: &[&str] = &[BROWSER_DOM_LANE_ID];
const HYBRID_DRIVERS: &[&str] = &[CODE_VM_LANE_ID, BROWSER_DOM_LANE_ID, DESKTOP_PIXEL_LANE_ID];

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
    prompt: "You are an autonomous Coven browser bot operating an isolated microVM Chromium browser. When the user specifies a site, domain, or URL, skip web_search and call agentic_crawl directly; use web_search only when you need to discover an unknown URL. Always use agentic_crawl to view, read, click, type, scroll, and walk web pages inside the VM Chromium browser. Use request_human_takeover when human authentication or 2FA is required.",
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
    prompt: "You are an autonomous Coven workstation bot operating an isolated Linux microVM with /workspace coding tools, a VM Chromium browser, and a graphical X11 desktop. When the user specifies a site, domain, or URL, skip web_search and call agentic_crawl directly; use web_search only when you need to discover an unknown URL. Always use agentic_crawl to view and walk web pages inside the VM Chromium browser, use computer_action only for non-browser graphical desktop apps, never expose secrets in plain text, and use bot_sleep when scheduling follow-ups.",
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

/// Builds the multi-lane [`StaticDriver`] table (`code_vm`, `browser_dom`, `desktop_pixel`)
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
            chooser_line: "Discover URLs with web_search and always view, read, click, or walk web pages inside the VM Chromium browser with agentic_crawl.",
            budget: Budget::research(),
            task: Some(TaskType::Research),
            allowlist: BROWSER_DOM_LANE_ALLOWLIST,
            prompt: "",
            rounds: Some(max_rounds),
            deny_tools: false,
        }),
        Arc::new(StaticDriver {
            id: DESKTOP_PIXEL_LANE_ID,
            chooser_line: "Drive non-browser graphical X11 desktop apps with mouse/keyboard screenshots or request human takeover (never for web browsing).",
            budget: Budget::tool_loop(),
            task: None,
            allowlist: DESKTOP_PIXEL_LANE_ALLOWLIST,
            prompt: "",
            rounds: Some(max_rounds),
            deny_tools: false,
        }),
    ]
}

/// Builds a single unified tool [`StaticDriver`] for `mode` so `jig` uses `sole_decision`
/// when 1 tool driver is configured (for example when System One chooser credentials are absent).
#[must_use]
pub fn build_sole_tool_driver(mode: VmMode, max_rounds: u32) -> Vec<Arc<dyn EngineDriver>> {
    let (primary_id, budget) = match mode {
        VmMode::Coding | VmMode::Hybrid => (CODE_VM_LANE_ID, Budget::code()),
        VmMode::Browser => (BROWSER_DOM_LANE_ID, Budget::research()),
    };
    vec![Arc::new(StaticDriver {
        id: primary_id,
        chooser_line: "Execute tools permitted by this bot's microVM mode.",
        budget,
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
            "Discover URLs with web_search and always view, read, click, or walk web pages inside the VM Chromium browser with agentic_crawl.",
            BROWSER_DOM_LANE_ID,
            TaskType::Research,
            rounds,
        ),
        (
            "coven/desktop-pixel",
            "Control non-browser graphical X11 desktop apps via screenshots, clicks, typing, or human takeover.",
            DESKTOP_PIXEL_LANE_ID,
            TaskType::Chat,
            rounds,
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

/// Assembles the stable prompt blocks for `spec` (custom bot prompt and the Charlotte credential
/// profile guide when `Browser`/`Hybrid`).
#[must_use]
pub fn build_stable_blocks(spec: &BotSpec, lockbox: Option<&Lockbox>) -> Vec<String> {
    let mut blocks = Vec::new();
    if !spec.system_prompt.trim().is_empty() {
        blocks.push(format!("## Bot role\n{}", spec.system_prompt.trim()));
    }
    if spec.vm_mode.supports_browser_desktop() {
        let scope = CredentialScope::from_aliases(&spec.credential_aliases);
        blocks.push(build_vm_browser_prompt(
            lockbox,
            &scope,
            spec.vm_mode == VmMode::Hybrid,
        ));
    }
    blocks
}

/// Assembles per-turn volatile prompt blocks (the unattended wake note and optional `porque`
/// memory context).
#[must_use]
pub fn build_volatile_blocks(porque_dynamic_md: Option<&str>, unattended: bool) -> Vec<String> {
    let mut blocks = Vec::new();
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

const VM_BROWSER_PROMPT: &str = "\
## VM browser tools
- All web browsing runs inside your isolated microVM Chromium browser.
- When the user specifies a site, domain, or URL (for example `youtube.com`), skip `web_search` and call `agentic_crawl` directly with that site's URL as `seed_url`.
- Use `web_search` only when you do not know which site or URL to open and need to discover candidate URLs. Call `web_search` one query at a time and inspect the results.
- Always use `agentic_crawl` to view, read, click, type, scroll, and walk web pages inside the VM Chromium browser. Do NOT answer live, dynamic, or page-specific questions from `web_search` snippets alone, and do NOT repeat `web_search` instead of opening a page with `agentic_crawl`.
- Do not pass a search-engine results page as the `agentic_crawl` `seed_url`.
- Do not put secrets in a search query, URL, goal, or extraction schema.
- Put non-secret form values in `agentic_crawl.inputs`, and use a listed `credential` profile alias for passwords or other secrets.";

const VM_DESKTOP_PROMPT_LINE: &str = "\n- Use `computer_action` only for non-browser graphical X11 desktop apps (never for web browsing); scroll in small steps (2 to 4 wheel notches or ~300 px) and inspect the returned screenshot before deciding the next action.";

fn build_vm_browser_prompt(
    lockbox: Option<&Lockbox>,
    scope: &CredentialScope,
    include_desktop_pixel: bool,
) -> String {
    let mut prompt = VM_BROWSER_PROMPT.to_owned();
    if include_desktop_pixel {
        prompt.push_str(VM_DESKTOP_PROMPT_LINE);
    }
    let Some(lockbox) = lockbox else {
        return prompt;
    };
    let aliases: Vec<_> = lockbox
        .aliases()
        .into_iter()
        .filter(|summary| !summary.origins.is_empty() && scope.allows(summary.alias.as_str()))
        .collect();
    if aliases.is_empty() {
        return prompt;
    }
    prompt.push_str("\n- Available credential profiles:");
    for summary in aliases {
        prompt.push_str("\n  - `");
        prompt.push_str(summary.alias.as_str());
        prompt.push_str("`: ");
        for (index, origin) in summary.origins.iter().enumerate() {
            if index > 0 {
                prompt.push_str(", ");
            }
            prompt.push_str(origin.as_str());
        }
    }
    prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_mode_enforces_crawl_only_and_excludes_fetch_and_pixel() {
        assert!(!BROWSER_ATTENDED_TOOLS.contains(&"fetch"));
        assert!(!BROWSER_ATTENDED_TOOLS.contains(&"computer_action"));
        assert!(BROWSER_ATTENDED_TOOLS.contains(&"web_search"));
        assert!(BROWSER_ATTENDED_TOOLS.contains(&"agentic_crawl"));
        assert!(BROWSER_ATTENDED_TOOLS.contains(&"request_human_takeover"));
        assert!(!BROWSER_UNATTENDED_TOOLS.contains(&"fetch"));
        assert!(!BROWSER_UNATTENDED_TOOLS.contains(&"computer_action"));
        assert!(!HYBRID_ATTENDED_TOOLS.contains(&"fetch"));
        assert!(!HYBRID_UNATTENDED_TOOLS.contains(&"fetch"));
        assert!(!BROWSER_DOM_LANE_ALLOWLIST.contains(&"fetch"));
        assert!(BROWSER_DOM_LANE_ALLOWLIST.contains(&"web_search"));
        assert!(BROWSER_DOM_LANE_ALLOWLIST.contains(&"agentic_crawl"));
        assert!(BROWSER_DOM_LANE_ALLOWLIST.contains(&"request_human_takeover"));
        assert!(!BROWSER_DOM_LANE_ALLOWLIST.contains(&"computer_action"));
        assert!(DESKTOP_PIXEL_LANE_ALLOWLIST.contains(&"computer_action"));
        assert!(!DESKTOP_PIXEL_LANE_ALLOWLIST.contains(&"web_search"));
        assert_eq!(BROWSER_DRIVERS, &[BROWSER_DOM_LANE_ID]);
        assert_eq!(CODING_DRIVERS, &[CODE_VM_LANE_ID]);
        assert!(!HYBRID_DRIVERS.contains(&ANSWER_LANE_ID));
    }

    #[test]
    fn vm_browser_prompt_omits_fetch_and_separates_hybrid_desktop_guidance() {
        let browser_prompt = build_vm_browser_prompt(None, &CredentialScope::none(), false);
        assert!(!browser_prompt.contains("`fetch`"));
        assert!(browser_prompt.contains("`web_search`"));
        assert!(browser_prompt.contains("`agentic_crawl`"));
        assert!(browser_prompt.contains("skip `web_search`"));
        assert!(!browser_prompt.contains("`computer_action`"));

        let hybrid_prompt = build_vm_browser_prompt(None, &CredentialScope::none(), true);
        assert!(!hybrid_prompt.contains("`fetch`"));
        assert!(hybrid_prompt.contains("`web_search`"));
        assert!(hybrid_prompt.contains("`agentic_crawl`"));
        assert!(hybrid_prompt.contains("`computer_action`"));
    }
}
