//! Charlotte CDP browser DOM tools (`web_search`, `fetch`, `agentic_crawl`) gated by
//! [`ApprovalSink`] and scoped [`lockbox::Lockbox`] credentials.

// std
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

// external crates
use async_trait::async_trait;
use charlotte::host::{
    CredentialScope, GatedCharlotteTool, HostApproval, HostApprovalRequest, charlotte_retry_policy,
    resolve_scoped_credential,
};
use charlotte::{
    BrowserConfig, BrowserHandle, CharlotteTool, CharlotteToolLimits, CharlotteToolSet,
    ResolvedCredential, SearchConfig, ToolLlmContext, ToolRuntimeContext, charlotte_tool_specs,
};
use kevin::SessionId;
use lockbox::Lockbox;
use serde_json::Value;
use superglue::http::HttpClient;
use superglue::tools::{Tool, ToolContextPolicy, ToolInvokeError, ToolRegistry, ToolSpec};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

// local crate
use crate::approval::{ApprovalDecision, ApprovalSink, ToolApprovalRequest};
use crate::error::CovenToolsError;
use crate::lease::VmSessionProvider;

/// Registered VM-backed browser DOM tool names exposed on `Browser` and `Hybrid` bots.
///
/// Host-side `fetch` is intentionally excluded so all outbound web traffic stays inside the
/// isolated microVM Chromium browser and its per-VM `netns` egress boundary.
pub const BROWSER_DOM_TOOL_NAMES: &[&str] = &["web_search", "agentic_crawl"];

const COVEN_BROWSER_TOOLS: &[CharlotteTool] =
    &[CharlotteTool::WebSearch, CharlotteTool::AgenticCrawl];

/// Adapter bridging [`ApprovalSink`] to [`charlotte::host::HostApproval`].
pub struct CharlotteApprovalAdapter {
    sink: Arc<dyn ApprovalSink>,
}

impl CharlotteApprovalAdapter {
    /// Wraps `sink` in a [`HostApproval`] implementation.
    #[must_use]
    pub fn new(sink: Arc<dyn ApprovalSink>) -> Self {
        Self { sink }
    }
}

#[async_trait]
impl HostApproval for CharlotteApprovalAdapter {
    async fn approve(&self, request: HostApprovalRequest) -> Result<bool, String> {
        let requires_human = request.resource.starts_with("credential://");
        let title = request
            .detail
            .map_or_else(|| format!("Invoke {}", request.tool_name), str::to_owned);
        let decision = self
            .sink
            .request_approval(ToolApprovalRequest {
                tool_name: request.tool_name,
                resource: request.resource,
                title,
                command: None,
                path: None,
                input_json: request.audit_arguments.to_string(),
                requires_human,
            })
            .await?;
        Ok(matches!(
            decision,
            ApprovalDecision::Allow | ApprovalDecision::AllowAlways
        ))
    }
}

/// Configuration for registering Charlotte browser DOM tools onto a bot's [`ToolRegistry`].
#[derive(Clone)]
pub struct BrowserToolsConfig {
    /// Shared VM session provider for resolving `session.browser().cdp_ws_url()`.
    pub vm: Arc<dyn VmSessionProvider>,
    /// Shared HTTP client used by `fetch`, `web_search`, and `agentic_crawl`.
    pub http: HttpClient,
    /// Host approval sink gating all Charlotte tools.
    pub approval: Arc<dyn ApprovalSink>,
    /// Optional host Lockbox containing origin-bound credential profiles.
    pub lockbox: Option<Arc<Lockbox>>,
    /// Credential aliases assigned to this specific bot.
    pub credential_aliases: Vec<String>,
    /// Optional LLM context for `agentic_crawl` sidecar navigation.
    pub llm_context: Option<ToolLlmContext>,
    /// Active turn cancellation token.
    pub cancel: CancellationToken,
    /// Search configuration (defaults to `SearchConfig::default()`).
    pub search_config: SearchConfig,
    /// Bounded tool limits (defaults to `CharlotteToolLimits::default()`).
    pub limits: CharlotteToolLimits,
}

struct CovenCharlotteRuntime {
    lockbox: Option<Arc<Lockbox>>,
    scope: CredentialScope,
    llm_context: Option<ToolLlmContext>,
    cancel: CancellationToken,
}

impl ToolRuntimeContext for CovenCharlotteRuntime {
    fn llm_context(&self) -> Result<Option<ToolLlmContext>, ToolInvokeError> {
        Ok(self.llm_context.clone())
    }

    fn cancelled(&self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        let cancel = self.cancel.clone();
        Box::pin(async move {
            cancel.cancelled().await;
        })
    }

    fn resolve_credential<'a>(
        &'a self,
        alias: &'a str,
        seed_url: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<ResolvedCredential, ToolInvokeError>> + Send + 'a>>
    {
        Box::pin(async move {
            resolve_scoped_credential(self.lockbox.as_deref(), &self.scope, alias, seed_url).await
        })
    }
}

struct ConnectedCharlotte {
    session_id: SessionId,
    tool_set: Arc<CharlotteToolSet>,
}

struct LazyCharlotteConnection {
    vm: Arc<dyn VmSessionProvider>,
    http: HttpClient,
    browser_config: BrowserConfig,
    search_config: SearchConfig,
    limits: CharlotteToolLimits,
    runtime: Arc<dyn ToolRuntimeContext>,
    state: Mutex<Option<ConnectedCharlotte>>,
}

impl LazyCharlotteConnection {
    async fn resolve_tool(&self, id: CharlotteTool) -> Result<Arc<dyn Tool>, ToolInvokeError> {
        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let mut guard = self.state.lock().await;
        if let Some(existing) = guard.as_ref()
            && &existing.session_id == session.id()
            && let Some(found) = find_registered_tool(&existing.tool_set, id)
        {
            return Ok(found);
        }

        let _ = session
            .wait_for_browser_ready(Duration::from_secs(15))
            .await;
        let cdp_ws_url = session
            .browser()
            .cdp_ws_url()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let handle = BrowserHandle::connect_over_cdp(self.browser_config.clone(), &cdp_ws_url)
            .await
            .map_err(|err| {
                CovenToolsError::Browser(format!("CDP attachment failed: {err}")).into_tool_error()
            })?;

        let built = CharlotteToolSet::build_with_limits(
            handle,
            &self.browser_config,
            &self.search_config,
            &self.http,
            Some(Arc::clone(&self.runtime)),
            COVEN_BROWSER_TOOLS,
            self.limits.clone(),
        )?;
        let tool_set = Arc::new(built);
        let resolved =
            find_registered_tool(&tool_set, id).ok_or_else(|| ToolInvokeError::UnknownTool {
                name: id.name().to_owned(),
            })?;
        *guard = Some(ConnectedCharlotte {
            session_id: session.id().clone(),
            tool_set,
        });
        Ok(resolved)
    }
}

fn find_registered_tool(set: &CharlotteToolSet, id: CharlotteTool) -> Option<Arc<dyn Tool>> {
    set.tools()
        .into_iter()
        .find(|entry| entry.tool.spec().name == id.name())
        .map(|entry| entry.tool)
}

struct LazyCharlotteTool {
    id: CharlotteTool,
    spec: ToolSpec,
    conn: Arc<LazyCharlotteConnection>,
}

#[async_trait]
impl Tool for LazyCharlotteTool {
    fn spec(&self) -> ToolSpec {
        self.spec.clone()
    }

    fn context_policy(&self) -> ToolContextPolicy {
        ToolContextPolicy::OffloadWhenLarge
    }

    async fn call(&self, arguments: Value) -> Result<Value, ToolInvokeError> {
        let tool = self.conn.resolve_tool(self.id).await?;
        tool.call(arguments).await
    }
}

/// Builds gated VM-backed Charlotte DOM tools (`web_search`, `agentic_crawl`) that lazily attach
/// over CDP to the guest Chromium instance (`BrowserConfig::default().with_default_context(true)`).
pub fn build_browser_dom_tools(
    config: BrowserToolsConfig,
) -> Result<Vec<Arc<dyn Tool>>, ToolInvokeError> {
    let scope = CredentialScope::from_aliases(&config.credential_aliases);
    let specs = charlotte_tool_specs(COVEN_BROWSER_TOOLS, &config.limits)?;
    let mut browser_config = BrowserConfig::default().with_default_context(true);
    browser_config.web_search_cooldown = config.search_config.web_search_cooldown;

    let runtime: Arc<dyn ToolRuntimeContext> = Arc::new(CovenCharlotteRuntime {
        lockbox: config.lockbox.clone(),
        scope: scope.clone(),
        llm_context: config.llm_context,
        cancel: config.cancel,
    });

    let conn = Arc::new(LazyCharlotteConnection {
        vm: config.vm,
        http: config.http,
        browser_config,
        search_config: config.search_config,
        limits: config.limits,
        runtime,
        state: Mutex::new(None),
    });

    let approval_adapter: Arc<dyn HostApproval> =
        Arc::new(CharlotteApprovalAdapter::new(config.approval));

    let mut out = Vec::with_capacity(COVEN_BROWSER_TOOLS.len());
    for (tool_id, spec) in COVEN_BROWSER_TOOLS.iter().copied().zip(specs) {
        let lazy_inner: Arc<dyn Tool> = Arc::new(LazyCharlotteTool {
            id: tool_id,
            spec,
            conn: Arc::clone(&conn),
        });
        let gated = GatedCharlotteTool::new(
            lazy_inner,
            Arc::clone(&approval_adapter),
            config.lockbox.clone(),
            scope.clone(),
        )
        .into_arc();
        out.push(gated);
    }
    Ok(out)
}

/// Registers the gated VM-backed Charlotte DOM tools (`web_search`, `agentic_crawl`) onto `registry`.
pub async fn register_browser_dom_tools(
    registry: &ToolRegistry,
    config: BrowserToolsConfig,
) -> Result<(), ToolInvokeError> {
    let tools = build_browser_dom_tools(config)?;
    let retry_policy = charlotte_retry_policy();
    for tool in tools {
        registry
            .register_with_policy(tool, retry_policy.clone())
            .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use lockbox::{MemoryProvider, ProviderRegistry};
    use serde_json::json;

    use super::*;

    struct RecordingSink {
        decision: ApprovalDecision,
        requests: StdMutex<Vec<ToolApprovalRequest>>,
    }

    #[async_trait]
    impl ApprovalSink for RecordingSink {
        async fn request_approval(
            &self,
            req: ToolApprovalRequest,
        ) -> std::result::Result<ApprovalDecision, String> {
            let mut guard = self.requests.lock().map_err(|e| e.to_string())?;
            guard.push(req);
            Ok(self.decision)
        }
    }

    #[tokio::test]
    async fn credential_approval_sets_requires_human_and_enforces_scope()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "coven-browser-lockbox-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir)?;
        let path = dir.join("credentials.toml");
        fs::write(
            &path,
            r#"
[[profile]]
alias = "github"
provider = "onepassword"
origins = ["https://github.com"]
[profile.fields]
username = "gh-user"
password = "gh-pass"
"#,
        )?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        }
        let mem = MemoryProvider::new();
        mem.insert("gh-user", "octocat");
        mem.insert("gh-pass", "secret-token-val");
        let mut providers = ProviderRegistry::new();
        providers.register(Arc::new(mem))?;
        let lockbox = Arc::new(Lockbox::load(&path, providers)?);
        let scope = CredentialScope::from_aliases(["github"]);
        let prompt = charlotte::host::ready_prompt(Some(&lockbox), &scope);
        assert!(prompt.contains("github"));
        assert!(!prompt.contains("secret-token-val"));

        let sink = Arc::new(RecordingSink {
            decision: ApprovalDecision::Deny,
            requests: StdMutex::new(Vec::new()),
        });
        let adapter = CharlotteApprovalAdapter::new(Arc::clone(&sink) as Arc<dyn ApprovalSink>);
        let req = HostApprovalRequest::for_tool(
            "agentic_crawl",
            &json!({
                "seed_url": "https://github.com/login",
                "goal": "sign in",
                "credential": "github"
            }),
        );
        let approved = adapter.approve(req).await?;
        assert!(!approved);

        let recorded = sink.requests.lock().map_err(|e| e.to_string())?;
        assert_eq!(recorded.len(), 1);
        assert_eq!(
            recorded[0].resource,
            "credential://github/https://github.com"
        );
        assert!(recorded[0].requires_human);

        let _ = fs::remove_dir_all(dir);
        Ok(())
    }
}
