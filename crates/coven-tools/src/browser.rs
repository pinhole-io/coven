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
    ResolvedCredential, SearchBackendKind, SearchConfig, ToolLlmContext, ToolRuntimeContext,
    charlotte_tool_specs, web_search as charlotte_web_search,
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
use crate::error::{CovenToolsError, sanitize_error_message};
use crate::lease::VmSessionProvider;

const MAX_SEARCH_QUERY_CHARS: usize = 2_000;

const BOT_WEB_SEARCH_DESCRIPTION: &str = "\
Run a multi-engine web search via SearXNG, or DuckDuckGo HTML when CHARLOTTE_SEARCH_BACKEND=browser. \
Returns { title, url, snippet } rows for URL discovery only when no site or URL is known. \
Skip web_search and call `agentic_crawl` directly whenever the user already specifies a site, domain, or URL (for example `youtube.com`). \
Do NOT answer live, dynamic, or detailed questions from search snippets alone, and do NOT repeat web_search to scrape a page; \
open a promising result URL with `agentic_crawl` to view and walk the actual page inside the VM Chromium browser. \
`site:` is a host plus the topic (`site:example.com topic`). Do not put a path after the host.";

const BOT_AGENTIC_CRAWL_DESCRIPTION: &str = "\
Required tool for viewing, reading, clicking, typing, scrolling, and walking web pages inside the isolated VM Chromium browser. \
System One picks every click, type, follow, back, scroll, and stop on the live page. \
Start directly from the site or content URL (for example `https://www.youtube.com/` when the user names a site, or a result URL from `web_search` when the site is unknown); do not pass a search-engine results page as `seed_url`. \
Pass non-secret form values in `inputs` (named fields) and use `credential` for passwords or other secrets. \
Do not put secrets in `goal`.";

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
    browser: BrowserHandle,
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
    async fn resolve_connected(
        &self,
    ) -> Result<(BrowserHandle, Arc<CharlotteToolSet>), ToolInvokeError> {
        let session = self
            .vm
            .ensure_session()
            .await
            .map_err(|err| CovenToolsError::Vm(err).into_tool_error())?;

        let mut guard = self.state.lock().await;
        if let Some(existing) = guard.as_ref()
            && &existing.session_id == session.id()
        {
            return Ok((existing.browser.clone(), Arc::clone(&existing.tool_set)));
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
            handle.clone(),
            &self.browser_config,
            &self.search_config,
            &self.http,
            Some(Arc::clone(&self.runtime)),
            COVEN_BROWSER_TOOLS,
            self.limits.clone(),
        )?;
        let tool_set = Arc::new(built);
        *guard = Some(ConnectedCharlotte {
            session_id: session.id().clone(),
            browser: handle.clone(),
            tool_set: Arc::clone(&tool_set),
        });
        Ok((handle, tool_set))
    }

    async fn resolve_tool(&self, id: CharlotteTool) -> Result<Arc<dyn Tool>, ToolInvokeError> {
        let (_browser, tool_set) = self.resolve_connected().await?;
        find_registered_tool(&tool_set, id).ok_or_else(|| ToolInvokeError::UnknownTool {
            name: id.name().to_owned(),
        })
    }

    async fn resolve_browser(&self) -> Result<BrowserHandle, ToolInvokeError> {
        let (browser, _tool_set) = self.resolve_connected().await?;
        Ok(browser)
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

fn parse_search_args(
    arguments: &Value,
    max_allowed: usize,
) -> Result<(&str, usize), ToolInvokeError> {
    let query = arguments
        .get("query")
        .and_then(|v| v.as_str())
        .ok_or_else(|| ToolInvokeError::handler("missing string field: query", None))?;
    if query.trim().is_empty() || query.chars().count() > MAX_SEARCH_QUERY_CHARS {
        return Err(ToolInvokeError::handler(
            "search query length is invalid",
            None,
        ));
    }
    let max_results = arguments
        .get("max_results")
        .and_then(|v| v.as_u64())
        .unwrap_or(8)
        .clamp(1, max_allowed as u64) as usize;
    Ok((query, max_results))
}

impl LazyCharlotteTool {
    async fn call_searxng_search(&self, arguments: &Value) -> Result<Value, ToolInvokeError> {
        let (query, max_results) =
            parse_search_args(arguments, self.conn.limits.max_search_results)?;

        let search_fut = charlotte_web_search(
            &self.conn.http,
            None,
            &self.conn.search_config,
            query,
            max_results,
        );
        let result = tokio::select! {
            biased;
            () = self.conn.runtime.cancelled() => {
                return Err(ToolInvokeError::handler(
                    "web_search cancelled",
                    Some("cancelled".to_owned()),
                ));
            }
            res = search_fut => res,
        };
        result.map_err(|err| {
            ToolInvokeError::handler(
                sanitize_error_message(&err.to_string()),
                Some("charlotte".to_owned()),
            )
        })
    }

    async fn call_browser_search_fallback(
        &self,
        arguments: &Value,
        searxng_error: Value,
    ) -> Result<Value, ToolInvokeError> {
        let (query, max_results) =
            parse_search_args(arguments, self.conn.limits.max_search_results)?;
        let browser = match self.conn.resolve_browser().await {
            Ok(browser) => browser,
            Err(_) => return Ok(searxng_error),
        };
        let fallback_config = SearchConfig::new(
            SearchBackendKind::Browser,
            self.conn.search_config.searxng_base_url.clone(),
            self.conn.search_config.web_search_cooldown,
        );
        let search_fut = charlotte_web_search(
            &self.conn.http,
            Some(&browser),
            &fallback_config,
            query,
            max_results,
        );
        let result = tokio::select! {
            biased;
            () = self.conn.runtime.cancelled() => {
                return Err(ToolInvokeError::handler(
                    "web_search cancelled",
                    Some("cancelled".to_owned()),
                ));
            }
            res = search_fut => res,
        };
        match result {
            Ok(value) => Ok(value),
            Err(_) => Ok(searxng_error),
        }
    }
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
        if self.id == CharlotteTool::WebSearch
            && self.conn.search_config.backend == SearchBackendKind::Searxng
        {
            let searxng_res = self.call_searxng_search(&arguments).await?;
            if searxng_res.get("error").and_then(Value::as_str) == Some("searxng_unreachable") {
                return self
                    .call_browser_search_fallback(&arguments, searxng_res)
                    .await;
            }
            return Ok(searxng_res);
        }
        let tool = self.conn.resolve_tool(self.id).await?;
        tool.call(arguments).await
    }
}

fn bot_tool_description(tool_id: CharlotteTool) -> Option<&'static str> {
    match tool_id {
        CharlotteTool::WebSearch => Some(BOT_WEB_SEARCH_DESCRIPTION),
        CharlotteTool::AgenticCrawl => Some(BOT_AGENTIC_CRAWL_DESCRIPTION),
        CharlotteTool::Fetch => None,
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
    for (tool_id, mut spec) in COVEN_BROWSER_TOOLS.iter().copied().zip(specs) {
        if let Some(description) = bot_tool_description(tool_id) {
            spec.description = Some(description.to_owned());
        }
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

    struct CountingVmProvider {
        ensure_calls: AtomicUsize,
    }

    impl CountingVmProvider {
        fn new() -> Self {
            Self {
                ensure_calls: AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl VmSessionProvider for CountingVmProvider {
        async fn ensure_session(&self) -> kevin::Result<kevin::Session> {
            self.ensure_calls.fetch_add(1, Ordering::SeqCst);
            Err(kevin::Error::new(
                kevin::ErrorCode::NotFound,
                "no vm session in unit test",
                false,
            ))
        }

        async fn current_session(&self) -> Option<kevin::Session> {
            None
        }
    }

    #[tokio::test]
    async fn bot_browser_tool_specs_require_agentic_crawl_and_omit_fetch()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let vm = Arc::new(CountingVmProvider::new());
        let http = HttpClient::new(superglue::http::ClientConfig::default())?;
        let tools = build_browser_dom_tools(BrowserToolsConfig {
            vm,
            http,
            approval: Arc::new(crate::approval::AutoApproveSink::standard()),
            lockbox: None,
            credential_aliases: Vec::new(),
            llm_context: None,
            cancel: CancellationToken::new(),
            search_config: SearchConfig::default(),
            limits: CharlotteToolLimits::default(),
        })?;

        assert_eq!(tools.len(), 2);
        let search_spec = tools[0].spec();
        assert_eq!(search_spec.name, "web_search");
        let search_desc = search_spec.description.as_deref().unwrap_or_default();
        assert!(search_desc.contains("agentic_crawl"));
        assert!(search_desc.contains("Skip web_search"));
        assert!(!search_desc.contains("fetch"));

        let crawl_spec = tools[1].spec();
        assert_eq!(crawl_spec.name, "agentic_crawl");
        let crawl_desc = crawl_spec.description.as_deref().unwrap_or_default();
        assert!(crawl_desc.contains("VM Chromium browser"));
        assert!(!crawl_desc.contains("fetch"));
        Ok(())
    }

    #[tokio::test]
    async fn searxng_web_search_skips_vm_boot_while_agentic_crawl_requires_vm()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let server = std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 2048];
                let _ = stream.read(&mut buf);
                let body = r#"{"results":[{"title":"Fresno Weather","url":"https://weather.example.com/fresno","content":"Sunny 72F"}],"unresponsive_engines":[]}"#;
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let vm = Arc::new(CountingVmProvider::new());
        let http = HttpClient::new(superglue::http::ClientConfig::default())?;
        let tools = build_browser_dom_tools(BrowserToolsConfig {
            vm: Arc::clone(&vm) as Arc<dyn VmSessionProvider>,
            http,
            approval: Arc::new(crate::approval::AutoApproveSink::standard()),
            lockbox: None,
            credential_aliases: Vec::new(),
            llm_context: None,
            cancel: CancellationToken::new(),
            search_config: SearchConfig::new(
                SearchBackendKind::Searxng,
                format!("http://{addr}"),
                Duration::ZERO,
            ),
            limits: CharlotteToolLimits::default(),
        })?;

        let search_res = tools[0]
            .call(json!({ "query": "fresno ca weather" }))
            .await?;
        assert_eq!(search_res["backend"], "searxng");
        assert_eq!(
            search_res["results"][0]["url"],
            "https://weather.example.com/fresno"
        );
        assert_eq!(vm.ensure_calls.load(Ordering::SeqCst), 0);

        let Err(crawl_err) = tools[1]
            .call(json!({
                "seed_url": "https://weather.example.com/fresno",
                "goal": "read current weather"
            }))
            .await
        else {
            return Err("agentic_crawl must request the VM session".into());
        };
        assert!(crawl_err.to_string().contains("no vm session in unit test"));
        assert_eq!(vm.ensure_calls.load(Ordering::SeqCst), 1);

        let _ = server.join();
        Ok(())
    }

    #[tokio::test]
    async fn searxng_unreachable_attempts_browser_fallback_and_returns_structured_error()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let server = std::thread::spawn(move || {
            if let Ok((_stream, _)) = listener.accept() {
                let _ = stop_rx.recv_timeout(Duration::from_secs(2));
            }
        });

        let vm = Arc::new(CountingVmProvider::new());
        let http = HttpClient::new(superglue::http::ClientConfig::default())?;
        let tools = build_browser_dom_tools(BrowserToolsConfig {
            vm: Arc::clone(&vm) as Arc<dyn VmSessionProvider>,
            http,
            approval: Arc::new(crate::approval::AutoApproveSink::standard()),
            lockbox: None,
            credential_aliases: Vec::new(),
            llm_context: None,
            cancel: CancellationToken::new(),
            search_config: SearchConfig::new(
                SearchBackendKind::Searxng,
                format!("http://{addr}"),
                Duration::ZERO,
            )
            .with_searxng_request_timeout(Duration::from_millis(100)),
            limits: CharlotteToolLimits::default(),
        })?;

        let search_res = tools[0]
            .call(json!({ "query": "fresno ca weather" }))
            .await?;
        let _ = stop_tx.send(());
        let _ = server.join();

        assert_eq!(search_res["error"], "searxng_unreachable");
        assert_eq!(vm.ensure_calls.load(Ordering::SeqCst), 1);
        Ok(())
    }
}
