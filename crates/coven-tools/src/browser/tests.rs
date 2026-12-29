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
