use super::*;

#[tokio::test]
async fn system_one_chooser_selects_desktop_lane_without_phrase_routing() -> TestResult {
    let kevin_mock = KevinMockServer::start().await;
    let api_mock = WireMockServer::start().await;

    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(tmp.path().join("coven-chooser.sqlite")).await?;
    let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

    let mut creds = ProviderCredentials::default();
    creds.set_gateway(api_mock.uri(), "ts-gateway-key");

    let roster = BotRoster::new(store, vm_manager)?.with_base_url(api_mock.uri());
    roster.set_credentials(creds);

    let bot_id = BotId::parse("browser-agent")?;
    roster
        .create_bot(BotSpec::new(
            bot_id.clone(),
            "Browser Agent",
            VmMode::Hybrid,
        ))
        .await?;

    Mock::given(method("POST"))
        .and(path("/v1/systemone"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "jev-latest",
            "answers": {
                "workflow": {
                    "type": "choice",
                    "choice": "coven/desktop-pixel",
                    "probabilities": { "coven/desktop-pixel": 0.94, "coven/code-vm": 0.06 },
                    "confidence": 0.94
                }
            },
            "usage": { "input_tokens": 64, "output_tokens": 12 }
        })))
        .mount(&api_mock)
        .await;

    let saw_tool_names: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let saw_for_mock = Arc::clone(&saw_tool_names);
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &Request| {
            let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            if let Some(sse) = planner_sse(&parsed) {
                return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
            }
            if let Ok(mut names) = saw_for_mock.lock() {
                names.extend(request_tool_names(&parsed));
            }
            ResponseTemplate::new(200)
                .set_body_raw(sse_text_reply("Desktop ready."), "text/event-stream")
        })
        .mount(&api_mock)
        .await;

    let outcome = roster
        .run_turn(BotTurnRequest::user(
            bot_id,
            "Inspect this project window on screen",
        ))
        .await?;

    assert_eq!(outcome.lane, "desktop_pixel");
    assert_eq!(outcome.workflow_id, "coven/desktop-pixel");

    let tools_exposed = saw_tool_names.lock().map_err(|e| e.to_string())?.clone();
    assert!(tools_exposed.iter().any(|n| n == "computer_action"));
    assert!(!tools_exposed.iter().any(|n| n == "vm_exec"));
    Ok(())
}

#[tokio::test]
async fn wake_loop_claims_due_wake_and_executes_unattended_turn() -> TestResult {
    let kevin_mock = KevinMockServer::start().await;
    let openai_mock = WireMockServer::start().await;

    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(tmp.path().join("coven-wake.sqlite")).await?;
    let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-wake-test");
    creds.insert_base_url(ProviderId::OpenAi, openai_mock.uri());

    let roster =
        Arc::new(BotRoster::new(store.clone(), vm_manager)?.with_base_url(openai_mock.uri()));
    roster.set_credentials(creds);

    let bot_id = BotId::parse("night-watch")?;
    roster
        .create_bot(BotSpec::new(bot_id.clone(), "Night Watch", VmMode::Coding))
        .await?;

    let exposed_tools: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let exposed_for_mock = Arc::clone(&exposed_tools);
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &Request| {
            let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            if let Some(sse) = planner_sse(&parsed) {
                return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
            }
            if let Ok(mut guard) = exposed_for_mock.lock() {
                guard.extend(request_tool_names(&parsed));
            }
            ResponseTemplate::new(200).set_body_raw(
                sse_text_reply("Unattended check clean."),
                "text/event-stream",
            )
        })
        .mount(&openai_mock)
        .await;

    let mut events = roster.subscribe_events();
    store
        .schedule_wake(
            &bot_id,
            now_unix().saturating_sub(5),
            "verify nightly build",
        )
        .await?;

    let claimed = roster.poll_due_wakes_once().await?;
    assert_eq!(claimed, 1);

    // Wait for `TurnFinished` event from the spawned unattended turn.
    let finished = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(BotTurnEvent::TurnFinished {
                bot_id: finished_id,
                reply,
                ..
            }) = events.recv().await
                && finished_id == bot_id
            {
                return reply;
            }
        }
    })
    .await?;

    assert_eq!(finished, "Unattended check clean.");
    let summary = roster.get_bot(&bot_id).await?;
    assert_eq!(summary.presence, BotPresence::Idle);

    // Unattended turns must never expose `ask_user` or `request_human_takeover`.
    let tools_seen = exposed_tools.lock().map_err(|e| e.to_string())?.clone();
    assert!(!tools_seen.iter().any(|t| t == "ask_user"));
    assert!(!tools_seen.iter().any(|t| t == "request_human_takeover"));
    Ok(())
}

#[tokio::test]
async fn interactive_live_view_suspends_computer_action_until_release_takeover() -> TestResult {
    let kevin_mock = KevinMockServer::start().await;
    let openai_mock = WireMockServer::start().await;

    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(tmp.path().join("coven-takeover.sqlite")).await?;
    let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-takeover-test");
    creds.insert_base_url(ProviderId::OpenAi, openai_mock.uri());

    let roster = Arc::new(BotRoster::new(store, vm_manager)?.with_base_url(openai_mock.uri()));
    roster.set_credentials(creds);

    let bot_id = BotId::parse("gui-worker")?;
    roster
        .create_bot(BotSpec::new(bot_id.clone(), "GUI Worker", VmMode::Hybrid))
        .await?;

    // Open interactive live view before turn starts -> `kevind` enters HUMAN_IN_CONTROL!
    let live_view = roster.open_live_view(&bot_id, true).await?;
    assert!(live_view.interactive());

    let round = Arc::new(AtomicUsize::new(0));
    let round_for_mock = Arc::clone(&round);
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &Request| {
            let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            if let Some(sse) = planner_sse(&parsed) {
                return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
            }
            let idx = round_for_mock.fetch_add(1, Ordering::SeqCst);
            let sse = if idx == 0 {
                sse_tool_call(
                    "call_click",
                    "computer_action",
                    &json!({ "action": "left_click", "coordinate": [50, 50] }),
                )
            } else {
                sse_text_reply("Clicked after human released control.")
            };
            ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
        })
        .mount(&openai_mock)
        .await;

    let roster_rel = Arc::clone(&roster);
    let bot_rel = bot_id.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(80)).await;
        let _ = roster_rel.release_takeover(&bot_rel).await;
    });

    let outcome = roster
        .run_turn(BotTurnRequest::user(bot_id, "Click button at (50, 50)"))
        .await?;
    assert_eq!(outcome.reply, "Clicked after human released control.");
    Ok(())
}

#[tokio::test]
async fn browser_mode_routes_to_browser_dom_without_computer_action_or_answer_lane() -> TestResult {
    let kevin_mock = KevinMockServer::start().await;
    let api_mock = WireMockServer::start().await;

    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(tmp.path().join("coven-browser-lane.sqlite")).await?;
    let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

    let mut creds = ProviderCredentials::default();
    creds.set_gateway(api_mock.uri(), "ts-gateway-key");

    let roster = BotRoster::new(store, vm_manager)?.with_base_url(api_mock.uri());
    roster.set_credentials(creds);

    let bot_id = BotId::parse("browser-only")?;
    roster
        .create_bot(BotSpec::new(
            bot_id.clone(),
            "Browser Only",
            VmMode::Browser,
        ))
        .await?;

    let saw_tool_names: Arc<StdMutex<Vec<String>>> = Arc::new(StdMutex::new(Vec::new()));
    let saw_for_mock = Arc::clone(&saw_tool_names);
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &Request| {
            let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            if let Some(sse) = planner_sse(&parsed) {
                return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
            }
            if let Ok(mut names) = saw_for_mock.lock() {
                names.extend(request_tool_names(&parsed));
            }
            ResponseTemplate::new(200)
                .set_body_raw(sse_text_reply("Browser ready."), "text/event-stream")
        })
        .mount(&api_mock)
        .await;

    let outcome = roster
        .run_turn(BotTurnRequest::user(
            bot_id,
            "You are awake. Carry out your role:\n\nfetch weather for fresno ca",
        ))
        .await?;

    assert_eq!(outcome.lane, "browser_dom");
    let tools_exposed = saw_tool_names.lock().map_err(|e| e.to_string())?.clone();
    assert!(tools_exposed.iter().any(|n| n == "web_search"));
    assert!(tools_exposed.iter().any(|n| n == "agentic_crawl"));
    assert!(tools_exposed.iter().any(|n| n == "request_human_takeover"));
    assert!(!tools_exposed.iter().any(|n| n == "computer_action"));
    assert!(!tools_exposed.iter().any(|n| n == "fetch"));
    Ok(())
}

#[tokio::test]
async fn cache_eval_consecutive_bot_turns_reuse_the_prefix() -> TestResult {
    use jig::cache_eval::{CaptureServer, Reply, check_turns, engineering_reply};

    let server = CaptureServer::start(|_, call| {
        if let Some(reply) = engineering_reply(call) {
            return reply;
        }
        let start = call.current_user_index().unwrap_or(0);
        if call.has_tools() && !call.history[start..].iter().any(|s| s.tool_result) {
            Reply::tool("vm_exec", json!({ "command": "uname -a" }))
        } else {
            Reply::text("The bot host is ready.")
        }
    })
    .await?;
    let vm = KevinMockServer::start().await;
    let tmp = tempfile::tempdir()?;
    let (roster, bot_id) = cache_eval_roster(tmp.path(), &vm, Some(&server)).await?;
    let mut turns = Vec::new();
    for text in [
        "Check the host.",
        "Check the host again.",
        "Check it once more.",
    ] {
        let outcome = roster
            .run_turn(BotTurnRequest::user(bot_id.clone(), text))
            .await?;
        assert_eq!(outcome.reply, "The bot host is ready.");
        turns.push(server.take());
    }
    check_turns("coven bot", &turns, 15)?;
    Ok(())
}

#[tokio::test]
#[ignore = "calls live providers"]
async fn cache_eval_live_bot_turns() -> TestResult {
    use jig::cache_eval::{
        RECALL_FACT, UsageLog, check_context_followed, check_recall, engineering_prompts,
    };

    let provider = superglue::providers::parse_model_ref(crate::models::DEFAULT_MODEL).provider;
    if !crate::models::provider_credentials_from_env().has_key(provider) {
        return Err(format!("set {}", provider.env_var_for_key()).into());
    }
    let vm = KevinMockServer::start().await;
    let tmp = tempfile::tempdir()?;
    let (roster, bot_id) = cache_eval_roster(tmp.path(), &vm, None).await?;
    let log = UsageLog::attach_live(roster.completer());
    let [fact, recall, tool, bye] = engineering_prompts(
        &format!("Remember this dock code: {RECALL_FACT}. Reply briefly."),
        "What dock code did I give you? Include that code in a short reply.",
        "Call the vm_exec tool with the command `uname -a` and report the output.",
    );
    for (index, prompt) in [fact, recall, tool, bye].iter().enumerate() {
        log.label(format!("turn {}", index + 1));
        let outcome = roster
            .run_turn(BotTurnRequest::user(bot_id.clone(), prompt.as_str()))
            .await?;
        let reply = &outcome.reply;
        if index == 1 {
            check_recall(reply)?;
        }
        if index == 2 {
            let called = outcome
                .live_transcript
                .iter()
                .flat_map(|message| message.tool_calls.iter().flatten())
                .any(|call| call.function.name == "vm_exec");
            assert!(called, "{reply}");
        }
        check_context_followed(reply)?;
    }
    log.finish("coven bot")?;
    Ok(())
}
