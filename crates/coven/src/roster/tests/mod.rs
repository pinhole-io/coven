use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use coven_tools::PRIOR_SCREENSHOT_OMITTED;
use kevin::testing::MockServer as KevinMockServer;
use serde_json::{Value, json};
use superglue::openai::ContentPart;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer as WireMockServer, Request, ResponseTemplate};

use super::*;

mod turn_tests;

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

fn sse_tool_call(call_id: &str, name: &str, args: &Value) -> String {
    let args_str = serde_json::to_string(args).unwrap_or_default();
    let events = [
        json!({"type": "response.created", "response": {"id": "resp-coven-tool"}}),
        json!({
            "type": "response.function_call_arguments.done",
            "call_id": call_id,
            "name": name,
            "arguments": args_str
        }),
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp-coven-tool",
                "usage": { "input_tokens": 12, "output_tokens": 6, "total_tokens": 18 },
                "output": [{
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": args_str
                }]
            }
        }),
    ];
    events
        .into_iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

fn sse_text_reply(text: &str) -> String {
    let events = [
        json!({"type": "response.created", "response": {"id": "resp-coven-text"}}),
        json!({"type": "response.output_text.delta", "delta": text}),
        json!({
            "type": "response.completed",
            "response": {
                "id": "resp-coven-text",
                "usage": { "input_tokens": 15, "output_tokens": 8, "total_tokens": 23 },
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": text }]
                }]
            }
        }),
    ];
    events
        .into_iter()
        .map(|event| format!("data: {event}\n\n"))
        .collect()
}

fn planner_sse(body: &Value) -> Option<String> {
    if body.get("tools").is_some() {
        return None;
    }
    let instruction = body
        .pointer("/input/0/content")
        .and_then(Value::as_str)
        .unwrap_or("");
    let payload = if instruction.starts_with("Return one JSON spec.") {
        json!({
            "goal": "Complete the bot turn",
            "done": "The requested work is finished"
        })
    } else if instruction.starts_with("Return one JSON plan.") {
        json!({
            "tasks": [{
                "id": "work",
                "requirements": ["goal"],
                "verification": "reply",
                "resources": [],
                "depends_on": [],
                "parallel": false
            }]
        })
    } else {
        json!({
            "proposed": "light",
            "facts": {
                "code_change": false,
                "side_effect": false,
                "irreversible": false,
                "multi_requirement": false,
                "multi_system": false
            },
            "intent": {
                "goal": true,
                "constraints": true,
                "done": true,
                "out_of_scope": true
            },
            "clarify_blocked": false,
            "unfamiliar": false,
            "explore_requested": false,
            "clarify_stalled": false,
            "spec_approved": true,
            "plan_approved": true,
            "user_accepted": true
        })
    };
    Some(sse_text_reply(&payload.to_string()))
}

fn request_tool_names(body: &Value) -> Vec<String> {
    let Some(tools) = body.get("tools").and_then(Value::as_array) else {
        return Vec::new();
    };
    tools
        .iter()
        .filter_map(|tool| {
            tool.get("name")
                .or_else(|| tool.pointer("/function/name"))
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        })
        .collect()
}

fn count_image_parts_in_request(body: &Value) -> (usize, usize) {
    let mut images = 0usize;
    let mut pruned_markers = 0usize;
    let mut visit_parts = |parts: &[Value]| {
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("image_url")
                    if part
                        .pointer("/image_url/url")
                        .and_then(Value::as_str)
                        .is_some_and(|u| u.starts_with("data:image/jpeg;base64,")) =>
                {
                    images += 1;
                }
                Some("input_image")
                    if part
                        .get("image_url")
                        .and_then(Value::as_str)
                        .is_some_and(|u| u.starts_with("data:image/jpeg;base64,")) =>
                {
                    images += 1;
                }
                Some("text" | "input_text")
                    if part.get("text").and_then(Value::as_str)
                        == Some(PRIOR_SCREENSHOT_OMITTED) =>
                {
                    pruned_markers += 1;
                }
                _ => {}
            }
        }
    };
    if let Some(messages) = body.get("messages").and_then(Value::as_array) {
        for msg in messages {
            if let Some(parts) = msg.get("content").and_then(Value::as_array) {
                visit_parts(parts);
            }
        }
    }
    if let Some(items) = body.get("input").and_then(Value::as_array) {
        for item in items {
            if let Some(parts) = item.get("content").and_then(Value::as_array) {
                visit_parts(parts);
            }
        }
    }
    (images, pruned_markers)
}

#[tokio::test]
async fn end_to_end_hybrid_turn_injects_screenshots_prunes_window_scrubs_sqlite_and_sleeps()
-> TestResult {
    let kevin_mock = KevinMockServer::start().await;
    let openai_mock = WireMockServer::start().await;

    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(tmp.path().join("coven.sqlite")).await?;
    let vm_manager = Arc::new(VmLeaseManager::new(kevin_mock.client(), store.clone()));

    let mut creds = ProviderCredentials::new();
    creds.insert_key(ProviderId::OpenAi, "sk-test-openai-key");
    creds.insert_base_url(ProviderId::OpenAi, openai_mock.uri());

    let roster =
        BotRoster::new(store.clone(), Arc::clone(&vm_manager))?.with_base_url(openai_mock.uri());
    roster.set_credentials(creds);

    let bot_id = BotId::parse("hybrid-scout")?;
    let spec = BotSpec::new(bot_id.clone(), "Hybrid Scout", VmMode::Hybrid);
    roster.create_bot(spec).await?;

    let captured_bodies: Arc<StdMutex<Vec<Value>>> = Arc::new(StdMutex::new(Vec::new()));
    let captured_for_mock = Arc::clone(&captured_bodies);
    let round = Arc::new(AtomicUsize::new(0));
    let round_for_mock = Arc::clone(&round);

    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(move |req: &Request| {
            let parsed: Value = serde_json::from_slice(&req.body).unwrap_or_default();
            if let Some(sse) = planner_sse(&parsed) {
                return ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream");
            }
            if let Ok(mut guard) = captured_for_mock.lock() {
                guard.push(parsed);
            }

            let idx = round_for_mock.fetch_add(1, Ordering::SeqCst);
            let sse = match idx {
                0 => sse_tool_call("call_exec", "vm_exec", &json!({ "command": "uname -a" })),
                1 => sse_tool_call(
                    "call_act_1",
                    "computer_action",
                    &json!({ "action": "left_click", "coordinate": [120, 240] }),
                ),
                2 => sse_tool_call(
                    "call_act_2",
                    "computer_action",
                    &json!({ "action": "type", "text": "hello world" }),
                ),
                3 => sse_tool_call(
                    "call_act_3",
                    "computer_action",
                    &json!({ "action": "key", "text": "Return" }),
                ),
                4 => sse_tool_call(
                    "call_act_4",
                    "computer_action",
                    &json!({ "action": "screenshot" }),
                ),
                5 => sse_tool_call(
                    "call_sleep",
                    "bot_sleep",
                    &json!({ "delay_secs": 600, "note": "recheck deployment health" }),
                ),
                _ => sse_text_reply("Deployment checked; sleeping 10 minutes."),
            };
            ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream")
        })
        .mount(&openai_mock)
        .await;

    let outcome = roster
        .run_turn(BotTurnRequest::user(
            bot_id.clone(),
            "Check build in VM, click dashboard 4 times, then sleep 10m.",
        ))
        .await?;

    assert_eq!(outcome.reply, "Deployment checked; sleeping 10 minutes.");
    assert!(matches!(
        &outcome.presence,
        BotPresence::Sleeping { note, .. } if note == "recheck deployment health"
    ));

    // Verify `RoundBoundary` screenshot injection across OpenAI calls!
    {
        let bodies = captured_bodies.lock().map_err(|e| e.to_string())?;
        assert_eq!(bodies.len(), 7);
        assert_eq!(count_image_parts_in_request(&bodies[0]), (0, 0));
        assert_eq!(count_image_parts_in_request(&bodies[1]), (0, 0));
        assert_eq!(count_image_parts_in_request(&bodies[2]), (1, 0));
        assert_eq!(count_image_parts_in_request(&bodies[3]), (2, 0));
        assert_eq!(count_image_parts_in_request(&bodies[4]), (3, 0));
        assert_eq!(count_image_parts_in_request(&bodies[5]), (4, 0));
        // A chained Responses round sends only the new tool output.
        // Prior screenshots stay on the server through `previous_response_id`.
        assert!(bodies[6].get("previous_response_id").is_some());
        assert_eq!(count_image_parts_in_request(&bodies[6]), (0, 0));
    }

    // Verify live transcript keeps latest 3 screenshots and replaces the oldest 1.
    let mut live_images = 0usize;
    let mut live_pruned = 0usize;
    for msg in &outcome.live_transcript {
        if let Some(MessageContent::Parts(parts)) = &msg.content {
            for part in parts {
                match part {
                    ContentPart::ImageUrl { image_url }
                        if image_url.url.starts_with("data:image/jpeg;base64,") =>
                    {
                        live_images += 1;
                    }
                    ContentPart::Text { text } if text == PRIOR_SCREENSHOT_OMITTED => {
                        live_pruned += 1;
                    }
                    _ => {}
                }
            }
        }
    }
    assert_eq!(live_images, 3);
    assert_eq!(live_pruned, 1);

    // Verify SQLite persistence scrubbed ALL `data:image/` payloads!
    let persisted = store
        .load_thread_transcript(&bot_id, DEFAULT_THREAD_ID)
        .await?;
    let serialized_db = serde_json::to_string(&persisted)?;
    assert!(
        !serialized_db.contains("data:image/"),
        "SQLite must never store raw base64 data:image/ URLs"
    );
    assert!(serialized_db.contains("[screenshot omitted]"));

    // Verify bot summary reflects `BotPresence::Sleeping` and `bot_wakes` has the scheduled timer.
    let summary = roster.get_bot(&bot_id).await?;
    assert!(matches!(
        summary.presence,
        BotPresence::Sleeping { ref note, .. } if note == "recheck deployment health"
    ));
    let wake = store
        .get_scheduled_wake(&bot_id)
        .await?
        .ok_or("wake missing")?;
    assert_eq!(wake.note, "recheck deployment health");

    // Run a follow-up turn on the same thread and verify the OpenAI wire payload carries
    // the pruned 3-screenshot sliding window (`3` images + `1` `[prior screenshot omitted]`).
    let followup = roster
        .run_turn(BotTurnRequest::user(bot_id.clone(), "Status update?"))
        .await?;
    assert_eq!(followup.presence, BotPresence::Idle);
    {
        let bodies = captured_bodies.lock().map_err(|e| e.to_string())?;
        assert_eq!(bodies.len(), 8);
        assert_eq!(count_image_parts_in_request(&bodies[7]), (3, 1));
    }
    Ok(())
}

async fn cache_eval_roster(
    dir: &std::path::Path,
    vm: &KevinMockServer,
    server: Option<&jig::cache_eval::CaptureServer>,
) -> std::result::Result<(BotRoster, BotId), Box<dyn std::error::Error>> {
    let store = BotStore::open(dir.join("coven.sqlite")).await?;
    let vm_manager = Arc::new(VmLeaseManager::new(vm.client(), store.clone()));
    let mut roster = BotRoster::new(store, vm_manager)?.with_config(BotRosterConfig {
        force_sole_driver: true,
        ..BotRosterConfig::default()
    });
    if let Some(server) = server {
        roster = roster.with_base_url(server.url());
        roster.set_credentials(server.credentials());
    }
    let bot_id = BotId::parse("cache-eval")?;
    roster
        .create_bot(BotSpec::new(bot_id.clone(), "Cache Eval", VmMode::Coding))
        .await?;
    Ok((roster, bot_id))
}
