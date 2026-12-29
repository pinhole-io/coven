use std::sync::atomic::{AtomicUsize, Ordering};

use kevin::SessionSpec;
use kevin::testing::MockServer;

use super::*;
use crate::lease::VmLease;

fn sample_screenshot_msg(idx: usize) -> ChatMessage {
    ChatMessage {
        role: "user".to_owned(),
        content: Some(MessageContent::Parts(vec![
            ContentPart::Text {
                text: format!("shot {idx}"),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: format!("data:image/jpeg;base64,AAEC{idx}"),
                    detail: None,
                },
            },
        ])),
        ..Default::default()
    }
}

#[test]
fn prune_keeps_latest_three_and_scrub_removes_all_inline_images()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut msgs = vec![
        sample_screenshot_msg(1),
        sample_screenshot_msg(2),
        sample_screenshot_msg(3),
        sample_screenshot_msg(4),
        sample_screenshot_msg(5),
    ];

    prune_inline_screenshots(&mut msgs, 3);

    for omitted in &msgs[..2] {
        let Some(MessageContent::Parts(parts)) = &omitted.content else {
            panic!("expected parts");
        };
        assert!(matches!(
            &parts[1],
            ContentPart::Text { text } if text == PRIOR_SCREENSHOT_OMITTED
        ));
    }
    for kept in &msgs[2..] {
        let Some(MessageContent::Parts(parts)) = &kept.content else {
            panic!("expected parts");
        };
        assert!(matches!(
            &parts[1],
            ContentPart::ImageUrl { image_url } if image_url.url.starts_with("data:image/jpeg;base64,")
        ));
    }

    let scrubbed = scrub_transcript_images_for_storage(&msgs);
    let serialized = serde_json::to_string(&scrubbed)?;
    assert!(!serialized.contains("data:image/"));
    assert!(serialized.contains(STORAGE_SCREENSHOT_OMITTED));
    Ok(())
}

struct ReleasingCallbacks {
    session: kevin::Session,
    releases: AtomicUsize,
}

#[async_trait]
impl BotHostCallbacks for ReleasingCallbacks {
    async fn on_takeover_requested(&self, _notice: TakeoverNotice) {}

    async fn wait_takeover_released(
        &self,
        _cancel: CancellationToken,
    ) -> std::result::Result<(), String> {
        self.releases.fetch_add(1, Ordering::SeqCst);
        self.session
            .release_human_control()
            .await
            .map_err(|e| e.to_string())
    }

    async fn ask_user(
        &self,
        _question: String,
        _options: Vec<String>,
    ) -> std::result::Result<String, String> {
        Ok("ok".to_owned())
    }
}

#[tokio::test]
async fn computer_action_retries_once_after_human_in_control_and_queues_screenshot()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mock = MockServer::start().await;
    let client = mock.client();
    let spec = SessionSpec::desktop("debian-xfce-chromium:2026.12");
    let session = client.sessions().create(spec.clone()).await?;
    let _live = session.live_view().interactive().create().await?;

    let lease = Arc::new(VmLease::with_session(client, spec, session.clone()));
    let queue = ScreenshotQueue::new();
    let callbacks = Arc::new(ReleasingCallbacks {
        session,
        releases: AtomicUsize::new(0),
    });
    let tool = ComputerActionTool::new(
        lease,
        queue.clone(),
        Arc::clone(&callbacks) as Arc<dyn BotHostCallbacks>,
        CancellationToken::new(),
    );

    let result = tool
        .call(json!({
            "action": "left_click",
            "coordinate": [320, 240]
        }))
        .await?;

    assert_eq!(result["cursor_x"], 320);
    assert_eq!(result["cursor_y"], 240);
    assert_eq!(callbacks.releases.load(Ordering::SeqCst), 1);
    assert_eq!(queue.len(), 1);
    let queued = queue.drain();
    let raw = serde_json::to_string(&queued)?;
    assert!(raw.contains("data:image/jpeg;base64,"));
    Ok(())
}
