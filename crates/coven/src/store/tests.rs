use superglue::openai::{ContentPart, ImageUrl, MessageContent};

use super::*;
use crate::spec::{TranscriptRole, VmMode};

#[tokio::test]
async fn store_enforces_0600_permissions_crud_allow_rules_wakes_and_image_scrubbing()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let db_path = tmp.path().join("coven.sqlite");
    let store = BotStore::open(&db_path).await?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&db_path)?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "SQLite file must have 0600 permissions");
    }

    let bot_id = BotId::new("researcher-1")?;
    let spec = BotSpec::new(bot_id.clone(), "Researcher", VmMode::Browser)
        .with_profile_id("prof-researcher");
    let created = store.create_bot(&spec).await?;
    assert_eq!(created.presence, BotPresence::Idle);

    // AllowAlways persists standard tools, NEVER credential:// or request_human_takeover!
    assert!(
        store
            .save_allow_rule(&bot_id, "vm_write", "/workspace/src/lib.rs")
            .await?
    );
    assert!(
        store
            .has_allow_rule(&bot_id, "vm_write", "/workspace/src/lib.rs")
            .await?
    );
    assert!(
        !store
            .save_allow_rule(
                &bot_id,
                "agentic_crawl",
                "credential://github/https://github.com"
            )
            .await?
    );
    assert!(
        !store
            .has_allow_rule(
                &bot_id,
                "agentic_crawl",
                "credential://github/https://github.com"
            )
            .await?
    );
    assert!(
        !store
            .save_allow_rule(
                &bot_id,
                "request_human_takeover",
                "desktop://human-takeover"
            )
            .await?
    );

    // Transcript persistence scrubs inline base64 images before hitting SQLite!
    let entries = vec![
        TranscriptEntry {
            role: TranscriptRole::User,
            content: "check dashboard".to_owned(),
            tool_name: None,
            tool_ok: None,
            created_at_unix: 100,
        },
        TranscriptEntry {
            role: TranscriptRole::Assistant,
            content: "done".to_owned(),
            tool_name: None,
            tool_ok: None,
            created_at_unix: 101,
        },
    ];
    let raw_transcript = vec![
        ChatMessage {
            role: "user".to_owned(),
            content: Some(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "Desktop screenshot".to_owned(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrl {
                        url: "data:image/jpeg;base64,SUPER_SECRET_RAW_IMAGE_BYTES".to_owned(),
                        detail: None,
                    },
                },
            ])),
            ..Default::default()
        },
        ChatMessage::text("assistant", "done"),
    ];

    store
        .save_turn_transcript(&bot_id, "main", "Main", &entries, &raw_transcript)
        .await?;

    let loaded_entries = store.load_thread_entries(&bot_id, "main").await?;
    assert_eq!(loaded_entries.len(), 2);

    let loaded_msgs = store.load_thread_transcript(&bot_id, "main").await?;
    let serialized_msgs = serde_json::to_string(&loaded_msgs)?;
    assert!(!serialized_msgs.contains("SUPER_SECRET_RAW_IMAGE_BYTES"));
    assert!(!serialized_msgs.contains("data:image/"));
    assert!(serialized_msgs.contains("[screenshot omitted]"));

    // Wake timer scheduling and claiming.
    store.schedule_wake(&bot_id, 500, "poll status").await?;
    assert!(store.claim_due_wakes(499).await?.is_empty());
    let due = store.claim_due_wakes(500).await?;
    assert_eq!(due.len(), 1);
    assert_eq!(due[0].bot_id, bot_id);
    assert_eq!(due[0].note, "poll status");
    assert!(store.claim_due_wakes(500).await?.is_empty());

    // Cascade delete.
    assert!(store.delete_bot(&bot_id).await?);
    assert!(matches!(
        store.get_bot(&bot_id).await,
        Err(CovenError::NotFound(_))
    ));
    Ok(())
}

#[tokio::test]
async fn reset_stale_presences_clears_transient_states_only()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(&tmp.path().join("coven.sqlite")).await?;
    let mk_spec = |name: &str| -> Result<BotSpec> {
        let mut spec = BotSpec::new(BotId::new(name)?, name, VmMode::Browser);
        spec.system_prompt = "Role".to_owned();
        Ok(spec)
    };

    let working = BotId::new("working-bot")?;
    let approval = BotId::new("approval-bot")?;
    let takeover = BotId::new("takeover-bot")?;
    let sleeping = BotId::new("sleeping-bot")?;
    let errored = BotId::new("errored-bot")?;

    for spec in [
        mk_spec("working-bot")?,
        mk_spec("approval-bot")?,
        mk_spec("takeover-bot")?,
        mk_spec("sleeping-bot")?,
        mk_spec("errored-bot")?,
    ] {
        store.create_bot(&spec).await?;
    }

    store.set_presence(&working, &BotPresence::Working).await?;
    store
        .set_presence(&approval, &BotPresence::WaitingApproval)
        .await?;
    store
        .set_presence(
            &takeover,
            &BotPresence::HumanTakeover {
                reason: "login".to_owned(),
                view_url: "http://127.0.0.1:6080".to_owned(),
                ws_url: "ws://127.0.0.1:6080".to_owned(),
            },
        )
        .await?;
    let sleep_presence = BotPresence::Sleeping {
        wake_unix: 9_999,
        note: "wait".to_owned(),
    };
    store.set_presence(&sleeping, &sleep_presence).await?;
    let err_presence = BotPresence::Errored {
        message: "boom".to_owned(),
    };
    store.set_presence(&errored, &err_presence).await?;

    let reset = store.reset_stale_presences().await?;
    assert_eq!(reset, 3);
    assert_eq!(store.get_bot(&working).await?.presence, BotPresence::Idle);
    assert_eq!(store.get_bot(&approval).await?.presence, BotPresence::Idle);
    assert_eq!(store.get_bot(&takeover).await?.presence, BotPresence::Idle);
    assert_eq!(store.get_bot(&sleeping).await?.presence, sleep_presence);
    assert_eq!(store.get_bot(&errored).await?.presence, err_presence);
    Ok(())
}

#[tokio::test]
async fn clear_thread_drops_saved_messages() -> std::result::Result<(), Box<dyn std::error::Error>>
{
    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(tmp.path().join("coven.sqlite")).await?;
    let bot_id = BotId::new("sample")?;
    let spec = BotSpec::new(bot_id.clone(), "Sample", VmMode::Browser);
    store.create_bot(&spec).await?;
    store
        .save_turn_transcript(
            &bot_id,
            "main",
            "Sample",
            &[TranscriptEntry {
                role: TranscriptRole::User,
                content: "hi".to_owned(),
                tool_name: None,
                tool_ok: None,
                created_at_unix: 1,
            }],
            &[ChatMessage::text("user", "hi")],
        )
        .await?;
    assert_eq!(store.load_thread_entries(&bot_id, "main").await?.len(), 1);
    store.clear_thread(&bot_id, "main").await?;
    assert!(store.load_thread_entries(&bot_id, "main").await?.is_empty());
    assert!(
        store
            .load_thread_transcript(&bot_id, "main")
            .await?
            .is_empty()
    );
    Ok(())
}

#[tokio::test]
async fn truncate_thread_before_user_keeps_first_tool_turn_and_drops_tail()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let tmp = tempfile::tempdir()?;
    let store = BotStore::open(tmp.path().join("coven.sqlite")).await?;
    let bot_id = BotId::new("sample")?;
    let spec = BotSpec::new(bot_id.clone(), "Sample", VmMode::Browser);
    store.create_bot(&spec).await?;

    store
        .save_turn_transcript(
            &bot_id,
            "main",
            "Sample",
            &[
                TranscriptEntry {
                    role: TranscriptRole::User,
                    content: "first".to_owned(),
                    tool_name: None,
                    tool_ok: None,
                    created_at_unix: 1,
                },
                TranscriptEntry {
                    role: TranscriptRole::Tool,
                    content: "ok".to_owned(),
                    tool_name: Some("web_search".to_owned()),
                    tool_ok: Some(true),
                    created_at_unix: 2,
                },
                TranscriptEntry {
                    role: TranscriptRole::Assistant,
                    content: "first reply".to_owned(),
                    tool_name: None,
                    tool_ok: None,
                    created_at_unix: 3,
                },
            ],
            &[
                ChatMessage::text("user", "first"),
                ChatMessage::text("assistant", "first reply"),
            ],
        )
        .await?;

    store
        .save_turn_transcript(
            &bot_id,
            "main",
            "Sample",
            &[
                TranscriptEntry {
                    role: TranscriptRole::User,
                    content: "second".to_owned(),
                    tool_name: None,
                    tool_ok: None,
                    created_at_unix: 4,
                },
                TranscriptEntry {
                    role: TranscriptRole::Assistant,
                    content: "second reply".to_owned(),
                    tool_name: None,
                    tool_ok: None,
                    created_at_unix: 5,
                },
            ],
            &[
                ChatMessage::text("user", "first"),
                ChatMessage::text("assistant", "first reply"),
                ChatMessage::text("user", "second"),
                ChatMessage::text("assistant", "second reply"),
            ],
        )
        .await?;

    store
        .truncate_thread_before_user(&bot_id, "main", 1)
        .await?;

    let entries = store.load_thread_entries(&bot_id, "main").await?;
    assert_eq!(entries.len(), 3);
    assert_eq!(entries[0].content, "first");
    assert_eq!(entries[1].role, TranscriptRole::Tool);
    assert_eq!(entries[2].content, "first reply");

    let chat = store.load_thread_transcript(&bot_id, "main").await?;
    assert_eq!(chat.len(), 2);

    store
        .truncate_thread_before_user(&bot_id, "main", 0)
        .await?;
    assert!(store.load_thread_entries(&bot_id, "main").await?.is_empty());
    assert!(
        store
            .load_thread_transcript(&bot_id, "main")
            .await?
            .is_empty()
    );
    Ok(())
}
