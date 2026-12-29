use super::*;

impl BotRoster {
    /// Claims all due `bot_wakes` rows (`wake_unix <= now`) and spawns unattended self-wake turns.
    pub async fn poll_due_wakes_once(self: &Arc<Self>) -> Result<usize> {
        let due = self.store.claim_due_wakes(now_unix()).await?;
        let count = due.len();
        for wake in due {
            let roster = Arc::clone(self);
            tokio::spawn(async move {
                let prompt = if wake.note.trim().is_empty() {
                    format!(
                        "Scheduled self-wake timer fired at unix {}. Inspect current state and continue.",
                        wake.wake_unix
                    )
                } else {
                    format!(
                        "Scheduled self-wake timer fired (wake_unix = {}). Reminder note: {}",
                        wake.wake_unix, wake.note
                    )
                };
                if let Err(err) = roster
                    .run_turn(BotTurnRequest {
                        bot_id: wake.bot_id.clone(),
                        thread_id: DEFAULT_THREAD_ID.to_owned(),
                        user_text: prompt,
                        unattended: true,
                        approval: None,
                        callbacks: None,
                        resume_user: None,
                    })
                    .await
                {
                    tracing::warn!(bot_id = %wake.bot_id, error = %err, "unattended wake turn failed");
                }
            });
        }
        Ok(count)
    }

    /// Spawns a background loop polling `bot_wakes` every `poll_interval` until `cancel` fires.
    #[must_use]
    pub fn spawn_wake_loop(
        self: &Arc<Self>,
        poll_interval: Duration,
        cancel: CancellationToken,
    ) -> JoinHandle<()> {
        let roster = Arc::clone(self);
        let interval = poll_interval.max(Duration::from_millis(50));
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(interval);
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => break,
                    _ = ticker.tick() => {
                        if let Err(err) = roster.poll_due_wakes_once().await {
                            tracing::warn!(error = %err, "wake loop poll failed");
                        }
                    }
                }
            }
        })
    }
}

pub(super) fn turn_messages_from_transcript(transcript: &[ChatMessage]) -> Vec<TurnMessage> {
    transcript
        .iter()
        .filter_map(|msg| {
            let role = match msg.role.as_str() {
                "user" => TurnRole::User,
                "assistant" => TurnRole::Assistant,
                _ => return None,
            };
            let text = msg
                .content
                .as_ref()
                .map(MessageContent::text_for_summary)
                .unwrap_or_default();
            if role == TurnRole::Assistant && text.is_empty() {
                return None;
            }
            Some(TurnMessage {
                role,
                text,
                images: Vec::new(),
            })
        })
        .collect()
}
