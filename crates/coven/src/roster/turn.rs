use super::bot::TurnExecParams;
use super::*;

impl BotRoster {
    /// Cancels the active turn for `bot_id`, returning `true` if a running turn was signalled.
    pub async fn cancel_turn(&self, bot_id: &BotId) -> bool {
        let guard = self.active_cancels.lock().await;
        if let Some(token) = guard.get(bot_id) {
            token.cancel();
            true
        } else {
            false
        }
    }

    /// Executes one full `jig` turn for `req.bot_id`.
    pub async fn run_turn(&self, req: BotTurnRequest) -> Result<BotTurnOutcome> {
        let bot_id = req.bot_id;
        let thread_id = if req.thread_id.trim().is_empty() {
            DEFAULT_THREAD_ID.to_owned()
        } else {
            req.thread_id
        };
        let bot_summary = self.store.get_bot(&bot_id).await?;
        let spec = bot_summary.spec;

        let cancel = CancellationToken::new();
        {
            let mut active = self.active_cancels.lock().await;
            if active.contains_key(&bot_id) {
                return Err(CovenError::Busy(bot_id.to_string()));
            }
            active.insert(bot_id.clone(), cancel.clone());
        }
        let _active_guard = ActiveTurnCleanup {
            roster: self,
            bot_id: bot_id.clone(),
        };

        self.set_and_emit_presence(&bot_id, BotPresence::Working)
            .await?;
        let _ = self.event_tx.send(BotTurnEvent::TurnStarted {
            bot_id: bot_id.clone(),
            thread_id: thread_id.clone(),
            unattended: req.unattended,
        });

        let turn_res = self
            .execute_turn_inner(TurnExecParams {
                spec: &spec,
                thread_id: &thread_id,
                user_text: &req.user_text,
                unattended: req.unattended,
                approval_override: req.approval,
                callbacks_override: req.callbacks,
                resume_user: req.resume_user,
                cancel,
            })
            .await;

        self.active_cancels.lock().await.remove(&bot_id);

        match turn_res {
            Ok(outcome) => Ok(outcome),
            Err(err) => {
                let fallback_presence = match &err {
                    CovenError::Cancelled => BotPresence::Idle,
                    other => BotPresence::Errored {
                        message: sanitize_error_message(&other.to_string()),
                    },
                };
                let _ = self.set_and_emit_presence(&bot_id, fallback_presence).await;
                let _ = self.vm_manager.park_after_turn(&bot_id, false).await;
                Err(err)
            }
        }
    }
}
