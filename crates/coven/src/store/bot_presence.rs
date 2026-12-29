use super::*;

impl BotStore {
    /// Creates a new bot record with initial [`BotPresence::Idle`].
    pub async fn create_bot(&self, spec: &BotSpec) -> Result<BotSummary> {
        spec.validate()?;
        let spec_clone = spec.clone();
        self.run_db(move |conn| {
            let now = now_unix();
            let spec_json = serde_json::to_string(&spec_clone)?;
            let presence = BotPresence::Idle;
            let presence_json = serde_json::to_string(&presence)?;

            let inserted = conn
                .execute(
                    "INSERT OR IGNORE INTO bots (bot_id, spec_json, presence_json, created_at_unix, updated_at_unix)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![spec_clone.id.as_str(), spec_json, presence_json, now as i64, now as i64],
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            if inserted == 0 {
                return Err(CovenError::AlreadyExists(format!(
                    "bot '{}' already exists",
                    spec_clone.id
                )));
            }

            Ok(BotSummary {
                spec: spec_clone,
                presence,
                active_session_id: None,
                latest_snapshot_id: None,
                next_wake_unix: None,
                created_at_unix: now,
                updated_at_unix: now,
            })
        })
        .await
    }

    /// Updates an existing bot's [`BotSpec`].
    pub async fn update_bot_spec(&self, spec: &BotSpec) -> Result<()> {
        spec.validate()?;
        let spec_clone = spec.clone();
        self.run_db(move |conn| {
            let now = now_unix();
            let spec_json = serde_json::to_string(&spec_clone)?;
            let rows = conn
                .execute(
                    "UPDATE bots SET spec_json = ?1, updated_at_unix = ?2 WHERE bot_id = ?3",
                    params![spec_json, now as i64, spec_clone.id.as_str()],
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            if rows == 0 {
                return Err(CovenError::NotFound(format!("bot '{}'", spec_clone.id)));
            }
            Ok(())
        })
        .await
    }

    /// Fetches a single bot's [`BotSummary`] by ID.
    pub async fn get_bot(&self, bot_id: &BotId) -> Result<BotSummary> {
        let id = bot_id.clone();
        self.run_db(move |conn| {
            let row = conn
                .query_row(
                    "SELECT b.spec_json, b.presence_json, b.created_at_unix, b.updated_at_unix,
                            s.snapshot_id, w.wake_unix
                     FROM bots b
                     LEFT JOIN bot_snapshots s ON s.bot_id = b.bot_id
                     LEFT JOIN bot_wakes w ON w.bot_id = b.bot_id
                     WHERE b.bot_id = ?1",
                    params![id.as_str()],
                    |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, i64>(2)?,
                            row.get::<_, i64>(3)?,
                            row.get::<_, Option<String>>(4)?,
                            row.get::<_, Option<i64>>(5)?,
                        ))
                    },
                )
                .optional()
                .map_err(|err| CovenError::Database(err.to_string()))?
                .ok_or_else(|| CovenError::NotFound(format!("bot '{id}'")))?;

            let (spec_json, presence_json, created_at, updated_at, snapshot_id, wake_unix) = row;
            let spec: BotSpec = serde_json::from_str(&spec_json)?;
            let presence: BotPresence = serde_json::from_str(&presence_json)?;
            Ok(BotSummary {
                spec,
                presence,
                active_session_id: None,
                latest_snapshot_id: snapshot_id,
                next_wake_unix: wake_unix.map(|v| v.max(0) as u64),
                created_at_unix: created_at.max(0) as u64,
                updated_at_unix: updated_at.max(0) as u64,
            })
        })
        .await
    }

    /// Deletes a bot and cascades removal of its threads, messages, snapshots, allow rules, and wakes.
    pub async fn delete_bot(&self, bot_id: &BotId) -> Result<bool> {
        let id = bot_id.clone();
        self.run_db(move |conn| {
            let deleted = conn
                .execute("DELETE FROM bots WHERE bot_id = ?1", params![id.as_str()])
                .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(deleted > 0)
        })
        .await
    }

    /// Updates the persisted [`BotPresence`] for `bot_id`.
    pub async fn set_presence(&self, bot_id: &BotId, presence: &BotPresence) -> Result<()> {
        let id = bot_id.clone();
        let presence_clone = presence.clone();
        self.run_db(move |conn| {
            let now = now_unix();
            let presence_json = serde_json::to_string(&presence_clone)?;
            let updated = conn
                .execute(
                    "UPDATE bots SET presence_json = ?1, updated_at_unix = ?2 WHERE bot_id = ?3",
                    params![presence_json, now as i64, id.as_str()],
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            if updated == 0 {
                return Err(CovenError::NotFound(format!("bot '{id}'")));
            }
            Ok(())
        })
        .await
    }

    /// Resets transient active presences (`Working`, `WaitingApproval`, `HumanTakeover`) back
    /// to [`BotPresence::Idle`] after a daemon restart when no turns are running in memory.
    pub async fn reset_stale_presences(&self) -> Result<usize> {
        self.run_db(move |conn| {
            let now = now_unix();
            let idle_json = serde_json::to_string(&BotPresence::Idle)?;
            let mut stmt = conn
                .prepare("SELECT bot_id, presence_json FROM bots")
                .map_err(|err| CovenError::Database(err.to_string()))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })
                .map_err(|err| CovenError::Database(err.to_string()))?;

            let mut stale_ids = Vec::new();
            for row in rows {
                let (bot_id, presence_json) =
                    row.map_err(|err| CovenError::Database(err.to_string()))?;
                let presence: BotPresence = serde_json::from_str(&presence_json)?;
                if matches!(
                    presence,
                    BotPresence::Working
                        | BotPresence::WaitingApproval
                        | BotPresence::HumanTakeover { .. }
                ) {
                    stale_ids.push(bot_id);
                }
            }
            drop(stmt);

            let mut reset_count = 0usize;
            for bot_id in stale_ids {
                let updated = conn
                    .execute(
                        "UPDATE bots SET presence_json = ?1, updated_at_unix = ?2 WHERE bot_id = ?3",
                        params![idle_json, now as i64, bot_id],
                    )
                    .map_err(|err| CovenError::Database(err.to_string()))?;
                reset_count += updated;
            }
            Ok(reset_count)
        })
        .await
    }

    /// Drops all saved UI entries and model transcript messages starting at `user_index`.
    pub async fn truncate_thread_before_user(
        &self,
        bot_id: &BotId,
        thread_id: &str,
        user_index: u32,
    ) -> Result<()> {
        let id = bot_id.clone();
        let thread = thread_id.to_owned();
        self.run_db(move |conn| {
            let tx = conn
                .transaction()
                .map_err(|err| CovenError::Database(err.to_string()))?;

            let entry_ids_to_delete: Vec<i64> = {
                let mut stmt = tx
                    .prepare(
                        "SELECT id, entry_json FROM bot_messages
                         WHERE bot_id = ?1 AND thread_id = ?2 AND entry_json IS NOT NULL
                         ORDER BY seq ASC, id ASC",
                    )
                    .map_err(|err| CovenError::Database(err.to_string()))?;
                let rows = stmt
                    .query_map(params![id.as_str(), thread], |row| {
                        Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                    })
                    .map_err(|err| CovenError::Database(err.to_string()))?;
                let mut seen = 0u32;
                let mut cutting = false;
                let mut drop_ids = Vec::new();
                for row in rows {
                    let (row_id, raw) = row.map_err(|err| CovenError::Database(err.to_string()))?;
                    if cutting {
                        drop_ids.push(row_id);
                        continue;
                    }
                    let entry: TranscriptEntry = serde_json::from_str(&raw)?;
                    if entry.role == TranscriptRole::User {
                        if seen == user_index {
                            cutting = true;
                            drop_ids.push(row_id);
                        } else {
                            seen = seen.saturating_add(1);
                        }
                    }
                }
                drop_ids
            };
            for row_id in entry_ids_to_delete {
                tx.execute("DELETE FROM bot_messages WHERE id = ?1", params![row_id])
                    .map_err(|err| CovenError::Database(err.to_string()))?;
            }

            let chat_ids_to_delete: Vec<i64> = {
                let mut stmt = tx
                    .prepare(
                        "SELECT id, chat_message_json FROM bot_messages
                         WHERE bot_id = ?1 AND thread_id = ?2 AND chat_message_json IS NOT NULL
                         ORDER BY seq ASC, id ASC",
                    )
                    .map_err(|err| CovenError::Database(err.to_string()))?;
                let rows = stmt
                    .query_map(params![id.as_str(), thread], |row| {
                        Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                    })
                    .map_err(|err| CovenError::Database(err.to_string()))?;
                let mut seen = 0u32;
                let mut cutting = false;
                let mut drop_ids = Vec::new();
                for row in rows {
                    let (row_id, raw) = row.map_err(|err| CovenError::Database(err.to_string()))?;
                    if cutting {
                        drop_ids.push(row_id);
                        continue;
                    }
                    let msg: ChatMessage = serde_json::from_str(&raw)?;
                    if msg.role == "user" {
                        if seen == user_index {
                            cutting = true;
                            drop_ids.push(row_id);
                        } else {
                            seen = seen.saturating_add(1);
                        }
                    }
                }
                drop_ids
            };
            for row_id in chat_ids_to_delete {
                tx.execute("DELETE FROM bot_messages WHERE id = ?1", params![row_id])
                    .map_err(|err| CovenError::Database(err.to_string()))?;
            }

            tx.commit()
                .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(())
        })
        .await
    }

    /// Deletes every saved message for one bot thread. The bot row stays.
    pub async fn clear_thread(&self, bot_id: &BotId, thread_id: &str) -> Result<()> {
        let id = bot_id.clone();
        let thread = thread_id.to_owned();
        self.run_db(move |conn| {
            conn.execute(
                "DELETE FROM bot_messages WHERE bot_id = ?1 AND thread_id = ?2",
                params![id.as_str(), thread],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(())
        })
        .await
    }

    /// Loads UI-friendly [`TranscriptEntry`] rows for `(bot_id, thread_id)` in chronological order.
    pub async fn load_thread_entries(
        &self,
        bot_id: &BotId,
        thread_id: &str,
    ) -> Result<Vec<TranscriptEntry>> {
        let id = bot_id.clone();
        let thread = thread_id.to_owned();
        self.run_db(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT entry_json FROM bot_messages
                     WHERE bot_id = ?1 AND thread_id = ?2 AND entry_json IS NOT NULL
                     ORDER BY seq ASC, id ASC",
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            let rows = stmt
                .query_map(params![id.as_str(), thread], |row| row.get::<_, String>(0))
                .map_err(|err| CovenError::Database(err.to_string()))?;

            let mut entries = Vec::new();
            for row in rows {
                let raw = row.map_err(|err| CovenError::Database(err.to_string()))?;
                entries.push(serde_json::from_str(&raw)?);
            }
            Ok(entries)
        })
        .await
    }

    /// Loads scrubbed [`ChatMessage`] rows for `(bot_id, thread_id)` to resume `jig` turns.
    pub async fn load_thread_transcript(
        &self,
        bot_id: &BotId,
        thread_id: &str,
    ) -> Result<Vec<ChatMessage>> {
        let id = bot_id.clone();
        let thread = thread_id.to_owned();
        self.run_db(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT chat_message_json FROM bot_messages
                     WHERE bot_id = ?1 AND thread_id = ?2 AND chat_message_json IS NOT NULL
                     ORDER BY seq ASC, id ASC",
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            let rows = stmt
                .query_map(params![id.as_str(), thread], |row| row.get::<_, String>(0))
                .map_err(|err| CovenError::Database(err.to_string()))?;

            let mut messages = Vec::new();
            for row in rows {
                let raw = row.map_err(|err| CovenError::Database(err.to_string()))?;
                messages.push(serde_json::from_str(&raw)?);
            }
            Ok(messages)
        })
        .await
    }
}
