use super::*;

impl BotStore {
    /// Saves or replaces the latest microVM snapshot ID for a `Coding` bot.
    pub async fn save_snapshot(&self, bot_id: &BotId, snapshot_id: &str) -> Result<()> {
        let id = bot_id.clone();
        let snap = snapshot_id.to_owned();
        self.run_db(move |conn| {
            let now = now_unix();
            conn.execute(
                "INSERT INTO bot_snapshots (bot_id, snapshot_id, created_at_unix)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(bot_id) DO UPDATE SET
                     snapshot_id = excluded.snapshot_id,
                     created_at_unix = excluded.created_at_unix",
                params![id.as_str(), snap, now as i64],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(())
        })
        .await
    }

    /// Reads the saved microVM snapshot ID for `bot_id`, if any.
    pub async fn get_snapshot(&self, bot_id: &BotId) -> Result<Option<String>> {
        let id = bot_id.clone();
        self.run_db(move |conn| {
            conn.query_row(
                "SELECT snapshot_id FROM bot_snapshots WHERE bot_id = ?1",
                params![id.as_str()],
                |row| row.get::<_, String>(0),
            )
            .optional()
            .map_err(|err| CovenError::Database(err.to_string()))
        })
        .await
    }

    /// Deletes any saved microVM snapshot ID for `bot_id`.
    pub async fn clear_snapshot(&self, bot_id: &BotId) -> Result<()> {
        let id = bot_id.clone();
        self.run_db(move |conn| {
            conn.execute(
                "DELETE FROM bot_snapshots WHERE bot_id = ?1",
                params![id.as_str()],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(())
        })
        .await
    }

    /// Persists an `AllowAlways` rule for `(bot_id, tool_name, resource)`.
    ///
    /// Security invariant: returns `Ok(false)` without saving whenever `resource` starts with
    /// `"credential://"` or `tool_name == "request_human_takeover"`.
    pub async fn save_allow_rule(
        &self,
        bot_id: &BotId,
        tool_name: &str,
        resource: &str,
    ) -> Result<bool> {
        if is_allow_always_forbidden(tool_name, resource) {
            return Ok(false);
        }
        let id = bot_id.clone();
        let tool = tool_name.to_owned();
        let res = resource.to_owned();
        self.run_db(move |conn| {
            let now = now_unix();
            conn.execute(
                "INSERT OR REPLACE INTO bot_allow_rules (bot_id, tool_name, resource, created_at_unix)
                 VALUES (?1, ?2, ?3, ?4)",
                params![id.as_str(), tool, res, now as i64],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(true)
        })
        .await
    }

    /// Checks whether a persisted `AllowAlways` rule exists for `(bot_id, tool_name, resource)`.
    ///
    /// Always returns `Ok(false)` for `credential://` resources and `request_human_takeover`.
    pub async fn has_allow_rule(
        &self,
        bot_id: &BotId,
        tool_name: &str,
        resource: &str,
    ) -> Result<bool> {
        if is_allow_always_forbidden(tool_name, resource) {
            return Ok(false);
        }
        let id = bot_id.clone();
        let tool = tool_name.to_owned();
        let res = resource.to_owned();
        self.run_db(move |conn| {
            let exists = conn
                .query_row(
                    "SELECT 1 FROM bot_allow_rules
                     WHERE bot_id = ?1 AND tool_name = ?2 AND resource = ?3",
                    params![id.as_str(), tool, res],
                    |_| Ok(()),
                )
                .optional()
                .map_err(|err| CovenError::Database(err.to_string()))?
                .is_some();
            Ok(exists)
        })
        .await
    }

    /// Schedules or replaces an unattended self-wake timer for `bot_id`.
    pub async fn schedule_wake(&self, bot_id: &BotId, wake_unix: u64, note: &str) -> Result<()> {
        let id = bot_id.clone();
        let wake_note = note.to_owned();
        self.run_db(move |conn| {
            let now = now_unix();
            conn.execute(
                "INSERT INTO bot_wakes (bot_id, wake_unix, note, created_at_unix)
                 VALUES (?1, ?2, ?3, ?4)
                 ON CONFLICT(bot_id) DO UPDATE SET
                     wake_unix = excluded.wake_unix,
                     note = excluded.note,
                     created_at_unix = excluded.created_at_unix",
                params![id.as_str(), wake_unix as i64, wake_note, now as i64],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(())
        })
        .await
    }

    /// Cancels any pending wake timer for `bot_id`.
    pub async fn cancel_wake(&self, bot_id: &BotId) -> Result<()> {
        let id = bot_id.clone();
        self.run_db(move |conn| {
            conn.execute(
                "DELETE FROM bot_wakes WHERE bot_id = ?1",
                params![id.as_str()],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(())
        })
        .await
    }

    /// Queries any pending scheduled wake timer for `bot_id` without claiming it.
    pub async fn get_scheduled_wake(&self, bot_id: &BotId) -> Result<Option<ScheduledWake>> {
        let id = bot_id.clone();
        self.run_db(move |conn| {
            let row = conn
                .query_row(
                    "SELECT wake_unix, note FROM bot_wakes WHERE bot_id = ?1",
                    params![id.as_str()],
                    |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)),
                )
                .optional()
                .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(row.map(|(wake_ts, note)| ScheduledWake {
                bot_id: id,
                wake_unix: wake_ts.max(0) as u64,
                note,
            }))
        })
        .await
    }

    /// Atomically claims and removes all wake timers with `wake_unix <= now_cutoff_unix`.
    pub async fn claim_due_wakes(&self, now_cutoff_unix: u64) -> Result<Vec<ScheduledWake>> {
        self.run_db(move |conn| {
            let tx = conn
                .transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)
                .map_err(|err| CovenError::Database(err.to_string()))?;

            let due = {
                let mut stmt = tx
                    .prepare(
                        "SELECT bot_id, wake_unix, note FROM bot_wakes
                         WHERE wake_unix <= ?1
                         ORDER BY wake_unix ASC, bot_id ASC",
                    )
                    .map_err(|err| CovenError::Database(err.to_string()))?;
                let rows = stmt
                    .query_map(params![now_cutoff_unix as i64], |row| {
                        Ok((
                            row.get::<_, String>(0)?,
                            row.get::<_, i64>(1)?,
                            row.get::<_, String>(2)?,
                        ))
                    })
                    .map_err(|err| CovenError::Database(err.to_string()))?;

                let mut out = Vec::new();
                for row in rows {
                    let (raw_id, wake_ts, note) =
                        row.map_err(|err| CovenError::Database(err.to_string()))?;
                    out.push(ScheduledWake {
                        bot_id: BotId::new(raw_id)?,
                        wake_unix: wake_ts.max(0) as u64,
                        note,
                    });
                }
                out
            };

            for item in &due {
                tx.execute(
                    "DELETE FROM bot_wakes WHERE bot_id = ?1",
                    params![item.bot_id.as_str()],
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            }

            tx.commit()
                .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(due)
        })
        .await
    }
}
