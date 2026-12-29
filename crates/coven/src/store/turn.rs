use super::*;

impl BotStore {
    /// Opens or initializes a WAL-mode SQLite database at `path` with `0600` file permissions on Unix.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self> {
        let db_path = path.as_ref().to_path_buf();
        let path_for_open = db_path.clone();

        let conn = tokio::task::spawn_blocking(move || -> Result<Connection> {
            if let Some(parent) = path_for_open.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }

            #[cfg(unix)]
            {
                use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
                let _ = fs::OpenOptions::new()
                    .create(true)
                    .write(true)
                    .truncate(false)
                    .mode(0o600)
                    .open(&path_for_open)?;
                fs::set_permissions(&path_for_open, fs::Permissions::from_mode(0o600))?;
            }

            let conn = Connection::open(&path_for_open)
                .map_err(|err| CovenError::Database(err.to_string()))?;
            conn.execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA synchronous = NORMAL;
                 PRAGMA foreign_keys = ON;
                 PRAGMA busy_timeout = 5000;",
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;
            conn.execute_batch(SCHEMA_SQL)
                .map_err(|err| CovenError::Database(err.to_string()))?;

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&path_for_open, fs::Permissions::from_mode(0o600))?;
                for suffix in ["-wal", "-shm"] {
                    let mut sidecar = path_for_open.as_os_str().to_os_string();
                    sidecar.push(suffix);
                    let sidecar_path = PathBuf::from(sidecar);
                    if sidecar_path.exists() {
                        let _ =
                            fs::set_permissions(&sidecar_path, fs::Permissions::from_mode(0o600));
                    }
                }
            }

            Ok(conn)
        })
        .await
        .map_err(|err| CovenError::Database(format!("join error opening store: {err}")))??;

        Ok(Self {
            db_path,
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Returns the filesystem path to the SQLite database file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.db_path
    }

    pub(super) async fn run_db<F, T>(&self, op: F) -> Result<T>
    where
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let conn = Arc::clone(&self.conn);
        tokio::task::spawn_blocking(move || {
            let mut guard = match conn.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            op(&mut guard)
        })
        .await
        .map_err(|err| CovenError::Database(format!("db worker panicked: {err}")))?
    }

    /// Lists all persisted bots ordered by `bot_id`.
    pub async fn list_bots(&self) -> Result<Vec<BotSummary>> {
        self.run_db(move |conn| {
            let mut stmt = conn
                .prepare(
                    "SELECT b.spec_json, b.presence_json, b.created_at_unix, b.updated_at_unix,
                            s.snapshot_id, w.wake_unix
                     FROM bots b
                     LEFT JOIN bot_snapshots s ON s.bot_id = b.bot_id
                     LEFT JOIN bot_wakes w ON w.bot_id = b.bot_id
                     ORDER BY b.bot_id ASC",
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;

            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, i64>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, Option<String>>(4)?,
                        row.get::<_, Option<i64>>(5)?,
                    ))
                })
                .map_err(|err| CovenError::Database(err.to_string()))?;

            let mut summaries = Vec::new();
            for row in rows {
                let (spec_json, presence_json, created_at, updated_at, snapshot_id, wake_unix) =
                    row.map_err(|err| CovenError::Database(err.to_string()))?;
                summaries.push(BotSummary {
                    spec: serde_json::from_str(&spec_json)?,
                    presence: serde_json::from_str(&presence_json)?,
                    active_session_id: None,
                    latest_snapshot_id: snapshot_id,
                    next_wake_unix: wake_unix.map(|v| v.max(0) as u64),
                    created_at_unix: created_at.max(0) as u64,
                    updated_at_unix: updated_at.max(0) as u64,
                });
            }
            Ok(summaries)
        })
        .await
    }

    /// Persists UI-friendly [`TranscriptEntry`] rows and replaces the thread's scrubbed [`ChatMessage`]
    /// continuation transcript in `bot_messages` (never storing `data:image/` base64 payloads!).
    pub async fn save_turn_transcript(
        &self,
        bot_id: &BotId,
        thread_id: &str,
        title: &str,
        new_entries: &[TranscriptEntry],
        transcript: &[ChatMessage],
    ) -> Result<()> {
        let id = bot_id.clone();
        let thread = thread_id.to_owned();
        let thread_title = title.to_owned();
        let entries = new_entries.to_vec();
        let scrubbed = scrub_transcript_images_for_storage(transcript);

        self.run_db(move |conn| {
            let now = now_unix();
            let tx = conn
                .transaction()
                .map_err(|err| CovenError::Database(err.to_string()))?;

            tx.execute(
                "INSERT INTO bot_threads (bot_id, thread_id, title, created_at_unix, updated_at_unix)
                 VALUES (?1, ?2, ?3, ?4, ?5)
                 ON CONFLICT(bot_id, thread_id) DO UPDATE SET updated_at_unix = excluded.updated_at_unix",
                params![id.as_str(), thread, thread_title, now as i64, now as i64],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;

            // Keep existing UI entry rows (`entry_json IS NOT NULL`) and append the new UI entries.
            let max_entry_seq: i64 = tx
                .query_row(
                    "SELECT COALESCE(MAX(seq), 0) FROM bot_messages
                     WHERE bot_id = ?1 AND thread_id = ?2 AND entry_json IS NOT NULL",
                    params![id.as_str(), thread],
                    |row| row.get(0),
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;

            for (offset, entry) in entries.iter().enumerate() {
                let entry_json = serde_json::to_string(entry)?;
                let seq = max_entry_seq + (offset as i64) + 1;
                tx.execute(
                    "INSERT INTO bot_messages (bot_id, thread_id, seq, entry_json, chat_message_json, created_at_unix)
                     VALUES (?1, ?2, ?3, ?4, NULL, ?5)",
                    params![id.as_str(), thread, seq, entry_json, entry.created_at_unix as i64],
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            }

            // Replace scrubbed `ChatMessage` continuation rows atomically so `jig` turn continuation stays exact.
            tx.execute(
                "DELETE FROM bot_messages
                 WHERE bot_id = ?1 AND thread_id = ?2 AND chat_message_json IS NOT NULL",
                params![id.as_str(), thread],
            )
            .map_err(|err| CovenError::Database(err.to_string()))?;

            for (idx, msg) in scrubbed.iter().enumerate() {
                let msg_json = serde_json::to_string(msg)?;
                tx.execute(
                    "INSERT INTO bot_messages (bot_id, thread_id, seq, entry_json, chat_message_json, created_at_unix)
                     VALUES (?1, ?2, ?3, NULL, ?4, ?5)",
                    params![id.as_str(), thread, idx as i64, msg_json, now as i64],
                )
                .map_err(|err| CovenError::Database(err.to_string()))?;
            }

            tx.commit()
                .map_err(|err| CovenError::Database(err.to_string()))?;
            Ok(())
        })
        .await
    }
}
