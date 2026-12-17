//! SQLite WAL persistence store (`BotStore`) with `0600` Unix permissions and `spawn_blocking` isolation.

// std
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

// external crates
use coven_tools::{REQUEST_HUMAN_TAKEOVER_TOOL, scrub_transcript_images_for_storage};
use rusqlite::{Connection, OptionalExtension, params};
use superglue::openai::ChatMessage;

// local crate
use crate::error::{CovenError, Result};
use crate::spec::{
    BotId, BotPresence, BotSpec, BotSummary, ScheduledWake, TranscriptEntry, TranscriptRole,
};

const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS bots (
    bot_id TEXT PRIMARY KEY,
    spec_json TEXT NOT NULL,
    presence_json TEXT NOT NULL,
    created_at_unix INTEGER NOT NULL,
    updated_at_unix INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS bot_threads (
    bot_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at_unix INTEGER NOT NULL,
    updated_at_unix INTEGER NOT NULL,
    PRIMARY KEY (bot_id, thread_id),
    FOREIGN KEY (bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS bot_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    bot_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    entry_json TEXT,
    chat_message_json TEXT,
    created_at_unix INTEGER NOT NULL,
    FOREIGN KEY (bot_id, thread_id) REFERENCES bot_threads(bot_id, thread_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_bot_messages_thread_seq
    ON bot_messages(bot_id, thread_id, seq, id);

CREATE TABLE IF NOT EXISTS bot_snapshots (
    bot_id TEXT PRIMARY KEY,
    snapshot_id TEXT NOT NULL,
    created_at_unix INTEGER NOT NULL,
    FOREIGN KEY (bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS bot_allow_rules (
    bot_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    resource TEXT NOT NULL,
    created_at_unix INTEGER NOT NULL,
    PRIMARY KEY (bot_id, tool_name, resource),
    FOREIGN KEY (bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS bot_wakes (
    bot_id TEXT PRIMARY KEY,
    wake_unix INTEGER NOT NULL,
    note TEXT NOT NULL,
    created_at_unix INTEGER NOT NULL,
    FOREIGN KEY (bot_id) REFERENCES bots(bot_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_bot_wakes_due
    ON bot_wakes(wake_unix);
"#;

/// Returns `true` if `(tool_name, resource)` is forbidden from persistent `AllowAlways` storage.
#[must_use]
pub fn is_allow_always_forbidden(tool_name: &str, resource: &str) -> bool {
    tool_name == REQUEST_HUMAN_TAKEOVER_TOOL || resource.starts_with("credential://")
}

/// Async-friendly SQLite WAL store for Coven bots, transcripts, snapshots, allow rules, and wake timers.
#[derive(Clone)]
pub struct BotStore {
    db_path: PathBuf,
    conn: Arc<Mutex<Connection>>,
}

impl std::fmt::Debug for BotStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BotStore")
            .field("db_path", &self.db_path)
            .finish()
    }
}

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

    async fn run_db<F, T>(&self, op: F) -> Result<T>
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

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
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
    async fn clear_thread_drops_saved_messages()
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
}
