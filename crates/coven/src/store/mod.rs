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

mod bot_presence;
mod snapshot_allow;
mod turn;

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

pub(crate) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests;
