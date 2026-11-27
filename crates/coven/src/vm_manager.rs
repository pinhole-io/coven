//! Per-bot `kevin::Session` lease manager (`VmLeaseManager`) handling snapshot/restore for
//! `Coding` bots, pause/resume/terminate (never snapshotting!) for `Browser`/`Hybrid` profile
//! bots, and race-free interactive human takeover release notifications.

// std
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

// external crates
use async_trait::async_trait;
use coven_tools::VmSessionProvider;
use kevin::{Client, ErrorCode, LiveView, Recording, Session, SnapshotId};
use tokio::sync::{Mutex, Notify, watch};
use tokio_util::sync::CancellationToken;

// local crate
use crate::error::{CovenError, Result};
use crate::spec::{BotId, BotSpec, VmMode};
use crate::store::BotStore;

/// Default microVM session TTL requested from `kevind` (`12 hours`).
pub const DEFAULT_VM_LEASE_TTL: Duration = Duration::from_secs(12 * 3600);

#[derive(Clone)]
struct LeasedBotSession {
    session: Session,
    spec: BotSpec,
    paused: bool,
}

#[derive(Clone)]
struct TakeoverSignal {
    notify: Arc<Notify>,
    state_tx: watch::Sender<(bool, u64)>,
}

impl TakeoverSignal {
    fn new() -> Self {
        let (state_tx, _) = watch::channel((false, 0u64));
        Self {
            notify: Arc::new(Notify::new()),
            state_tx,
        }
    }

    fn mark_active(&self) {
        self.state_tx.send_modify(|(active, _epoch)| {
            *active = true;
        });
    }

    fn mark_released(&self) {
        self.state_tx.send_modify(|(active, epoch)| {
            *active = false;
            *epoch = epoch.wrapping_add(1);
        });
        self.notify.notify_waiters();
    }
}

/// Manages per-`BotId` [`kevin::Session`] leases, snapshot/pause parking, and live-view takeover signals.
pub struct VmLeaseManager {
    client: Client,
    store: BotStore,
    ttl: Duration,
    bot_locks: Mutex<HashMap<BotId, Arc<Mutex<()>>>>,
    leases: Mutex<HashMap<BotId, LeasedBotSession>>,
    takeovers: Mutex<HashMap<BotId, TakeoverSignal>>,
}

impl VmLeaseManager {
    /// Creates a [`VmLeaseManager`] with [`DEFAULT_VM_LEASE_TTL`] (`12 hours`).
    #[must_use]
    pub fn new(client: Client, store: BotStore) -> Self {
        Self::with_ttl(client, store, DEFAULT_VM_LEASE_TTL)
    }

    /// Creates a [`VmLeaseManager`] with an explicit session `ttl`.
    #[must_use]
    pub fn with_ttl(client: Client, store: BotStore, ttl: Duration) -> Self {
        Self {
            client,
            store,
            ttl,
            bot_locks: Mutex::new(HashMap::new()),
            leases: Mutex::new(HashMap::new()),
            takeovers: Mutex::new(HashMap::new()),
        }
    }

    /// Returns the underlying `kevin::Client`.
    #[must_use]
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Returns the configured session lease TTL.
    #[must_use]
    pub const fn ttl(&self) -> Duration {
        self.ttl
    }

    async fn bot_lock(&self, bot_id: &BotId) -> Arc<Mutex<()>> {
        let mut map = self.bot_locks.lock().await;
        Arc::clone(
            map.entry(bot_id.clone())
                .or_insert_with(|| Arc::new(Mutex::new(()))),
        )
    }

    async fn takeover_signal(&self, bot_id: &BotId) -> TakeoverSignal {
        let mut map = self.takeovers.lock().await;
        map.entry(bot_id.clone())
            .or_insert_with(TakeoverSignal::new)
            .clone()
    }

    /// Returns the active [`Session`] ID for `bot_id` if currently leased in memory.
    pub async fn active_session_id(&self, bot_id: &BotId) -> Option<String> {
        let leases = self.leases.lock().await;
        leases
            .get(bot_id)
            .map(|entry| entry.session.id().as_str().to_owned())
    }

    /// Returns the active [`Session`] handle if currently leased in memory.
    pub async fn current_session(&self, bot_id: &BotId) -> Option<Session> {
        let leases = self.leases.lock().await;
        leases.get(bot_id).map(|entry| entry.session.clone())
    }

    /// Lazily ensures a running [`Session`] for `spec`:
    /// - Resumes a paused session in place.
    /// - Restores from saved `SnapshotId` for `VmMode::Coding` (falling back to `create` on `NotFound`).
    /// - Creates a fresh session matching `spec` otherwise.
    pub async fn ensure_session(&self, spec: &BotSpec) -> Result<Session> {
        spec.validate()?;
        let lock = self.bot_lock(&spec.id).await;
        let _bot_guard = lock.lock().await;

        let existing = { self.leases.lock().await.get(&spec.id).cloned() };
        if let Some(mut entry) = existing {
            if entry.paused {
                match entry.session.resume().await {
                    Ok(()) => {
                        entry.paused = false;
                        entry.spec = spec.clone();
                        let sess = entry.session.clone();
                        self.leases.lock().await.insert(spec.id.clone(), entry);
                        return Ok(sess);
                    }
                    Err(err) if err.code() == ErrorCode::NotFound => {
                        self.leases.lock().await.remove(&spec.id);
                    }
                    Err(err) => return Err(CovenError::Vm(err)),
                }
            } else {
                match entry.session.ping().await {
                    Ok(_) => return Ok(entry.session),
                    Err(err) if err.code() == ErrorCode::NotFound => {
                        self.leases.lock().await.remove(&spec.id);
                    }
                    Err(err) => return Err(CovenError::Vm(err)),
                }
            }
        }

        // For headless Coding bots without a profile, try restoring from snapshot first.
        if spec.vm_mode == VmMode::Coding
            && spec.profile_id.is_none()
            && let Some(raw_snap) = self.store.get_snapshot(&spec.id).await?
        {
            match SnapshotId::parse(raw_snap) {
                Ok(snap_id) => {
                    match self
                        .client
                        .sessions()
                        .restore_with(&snap_id, self.ttl, None, Recording::none())
                        .await
                    {
                        Ok(restored) => {
                            self.leases.lock().await.insert(
                                spec.id.clone(),
                                LeasedBotSession {
                                    session: restored.clone(),
                                    spec: spec.clone(),
                                    paused: false,
                                },
                            );
                            return Ok(restored);
                        }
                        Err(err) if err.code() == ErrorCode::NotFound => {
                            self.store.clear_snapshot(&spec.id).await?;
                        }
                        Err(err) => return Err(CovenError::Vm(err)),
                    }
                }
                Err(_) => {
                    self.store.clear_snapshot(&spec.id).await?;
                }
            }
        }

        let created = self
            .client
            .sessions()
            .create(spec.to_session_spec(self.ttl)?)
            .await?;
        self.leases.lock().await.insert(
            spec.id.clone(),
            LeasedBotSession {
                session: created.clone(),
                spec: spec.clone(),
                paused: false,
            },
        );
        Ok(created)
    }

    /// Wraps this manager and `spec` as a [`VmSessionProvider`] for `coven-tools`.
    #[must_use]
    pub fn provider_for(self: &Arc<Self>, spec: BotSpec) -> Arc<dyn VmSessionProvider> {
        Arc::new(ManagedVmProvider {
            manager: Arc::clone(self),
            spec,
        })
    }

    /// Parks or tears down a bot's active microVM after a turn finishes:
    /// - `VmMode::Coding` (no `profile_id`): when `long_sleep`, snapshots memory/disk, saves `SnapshotId`
    ///   in [`BotStore`], and terminates the VM; otherwise keeps the session warm.
    /// - `VmMode::Browser` / `VmMode::Hybrid` (especially with `profile_id.is_some()`): **never** calls
    ///   `snapshot()`; pauses vCPUs when `!long_sleep` (resuming on next turn) and terminates when
    ///   `long_sleep` so `kevind` cleanly unmounts and re-encrypts `/run/profile`.
    pub async fn park_after_turn(&self, bot_id: &BotId, long_sleep: bool) -> Result<()> {
        let lock = self.bot_lock(bot_id).await;
        let _bot_guard = lock.lock().await;

        let Some(mut entry) = self.leases.lock().await.get(bot_id).cloned() else {
            return Ok(());
        };

        match entry.spec.vm_mode {
            VmMode::Coding if entry.spec.profile_id.is_none() => {
                if long_sleep {
                    let snap_id = entry.session.snapshot().await?;
                    self.store.save_snapshot(bot_id, snap_id.as_str()).await?;
                    entry.session.terminate().await?;
                    self.leases.lock().await.remove(bot_id);
                }
            }
            VmMode::Coding | VmMode::Browser | VmMode::Hybrid => {
                if long_sleep {
                    entry.session.terminate().await?;
                    self.leases.lock().await.remove(bot_id);
                } else if !entry.paused {
                    entry.session.pause().await?;
                    entry.paused = true;
                    self.leases.lock().await.insert(bot_id.clone(), entry);
                }
            }
        }
        Ok(())
    }

    /// Terminates and removes any active VM lease for `bot_id`.
    pub async fn terminate_bot_session(&self, bot_id: &BotId) -> Result<()> {
        let lock = self.bot_lock(bot_id).await;
        let _bot_guard = lock.lock().await;
        let removed = self.leases.lock().await.remove(bot_id);
        if let Some(entry) = removed {
            entry.session.terminate().await?;
        }
        Ok(())
    }

    /// Mints a view-only or interactive live-view token for `bot_id`, booting or resuming its VM if needed.
    pub async fn open_live_view(&self, bot_id: &BotId, interactive: bool) -> Result<LiveView> {
        let summary = self.store.get_bot(bot_id).await?;
        let session = self.ensure_session(&summary.spec).await?;
        let mut builder = session.live_view().ttl(Duration::from_secs(900));
        if interactive {
            self.mark_takeover_requested(bot_id).await;
            builder = builder.interactive();
        } else {
            builder = builder.view_only();
        }
        Ok(builder.create().await?)
    }

    /// Marks interactive takeover active on `bot_id` prior to invoking host takeover callbacks.
    pub async fn mark_takeover_requested(&self, bot_id: &BotId) {
        let sig = self.takeover_signal(bot_id).await;
        sig.mark_active();
    }

    /// Releases human interactive control on `kevind` and wakes all waiters blocked on takeover release.
    pub async fn release_takeover(&self, bot_id: &BotId) -> Result<()> {
        if let Some(session) = self.current_session(bot_id).await {
            session.release_human_control().await?;
        }
        let sig = self.takeover_signal(bot_id).await;
        sig.mark_released();
        Ok(())
    }

    /// Awaits human takeover release for `bot_id` (race-free even when `release_takeover` ran inside
    /// `on_takeover_requested`) or aborts when `cancel` fires.
    pub async fn wait_for_takeover_release(
        &self,
        bot_id: &BotId,
        cancel: CancellationToken,
        require_epoch_advance_when_inactive: bool,
    ) -> std::result::Result<(), String> {
        let sig = self.takeover_signal(bot_id).await;
        let mut rx = sig.state_tx.subscribe();
        let (was_active, start_epoch) = *rx.borrow_and_update();

        if !was_active && !require_epoch_advance_when_inactive {
            return Ok(());
        }

        loop {
            let notified = sig.notify.notified();
            tokio::select! {
                biased;
                () = cancel.cancelled() => {
                    return Err("turn cancelled while waiting for human takeover release".to_owned());
                }
                changed = rx.changed() => {
                    if changed.is_err() {
                        return Ok(());
                    }
                    let (active, epoch) = *rx.borrow_and_update();
                    if !active && (was_active || epoch != start_epoch) {
                        return Ok(());
                    }
                }
                () = notified => {
                    let (active, epoch) = *rx.borrow_and_update();
                    if !active && (was_active || epoch != start_epoch) {
                        return Ok(());
                    }
                }
            }
        }
    }
}

struct ManagedVmProvider {
    manager: Arc<VmLeaseManager>,
    spec: BotSpec,
}

#[async_trait]
impl VmSessionProvider for ManagedVmProvider {
    async fn ensure_session(&self) -> kevin::Result<Session> {
        self.manager
            .ensure_session(&self.spec)
            .await
            .map_err(|err| match err {
                CovenError::Vm(vm_err) => vm_err,
                other => kevin::Error::new(kevin::ErrorCode::Internal, other.to_string(), false),
            })
    }

    async fn current_session(&self) -> Option<Session> {
        self.manager.current_session(&self.spec.id).await
    }
}

#[cfg(test)]
mod tests {
    use kevin::testing::MockServer;

    use super::*;

    type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

    #[tokio::test]
    async fn coding_bot_snapshots_and_restores_on_long_sleep() -> TestResult {
        let mock = MockServer::start().await;
        let tmp = tempfile::tempdir()?;
        let store = BotStore::open(tmp.path().join("bots.db")).await?;
        let manager = VmLeaseManager::new(mock.client(), store.clone());

        let bot_id = BotId::new("coder-alpha")?;
        let spec = BotSpec::new(bot_id.clone(), "Coder Alpha", VmMode::Coding);
        store.create_bot(&spec).await?;

        let sess1 = manager.ensure_session(&spec).await?;
        let sess1_id = sess1.id().clone();
        sess1
            .files()
            .write("/workspace/state.txt", b"persisted-across-snapshot")
            .await?;

        // Long sleep -> snapshot + save snapshot_id + terminate VM.
        manager.park_after_turn(&bot_id, true).await?;
        assert!(manager.current_session(&bot_id).await.is_none());
        let saved_snap = store
            .get_snapshot(&bot_id)
            .await?
            .ok_or("snapshot missing")?;
        assert!(!saved_snap.is_empty());

        // Next wake -> restores from snapshot with file intact!
        let sess2 = manager.ensure_session(&spec).await?;
        assert_ne!(sess2.id(), &sess1_id);
        let data = sess2.files().read("/workspace/state.txt").await?;
        assert_eq!(&data[..], b"persisted-across-snapshot");
        Ok(())
    }

    #[tokio::test]
    async fn browser_profile_bot_never_snapshots_pauses_short_and_terminates_long() -> TestResult {
        let mock = MockServer::start().await;
        let tmp = tempfile::tempdir()?;
        let store = BotStore::open(tmp.path().join("bots.db")).await?;
        let manager = VmLeaseManager::new(mock.client(), store.clone());

        let bot_id = BotId::new("browser-alpha")?;
        let spec = BotSpec::new(bot_id.clone(), "Browser Alpha", VmMode::Browser)
            .with_profile_id("prof-alpha");
        store.create_bot(&spec).await?;

        let sess1 = manager.ensure_session(&spec).await?;
        let sess1_id = sess1.id().clone();

        // Short sleep (`!long_sleep`) -> pause() in place, NEVER snapshot().
        manager.park_after_turn(&bot_id, false).await?;
        assert!(store.get_snapshot(&bot_id).await?.is_none());

        // Next turn -> resume() same session ID!
        let sess_resumed = manager.ensure_session(&spec).await?;
        assert_eq!(sess_resumed.id(), &sess1_id);

        let mut events = sess_resumed.events().await?;
        let mut kinds = Vec::new();
        for _ in 0..3 {
            if let Some(ev) = events.next_event().await? {
                kinds.push(ev.kind);
            }
        }
        assert!(kinds.contains(&"session.paused".to_owned()));
        assert!(kinds.contains(&"session.resumed".to_owned()));
        assert!(!kinds.contains(&"session.snapshot".to_owned()));

        // Long sleep (`long_sleep = true`) -> terminate() so kevind re-encrypts /run/profile and releases profile lease!
        manager.park_after_turn(&bot_id, true).await?;
        assert!(manager.current_session(&bot_id).await.is_none());
        assert!(store.get_snapshot(&bot_id).await?.is_none());

        // Because the previous session was terminated cleanly, creating a new session with the same profile lease succeeds!
        let sess2 = manager.ensure_session(&spec).await?;
        assert_ne!(sess2.id(), &sess1_id);
        Ok(())
    }
}
