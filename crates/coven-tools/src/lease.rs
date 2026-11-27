//! Shared lazy microVM session lease handle for Coven tools.

// std
use std::sync::Arc;

// external crates
use async_trait::async_trait;
use kevin::{Client, Session, SessionSpec};
use tokio::sync::Mutex;

/// Async-safe provider that lazily acquires or returns the active [`kevin::Session`] for a bot.
#[async_trait]
pub trait VmSessionProvider: Send + Sync {
    /// Ensures an active, running [`Session`] is leased and returns a cloneable handle.
    async fn ensure_session(&self) -> kevin::Result<Session>;

    /// Returns the currently leased [`Session`], if one has already been acquired.
    async fn current_session(&self) -> Option<Session>;
}

/// Standalone async-safe wrapper around [`kevin::Client`] and [`Option<kevin::Session>`].
///
/// Tools hold `Arc<dyn VmSessionProvider>` so standalone callers can pass [`VmLease`]
/// directly while `coven` can supply a `VmLeaseManager`-backed provider with snapshot/restore.
#[derive(Debug, Clone)]
pub struct VmLease {
    client: Client,
    spec: SessionSpec,
    session: Arc<Mutex<Option<Session>>>,
}

impl VmLease {
    /// Creates a lazy lease that boots `spec` on the first [`VmSessionProvider::ensure_session`] call.
    #[must_use]
    pub fn new(client: Client, spec: SessionSpec) -> Self {
        Self {
            client,
            spec,
            session: Arc::new(Mutex::new(None)),
        }
    }

    /// Creates a lease pre-populated with an existing running [`Session`].
    #[must_use]
    pub fn with_session(client: Client, spec: SessionSpec, session: Session) -> Self {
        Self {
            client,
            spec,
            session: Arc::new(Mutex::new(Some(session))),
        }
    }

    /// Returns the underlying [`Client`].
    #[must_use]
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Replaces or clears the cached [`Session`] handle.
    pub async fn set_session(&self, session: Option<Session>) {
        let mut guard = self.session.lock().await;
        *guard = session;
    }

    /// Terminates the active session (if any) and clears the cached handle.
    pub async fn terminate(&self) -> kevin::Result<()> {
        let existing = {
            let mut guard = self.session.lock().await;
            guard.take()
        };
        if let Some(session) = existing {
            session.terminate().await?;
        }
        Ok(())
    }
}

#[async_trait]
impl VmSessionProvider for VmLease {
    async fn ensure_session(&self) -> kevin::Result<Session> {
        let mut guard = self.session.lock().await;
        if let Some(existing) = guard.as_ref() {
            if existing.ping().await.is_ok() {
                return Ok(existing.clone());
            }
            *guard = None;
        }
        let created = self.client.sessions().create(self.spec.clone()).await?;
        *guard = Some(created.clone());
        Ok(created)
    }

    async fn current_session(&self) -> Option<Session> {
        self.session.lock().await.clone()
    }
}
