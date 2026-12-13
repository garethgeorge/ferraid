//! Unprivileged HTTP/SSE/WebSocket & Prometheus `/metrics` bridge for ferraid
//! (Design 02 §6).
//!
//! Strictly unprivileged: never opens block devices directly. Communicates
//! exclusively with `<run_dir>/pools/*/pool.sock` (Ring 1 / Ring 2), optional
//! `<run_dir>/admin.sock` (Ring 3), and read-only `<var_dir>/pools/*/config.json`.

pub mod api;
pub mod auth;
pub mod client;
pub mod discovery;
pub mod metrics;

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::net::TcpListener;
use tokio::sync::watch;

use crate::api::build_router;
use crate::auth::{AuthConfig, WebCli};
use crate::discovery::{DEFAULT_RECONCILE_INTERVAL, PoolRegistry};

/// Running `ferraid-web` server handle (useful both for `main` and in-process
/// integration tests).
pub struct WebServer {
    pub local_addr: SocketAddr,
    pub registry: Arc<PoolRegistry>,
    shutdown_tx: watch::Sender<bool>,
    server_task: tokio::task::JoinHandle<Result<()>>,
    watcher_task: tokio::task::JoinHandle<()>,
}

impl WebServer {
    /// Bind `listen`, start the `inotify` discovery watcher, and serve HTTP.
    pub async fn start(
        listen: SocketAddr,
        run_dir: std::path::PathBuf,
        var_dir: std::path::PathBuf,
        auth: AuthConfig,
        reconcile_interval: Duration,
    ) -> Result<Self> {
        let listener = TcpListener::bind(listen)
            .await
            .with_context(|| format!("bind HTTP listener on {listen}"))?;
        let local_addr = listener
            .local_addr()
            .context("query bound HTTP listener address")?;

        let registry = PoolRegistry::new(run_dir, var_dir);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let watcher_task = registry.spawn_watcher(reconcile_interval, shutdown_rx.clone());

        let router = build_router(Arc::clone(&registry), Arc::new(auth));
        let mut srv_shutdown = shutdown_rx;
        let server_task = tokio::spawn(async move {
            axum::serve(listener, router)
                .with_graceful_shutdown(async move {
                    while !*srv_shutdown.borrow() {
                        if srv_shutdown.changed().await.is_err() {
                            break;
                        }
                    }
                })
                .await
                .context("axum HTTP server error")
        });

        Ok(Self {
            local_addr,
            registry,
            shutdown_tx,
            server_task,
            watcher_task,
        })
    }

    /// Trigger graceful shutdown and wait for the HTTP server and watcher tasks.
    pub async fn shutdown(self) -> Result<()> {
        let _ = self.shutdown_tx.send(true);
        self.registry.shutdown_all();
        let _ = self.watcher_task.await;
        self.server_task.await.context("join HTTP server task")??;
        Ok(())
    }
}

/// Entrypoint logic invoked by `src/main.rs`.
pub async fn run_cli(cli: WebCli) -> Result<()> {
    let auth = AuthConfig::from_cli(&cli)?;
    let server = WebServer::start(
        cli.listen,
        cli.run_dir.clone(),
        cli.var_dir.clone(),
        auth,
        DEFAULT_RECONCILE_INTERVAL,
    )
    .await?;

    log::info!(
        "ferraid-web listening on http://{} (run_dir={}, var_dir={})",
        server.local_addr,
        cli.run_dir.display(),
        cli.var_dir.display()
    );

    wait_for_shutdown_signal().await;
    log::info!("shutdown signal received; stopping ferraid-web");
    server.shutdown().await
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
