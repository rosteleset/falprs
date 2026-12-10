mod cache;
mod callback;
mod check_configs;
mod config;
mod config_schema;
mod converters;
mod database;
mod fetch;
mod files;
mod frs;
mod geometry;
mod glitchtip;
mod http_api;
mod logging;
mod lprs;
mod osd;
mod pipeline_slots;
mod service;
mod tasks;

use std::net::{Ipv6Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::Router;
use axum::extract::DefaultBodyLimit;
use clap::{Parser, Subcommand};
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};
use tokio::sync::watch;

use falprs::{imaging, triton};
use triton::{SharedMemory, SharedMemoryLog, SharedMemoryLogLevel};

use crate::config::Config;
use crate::logging::{Level, Loggers};

#[derive(Parser)]
#[command(about = "FALPRS: licence plate and face recognition service", disable_version_flag = true)]
struct Args {
    /// Print the version and exit; only the number is printed, like the C++ service, as the
    /// update script compares it
    #[arg(short, long)]
    version: bool,
    /// Path to the service config (config.toml)
    #[arg(short, long, global = true)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Check the video stream, default video stream and common configs stored in the databases;
    /// exits with 1 if some need cleaning
    CheckConfigs {
        /// Clean them: normalize, move or remove values, saving the changed rows to a backup file
        /// next to the service config first
        #[arg(long)]
        fix: bool,
    },
}

async fn serve(port: u16, router: Router, mut shutdown: watch::Receiver<bool>) -> Result<()> {
    // Dual-stack listener, like userver's default
    let address = SocketAddr::from((Ipv6Addr::UNSPECIFIED, port));
    let listener = TcpListener::bind(address).await.with_context(|| format!("can't listen on port {port}"))?;
    axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(async move {
            let _ = shutdown.wait_for(|stop| *stop).await;
        })
        .await?;
    Ok(())
}

/// Ignores SIGUSR1, which would otherwise terminate the process: userver reopens its logs on it,
/// here logs are reopened through the on-log-rotate handler instead.
fn ignore_sigusr1() -> Result<()> {
    let mut user1 = signal(SignalKind::user_defined1())?;
    tokio::spawn(async move { while user1.recv().await.is_some() {} });
    Ok(())
}

async fn wait_for_termination() -> Result<()> {
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    tokio::select! {
        _ = terminate.recv() => {}
        _ = interrupt.recv() => {}
    }
    Ok(())
}

/// jemalloc instead of glibc malloc: on many CPUs the glibc arenas fragment under the frame buffers that the
/// pipelines allocate and free on many threads (26 GB RSS on 56 CPUs within hours, 4 GB with jemalloc). Its
/// run-time options are built in from `JEMALLOC_SYS_WITH_MALLOC_CONF` in `.cargo/config.toml`; `_RJEM_MALLOC_CONF`
/// overrides them at run time.
#[global_allocator]
static GLOBAL: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

#[expect(deprecated, reason = "ring is the project's TLS provider and only supports classical key exchange")]
fn install_tls_provider() -> Result<()> {
    rustls::crypto::ring::default_provider()
        .install_default()
        .map_err(|_| anyhow::anyhow!("can't install the TLS crypto provider"))
}

// The runtime is always multi-threaded: CPU work of about 100 µs and more (preparing tensors, decoding and
// encoding images, writing inputs to shared memory, building cache snapshots) runs in `block_in_place`, which
// panics on a current-thread runtime. A test that reaches such code uses `#[tokio::test(flavor = "multi_thread")]`.
#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if args.version {
        println!("{}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let Some(config_path) = args.config else {
        anyhow::bail!("the service config is required: -c <path to config.toml>");
    };
    if let Some(Command::CheckConfigs { fix }) = args.command {
        let code = check_configs::run(&config_path, fix).await?;
        std::process::exit(code);
    }
    install_tls_provider()?;
    let config = Config::load(&config_path)?;
    let reporter = config
        .glitchtip_dsn
        .as_deref()
        .and_then(|dsn| glitchtip::Reporter::start(dsn, config.glitchtip_node_ip));
    // Drain the panic report as well if the main task unwinds.
    let result = futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(run_with_logs(&config))).await;
    if let Ok(Err(error)) = &result
        && !error
            .chain()
            .any(|e| e.downcast_ref::<tokio::task::JoinError>().is_some_and(|join| join.is_panic()))
    {
        glitchtip::fatal_service_error(error.as_ref());
    }
    if let Some(reporter) = reporter {
        reporter.shutdown().await;
    }
    result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

async fn run_with_logs(config: &Config) -> Result<()> {
    ignore_sigusr1()?;
    let loggers = Arc::new(Loggers::new(&config.loggers)?);
    let result = run(config, &loggers).await;
    // The writer threads are not waited for at exit: write what they still have queued
    tokio::task::block_in_place(|| loggers.flush_all());
    result
}

/// Runs the service until it is told to stop or a listener fails, then shuts it down.
async fn run(config: &Config, loggers: &Arc<Loggers>) -> Result<()> {
    let logger = loggers.default_logger();
    log!(logger, Level::Info, "starting service");

    let mut main_router = service::main_router(Some(config.static_dir.clone()));
    // Both subsystems put their inputs into the same pool of each inference server
    let shared_memory = {
        let logger = logger.clone();
        let log: SharedMemoryLog = Box::new(move |level, text| {
            let level = match level {
                SharedMemoryLogLevel::Info => Level::Info,
                SharedMemoryLogLevel::Warning => Level::Warning,
            };
            // Written whatever the level of the default log ("error" unless configured): the messages are
            // rare, and a fallback to gRPC must be seen
            logger.write(level, crate::location!(), text);
        });
        SharedMemory::new(config.inference.shared_memory, config.inference.shared_memory_limit, config.port, log)
    };
    let mut frs_subsystem = None;
    if let Some(lprs_config) = &config.lprs {
        let lprs_logger = loggers.get("lprs").unwrap_or_else(|| logger.clone());
        let lprs = lprs::Lprs::start(lprs_config, shared_memory.clone(), lprs_logger, logger.clone()).await?;
        main_router = main_router.merge(lprs.router().layer(DefaultBodyLimit::max(config.max_request_size)));
    }
    if let Some(frs_config) = &config.frs {
        let frs_logger = loggers.get("frs").unwrap_or_else(|| logger.clone());
        let frs = frs::Frs::start(frs_config, shared_memory.clone(), frs_logger, logger.clone()).await?;
        main_router = main_router.merge(frs.router().layer(DefaultBodyLimit::max(config.max_request_size)));
        frs_subsystem = Some(frs);
    }

    let (stop, shutdown) = watch::channel(false);
    let mut servers = tokio::task::JoinSet::new();
    servers.spawn(serve(config.port, main_router, shutdown.clone()));
    servers.spawn(serve(config.monitor_port, service::monitor_router(loggers.clone()), shutdown));

    let stopped = tokio::select! {
        result = wait_for_termination() => result,
        // A listener stopped on its own: report why after shutting down the rest
        Some(result) = servers.join_next() => result.map_err(Into::into).and_then(|served| served),
    };
    log!(logger, Level::Info, "stopping service");
    let _ = stop.send(true);
    let mut served = Ok(());
    while let Some(result) = servers.join_next().await {
        served = served.and(result.map_err(Into::into).and_then(|served| served));
    }
    // The workflows end before the inference statistics are saved and before the runtime shuts down
    tasks::shutdown().await;
    if let Some(frs) = frs_subsystem {
        frs.shutdown().await;
    }
    shared_memory.shutdown().await;
    stopped.and(served)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn sigusr1_does_not_terminate_the_process() {
        ignore_sigusr1().unwrap();
        let status = std::process::Command::new("kill")
            .args(["-USR1", &std::process::id().to_string()])
            .status()
            .unwrap();
        assert!(status.success());
        // Without the handler the default action would have killed the test process by now
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}
