//! Best-effort error reporting. Only structured fields enter the outbound queue.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::error::Error;
use std::net::IpAddr;
use std::sync::OnceLock;
use std::time::Duration;

use backtrace::Backtrace;
use chrono::Utc;
use reqwest::{Client, Url};
use serde_json::{Value, json};
use tokio::sync::{mpsc, oneshot};

use crate::logging::Level;

const QUEUE_SIZE: usize = 256;
const EXIT_BUDGET: Duration = Duration::from_secs(2);
static SENDER: OnceLock<mpsc::Sender<Option<Report>>> = OnceLock::new();

tokio::task_local! {
    static STREAM: (i32, OnceCell<String>);
}

pub async fn with_stream<F: Future>(group: i32, stream: Option<&str>, task: F) -> F::Output {
    if SENDER.get().is_none() || group <= 0 {
        return task.await;
    }
    STREAM
        .scope((group, OnceCell::new()), async {
            if let Some(id) = stream {
                set_stream_id(id);
            }
            task.await
        })
        .await
}

pub fn set_stream_id(id: &str) {
    let _ = STREAM.try_with(|(_, stream)| {
        // Stream IDs in the database are at most 100 characters. API errors can occur before validation.
        if !id.is_empty() && id.chars().take(101).count() <= 100 && !id.contains("://") && !id.starts_with("data:") {
            stream.get_or_init(|| id.to_owned());
        }
    });
}

pub async fn with_stream_key<F: Future>(key: String, task: F) -> F::Output {
    let (group, stream) = key.split_once('_').map_or((key.as_str(), None), |(g, s)| (g, Some(s)));
    with_stream(group.parse().unwrap_or_default(), stream, task).await
}

struct Report {
    time: chrono::DateTime<Utc>,
    level: &'static str,
    operation: &'static str,
    reason: Cow<'static, str>,
    stream: Option<(i32, Option<String>)>,
    panic_trace: Option<Backtrace>,
}

fn enqueue(level: Level, operation: &'static str, details: impl FnOnce() -> (Cow<'static, str>, Option<Backtrace>)) {
    let level = match level {
        Level::Error => "error",
        Level::Critical => "fatal",
        _ => return,
    };
    let Some(slot) = SENDER.get().and_then(|s| s.try_reserve().ok()) else {
        return;
    };
    let (reason, panic_trace) = details();
    slot.send(Some(Report {
        time: Utc::now(),
        level,
        operation,
        reason,
        stream: STREAM.try_with(|(group, id)| (*group, id.get().cloned())).ok(),
        panic_trace,
    }));
}

pub fn message(level: Level, operation: &'static str, reason: &'static str) {
    enqueue(level, operation, || (reason.into(), None));
}

pub fn failure(operation: &'static str, error: &(dyn Error + 'static)) {
    enqueue(Level::Error, operation, || (reason(error), None));
}

pub fn fatal_service_error(error: &(dyn Error + 'static)) {
    enqueue(Level::Critical, "Run service", || (reason(error), None));
}

pub fn http_status(level: Level, operation: &'static str, status: reqwest::StatusCode) {
    enqueue(level, operation, || (format!("HTTP {}", status.as_u16()).into(), None));
}

// Classify typed causes only. Display and Debug output can include connection strings or request data.
fn reason(mut error: &(dyn Error + 'static)) -> Cow<'static, str> {
    loop {
        if let Some(db) = error.downcast_ref::<pg_cluster::Error>() {
            return match db {
                pg_cluster::Error::Db(e) => reason(e),
                pg_cluster::Error::Config(_) => "invalid database configuration".into(),
                pg_cluster::Error::NoHost(_) => "no available database host".into(),
                pg_cluster::Error::PoolExhausted { .. } => "database pool exhausted".into(),
                pg_cluster::Error::Pool(_) => "database connection failed".into(),
                pg_cluster::Error::NetworkTimeout(_) => "database timeout".into(),
            };
        }
        if let Some(pg) = error.downcast_ref::<pg_cluster::tokio_postgres::Error>()
            && let Some(code) = pg.code()
        {
            return format!("SQLSTATE {}", code.code()).into();
        }
        if let Some(crate::fetch::FetchError::Base64) = error.downcast_ref() {
            return "invalid Base64 image".into();
        }
        if let Some(frame) = error.downcast_ref::<crate::fetch::FrameHttpError>() {
            return match frame {
                crate::fetch::FrameHttpError::Request(e) => reason(e),
                crate::fetch::FrameHttpError::Status(status) => format!("HTTP {}", status.as_u16()).into(),
                crate::fetch::FrameHttpError::Empty => "empty image body".into(),
            };
        }
        if let Some(http) = error.downcast_ref::<reqwest::Error>() {
            return if http.is_timeout() {
                "request timeout".into()
            } else if let Some(status) = http.status() {
                format!("HTTP {}", status.as_u16()).into()
            } else if http.is_connect() {
                "connection failed".into()
            } else if http.is_builder() {
                "invalid request".into()
            } else {
                "HTTP request failed".into()
            };
        }
        if let Some(io) = error.downcast_ref::<std::io::Error>() {
            return io.kind().to_string().into();
        }
        if let Some(status) = error.downcast_ref::<tonic::Status>() {
            return format!("gRPC {:?}", status.code()).into();
        }
        if let Some(image) = error.downcast_ref::<image::ImageError>() {
            return match image {
                image::ImageError::IoError(e) => return reason(e),
                image::ImageError::Decoding(_) => "image decoding failed",
                image::ImageError::Encoding(_) => "image encoding failed",
                image::ImageError::Unsupported(_) => "unsupported image",
                image::ImageError::Limits(_) => "image limit exceeded",
                image::ImageError::Parameter(_) => "invalid image parameters",
            }
            .into();
        }
        let Some(source) = error.source() else { return "operation failed".into() };
        error = source;
    }
}

fn endpoint(dsn: &str) -> Option<(Url, String)> {
    let mut url = Url::parse(dsn).ok()?;
    let key = url.username().to_owned();
    if !matches!(url.scheme(), "http" | "https")
        || key.is_empty()
        || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }
    let (prefix, project) = url.path().trim_end_matches('/').rsplit_once('/')?;
    if project.is_empty() || !project.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let path = format!("{prefix}/api/{project}/envelope/");
    url.set_path(&path);
    url.set_username("").ok()?;
    url.set_password(None).ok()?;
    Some((url, format!("Sentry sentry_version=7, sentry_key={key}")))
}

pub struct Reporter {
    cancel: oneshot::Sender<()>,
    finished: oneshot::Receiver<()>,
}

impl Reporter {
    pub fn start(dsn: &str, node_ip: Option<IpAddr>) -> Option<Self> {
        let Some((url, auth)) = endpoint(dsn) else {
            eprintln!("Warning: invalid GlitchTip DSN, remote error reporting disabled");
            return None;
        };
        let (sender, mut queue) = mpsc::channel::<Option<Report>>(QUEUE_SIZE);
        let (ready, initialized) = std::sync::mpsc::channel();
        let (cancel, cancelled) = oneshot::channel();
        let (done, finished) = oneshot::channel();
        let send = async move {
            let Ok(client) = Client::builder()
                .timeout(Duration::from_secs(5))
                .redirect(reqwest::redirect::Policy::none())
                .build()
            else {
                eprintln!("Warning: could not initialize the GlitchTip HTTP client");
                return;
            };
            if ready.send(sender).is_err() {
                return;
            }
            while let Some(Some(report)) = queue.recv().await {
                let _ = client
                    .post(url.clone())
                    .header("X-Sentry-Auth", &auth)
                    .header("Content-Type", "application/x-sentry-envelope")
                    .body(report.envelope(node_ip))
                    .send()
                    .await;
            }
        };
        if std::thread::Builder::new()
            .name("glitchtip".into())
            .spawn(move || {
                // The blocking DNS lookup must belong to the sender, even during service shutdown.
                let Ok(runtime) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
                    eprintln!("Warning: could not initialize the GlitchTip runtime");
                    return;
                };
                runtime.block_on(async {
                    tokio::select! { _ = send => {}, _ = cancelled => {} }
                });
                runtime.shutdown_background();
                let _ = done.send(());
            })
            .is_err()
        {
            eprintln!("Warning: could not start the GlitchTip sender");
            return None;
        }
        SENDER.set(initialized.recv().ok()?).ok()?;
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            enqueue(Level::Critical, "Rust panic", || {
                let site = info
                    .location()
                    .map(|loc| format!("{}:{}:{}", loc.file(), loc.line(), loc.column()).into())
                    .unwrap_or("unknown site".into());
                (site, Some(Backtrace::new_unresolved()))
            });
            previous(info);
        }));
        Some(Self { cancel, finished })
    }

    pub async fn shutdown(self) {
        let drain = async {
            if let Some(queue) = SENDER.get() {
                let _ = queue.send(None).await;
            }
            let _ = self.finished.await;
        };
        let _ = tokio::time::timeout(EXIT_BUDGET, drain).await;
        let _ = self.cancel.send(());
    }
}

impl Report {
    fn envelope(self, node_ip: Option<IpAddr>) -> String {
        let id = uuid::Uuid::new_v4().simple().to_string();
        let mut event = json!({
            "event_id": id, "timestamp": self.time.to_rfc3339(), "platform": "native", "level": self.level,
            "release": env!("CARGO_PKG_VERSION"), "message": format!("{}: {}", self.operation, self.reason),
            "fingerprint": [self.operation, self.reason],
        });
        if let Some(ip) = node_ip {
            event["tags"]["node_ip"] = json!(ip);
        }
        if let Some((group, stream)) = self.stream {
            event["tags"]["stream_group"] = Value::String(group.to_string());
            if let Some(id) = stream {
                event["tags"]["stream_id"] = Value::String(id);
            }
        }
        if let Some(mut trace) = self.panic_trace {
            trace.resolve();
            let frames: Vec<_> = trace
                .frames()
                .iter()
                .flat_map(|frame| frame.symbols())
                .rev()
                .map(|symbol| json!({"function": symbol.name().map(|s| s.to_string()), "filename": symbol.filename(), "lineno": symbol.lineno()}))
                .collect();
            event["exception"] = json!({"values": [{"type": "Rust panic", "value": self.reason, "stacktrace": {"frames": frames}}]});
        }
        let payload = event.to_string();
        format!(
            "{}\n{}\n{payload}\n",
            json!({"event_id": id}),
            json!({"type": "event", "length": payload.len()})
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LoggerConfig;
    use crate::logging::Loggers;
    use axum::{Router, body::Bytes, extract::State, routing::post};
    use tokio::net::TcpListener;

    // Panic hooks are process-wide. The child can install the production hook without changing other tests.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn panic_and_critical_reports() {
        const CHILD: &str = "FALPRS_TEST_PANIC_REPORTING";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "glitchtip::tests::panic_and_critical_reports", "--nocapture"])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let _ = rustls::crypto::ring::default_provider().install_default();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (events, mut received) = mpsc::unbounded_channel();
        async fn receive(State(events): State<mpsc::UnboundedSender<Value>>, body: Bytes) {
            let envelope = std::str::from_utf8(&body).unwrap();
            assert!(!envelope.contains("private-frame"));
            events.send(serde_json::from_str(envelope.lines().nth(2).unwrap()).unwrap()).unwrap();
        }
        let router = Router::new().route("/api/42/envelope/", post(receive)).with_state(events);
        tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let reporter = Reporter::start(&format!("http://test@127.0.0.1:{port}/42"), Some([192, 0, 2, 12].into())).unwrap();
        let journal = std::env::temp_dir().join(format!("falprs-panic-{}.log", uuid::Uuid::new_v4()));
        let loggers = Loggers::new(&std::collections::HashMap::from([(
            "default".into(),
            LoggerConfig {
                file_path: journal.to_string_lossy().into_owned(),
                level: "none".into(),
            },
        )]))
        .unwrap();
        let logger = loggers.default_logger();
        crate::log!(logger, Level::Critical, "private-frame");
        for stream in ["one", "two"] {
            with_stream(
                4,
                Some(stream),
                crate::tasks::catch_panic(
                    async {
                        panic!("private-frame {stream}");
                    },
                    |text| crate::log_to!(local logger, Level::Error, "{text}"),
                ),
            )
            .await;
        }
        assert!(tokio::spawn(async { panic!("private-frame uncaught") }).await.unwrap_err().is_panic());
        crate::log!(logger, Level::Error, "private-frame");
        crate::log!(logger, Level::Warning, "private-frame");
        // Give symbol resolution time on debug builds before measuring service shutdown elsewhere.
        let mut reports = Vec::new();
        for _ in 0..5 {
            reports.push(tokio::time::timeout(Duration::from_secs(15), received.recv()).await.unwrap().unwrap());
        }
        reporter.shutdown().await;
        assert!(received.try_recv().is_err());
        loggers.flush_all();
        let local = std::fs::read_to_string(&journal).unwrap();
        std::fs::remove_file(journal).unwrap();
        assert_eq!(local.lines().count(), 2);
        assert!(local.contains("private-frame one") && local.contains("private-frame two"));
        assert_eq!(reports[0]["level"], "fatal");
        assert_eq!(reports[4]["level"], "error");
        for report in &reports {
            assert_eq!(report["tags"]["node_ip"], "192.0.2.12");
        }
        assert_eq!(reports[1]["fingerprint"], reports[2]["fingerprint"]);
        assert_ne!(reports[1]["fingerprint"], reports[3]["fingerprint"]);
        for (report, id) in reports[1..3].iter().zip(["one", "two"]) {
            assert_eq!(report["tags"]["stream_id"], id);
            assert_eq!(report["tags"]["stream_group"], "4");
            assert_eq!(report["release"], env!("CARGO_PKG_VERSION"));
            let frames = report["exception"]["values"][0]["stacktrace"]["frames"].as_array().unwrap();
            assert!(
                frames
                    .iter()
                    .any(|f| f["function"].as_str().is_some_and(|s| s.contains("tests::panic_and_critical_reports")))
            );
        }
    }
}
