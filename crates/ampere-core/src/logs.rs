use crate::LOG_MAX;
use chrono::Local;
use serde::Serialize;
use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{Notify, Semaphore};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize)]
pub struct LogLine {
    pub id: u64,
    pub t: f64,
    pub src: String,
    pub lvl: String,
    pub msg: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogSnapshot {
    pub instance_id: String,
    pub reset: bool,
    pub dropped: bool,
    pub lines: Vec<LogLine>,
    pub next: u64,
}

struct LogInner {
    lines: VecDeque<LogLine>,
    seq: u64,
    file: Option<File>,
}

pub struct LogRing {
    pub instance_id: String,
    max_len: usize,
    inner: Mutex<LogInner>,
    pub notify: Notify,
    pub clients: Arc<Semaphore>,
}

impl LogRing {
    pub fn new(log_file: Option<&Path>) -> Arc<Self> {
        let file = log_file.and_then(|p| {
            OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
        });
        let instance_id = Uuid::new_v4().simple().to_string()[..12].to_string();
        Arc::new(Self {
            instance_id,
            max_len: LOG_MAX,
            inner: Mutex::new(LogInner {
                lines: VecDeque::with_capacity(LOG_MAX),
                seq: 0,
                file,
            }),
            notify: Notify::new(),
            clients: Arc::new(Semaphore::new(16)),
        })
    }

    pub fn write_raw(&self, line: &str) {
        let mut inner = self.inner.lock().unwrap();
        println!("{line}");
        if let Some(ref mut fp) = inner.file {
            let _ = writeln!(fp, "{line}");
            let _ = fp.flush();
        }
    }

    pub fn add(&self, src: &str, msg: &str, lvl: Option<&str>) {
        let msg = msg.trim_end_matches(&['\r', '\n'][..]);
        if msg.is_empty() {
            return;
        }
        let level = match lvl {
            Some(l) => l,
            None => {
                let low = msg.to_lowercase();
                if low.contains("error") || low.contains("failed") || low.contains("fatal") {
                    "err"
                } else if low.contains("warn") || low.contains("throttle") {
                    "warn"
                } else {
                    "info"
                }
            }
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let ts = Local::now().format("%H:%M:%S").to_string();
        let formatted = format!("[{ts}] [{src}] {msg}");

        {
            let mut inner = self.inner.lock().unwrap();
            inner.seq += 1;
            let id = inner.seq;
            if inner.lines.len() >= self.max_len {
                inner.lines.pop_front();
            }
            inner.lines.push_back(LogLine {
                id,
                t: now,
                src: src.to_string(),
                lvl: level.to_string(),
                msg: msg.to_string(),
            });
            println!("{formatted}");
            if let Some(ref mut fp) = inner.file {
                let _ = writeln!(fp, "{formatted}");
                let _ = fp.flush();
            }
        }
        self.notify.notify_waiters();
    }

    pub fn since(&self, after: u64, limit: usize) -> (Vec<LogLine>, u64) {
        let inner = self.inner.lock().unwrap();
        let mut items: Vec<LogLine> = inner
            .lines
            .iter()
            .filter(|x| x.id > after)
            .cloned()
            .collect();
        if items.len() > limit {
            let drain = items.len() - limit;
            items.drain(0..drain);
        }
        (items, inner.seq)
    }

    pub fn snapshot(&self, after: Option<u64>, limit: usize, instance: Option<&str>) -> LogSnapshot {
        let inner = self.inner.lock().unwrap();
        let reset = instance.is_some_and(|ins| ins != self.instance_id);
        let (items, dropped) = if reset || after.is_none() {
            let len = inner.lines.len();
            let skip = len.saturating_sub(limit);
            (
                inner.lines.iter().skip(skip).cloned().collect::<Vec<_>>(),
                false,
            )
        } else {
            let aft = after.unwrap_or(0);
            let oldest = inner.lines.front().map(|x| x.id).unwrap_or(inner.seq + 1);
            let dropped = aft > 0 && aft < oldest.saturating_sub(1);
            let items = inner
                .lines
                .iter()
                .filter(|x| x.id > aft)
                .take(limit)
                .cloned()
                .collect::<Vec<_>>();
            (items, dropped)
        };
        let next = items
            .last()
            .map(|x| x.id)
            .unwrap_or_else(|| if after.is_none() || reset { inner.seq } else { after.unwrap_or(0) });
        LogSnapshot {
            instance_id: self.instance_id.clone(),
            reset,
            dropped,
            lines: items,
            next,
        }
    }
}
