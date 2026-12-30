pub mod config;
pub mod gguf;
pub mod logs;
pub mod media;
pub mod monitor;
pub mod reasoning;
pub mod totals;

pub const ENGINE_VERSION: &str = "2.0.0-phase1";
pub const ENGINE_COMMIT: &str = "ampere-turbo-v2";
pub const HISTORY_LEN: usize = 60;
pub const LOG_MAX: usize = 2000;
pub const MONITOR_CAPACITY: usize = 100;
pub const CHARS_LIMIT: usize = 131_072;
pub const BEST_MIN_OUT: u64 = 64;
pub const BEST_MIN_READ: u64 = 512;
pub const VIDEO_MAX_LOCAL_BYTES: u64 = 256 * 1024 * 1024;
