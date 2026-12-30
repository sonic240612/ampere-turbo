use ampere_core::HISTORY_LEN;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::Nvml;
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Notify;

#[derive(Debug, Clone, Serialize)]
pub struct GpuNow {
    pub index: u32,
    pub util: Option<f64>,
    pub temp: Option<f64>,
    pub power: Option<f64>,
    pub power_limit: Option<f64>,
    pub mem_used: u64,
    pub mem_total: u64,
    pub sm_clock: Option<f64>,
    pub mem_clock: Option<f64>,
    pub pcie_gen: Option<u32>,
    pub pcie_width: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuStatic {
    pub index: u32,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HardwareStatic {
    pub gpus: Vec<GpuStatic>,
    pub cpu_name: String,
    pub driver: String,
    pub cuda: String,
    pub source: String,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HardwareNow {
    pub gpus: Vec<GpuNow>,
    pub cpu: f64,
    pub ram_used: u64,
    pub ram_total: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuHistory {
    pub index: u32,
    pub util: Vec<Option<f64>>,
    pub power: Vec<Option<f64>>,
    pub temp: Vec<Option<f64>>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HardwareHistory {
    pub tok_s: Vec<f64>,
    pub prefill_tok_s_mean: Vec<f64>,
    pub gpus: Vec<GpuHistory>,
}

struct GpuDeque {
    util: VecDeque<Option<f64>>,
    power: VecDeque<Option<f64>>,
    temp: VecDeque<Option<f64>>,
}

struct HwInner {
    static_info: HardwareStatic,
    now: HardwareNow,
    hist_tok_s: VecDeque<f64>,
    hist_prefill: VecDeque<f64>,
    hist_gpu: BTreeMap<u32, GpuDeque>,
    prev_cpu: Option<(u64, u64)>, // (idle, total)
}

fn init_nvml() -> Option<Nvml> {
    if let Ok(n) = Nvml::init() {
        return Some(n);
    }
    #[cfg(windows)]
    {
        for cand in [
            r"C:\Windows\System32\nvml.dll",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ] {
            if std::path::Path::new(cand).exists() {
                if let Ok(n) = Nvml::builder().lib_path(cand.as_ref()).init() {
                    return Some(n);
                }
            }
        }
    }
    None
}

fn query_nvml(nvml: &Nvml) -> Option<(Vec<GpuNow>, Vec<GpuStatic>, String, String)> {
    let count = nvml.device_count().ok()?;
    let driver = nvml.sys_driver_version().unwrap_or_default();
    let cuda = nvml
        .sys_cuda_driver_version()
        .map(|v| format!("{}.{}", v / 1000, (v % 1000) / 10))
        .unwrap_or_default();

    let mut nows = Vec::with_capacity(count as usize);
    let mut statics = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let Ok(dev) = nvml.device_by_index(idx) else {
            continue;
        };
        let name = dev.name().unwrap_or_else(|_| format!("GPU {idx}"));
        let compute_cap = dev
            .cuda_compute_capability()
            .ok()
            .map(|cc| format!("{}.{}", cc.major, cc.minor));
        let util = dev.utilization_rates().ok().map(|u| u.gpu as f64);
        let temp = dev
            .temperature(TemperatureSensor::Gpu)
            .ok()
            .map(|t| t as f64);
        let power = dev.power_usage().ok().map(|mw| (mw as f64 / 100.0).round() / 10.0);
        let power_limit = dev
            .enforced_power_limit()
            .or_else(|_| dev.power_management_limit())
            .ok()
            .map(|mw| (mw as f64 / 100.0).round() / 10.0);
        let (mem_used, mem_total) = dev
            .memory_info()
            .map(|m| (m.used, m.total))
            .unwrap_or((0, 0));
        let sm_clock = dev.clock_info(Clock::SM).ok().map(|c| c as f64);
        let mem_clock = dev.clock_info(Clock::Memory).ok().map(|c| c as f64);
        let pcie_gen = dev.current_pcie_link_gen().ok();
        let pcie_width = dev.current_pcie_link_width().ok();

        nows.push(GpuNow {
            index: idx,
            util,
            temp,
            power,
            power_limit,
            mem_used,
            mem_total,
            sm_clock,
            mem_clock,
            pcie_gen,
            pcie_width,
        });
        statics.push(GpuStatic {
            index: idx,
            name,
            compute_cap,
        });
    }
    Some((nows, statics, driver, cuda))
}

fn query_nvidia_smi() -> (Vec<GpuNow>, Vec<GpuStatic>, String, String) {
    let fields = [
        "index",
        "name",
        "driver_version",
        "utilization.gpu",
        "temperature.gpu",
        "power.draw",
        "power.limit",
        "memory.used",
        "memory.total",
        "clocks.sm",
        "clocks.mem",
        "pcie.link.gen.current",
        "pcie.link.width.current",
    ];
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        &format!("--query-gpu={}", fields.join(",")),
        "--format=csv,noheader,nounits",
    ]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let Ok(out) = cmd.output() else {
        return (Vec::new(), Vec::new(), String::new(), String::new());
    };
    if !out.status.success() {
        return (Vec::new(), Vec::new(), String::new(), String::new());
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let parse_f = |s: &str| -> Option<f64> {
        let s = s.trim();
        let up = s.to_uppercase();
        if s.is_empty() || up == "N/A" || up == "[N/A]" || up == "[NOT SUPPORTED]" {
            None
        } else {
            s.parse::<f64>().ok()
        }
    };
    let mut nows = Vec::new();
    let mut statics = Vec::new();
    let mut driver = String::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
        if parts.len() < fields.len() {
            continue;
        }
        let idx = parse_f(parts[0]).unwrap_or(0.0) as u32;
        let name = parts[1].to_string();
        if !parts[2].is_empty() {
            driver = parts[2].to_string();
        }
        let mem_used = parse_f(parts[7])
            .map(|m| (m * 1024.0 * 1024.0) as u64)
            .unwrap_or(0);
        let mem_total = parse_f(parts[8])
            .map(|m| (m * 1024.0 * 1024.0) as u64)
            .unwrap_or(0);
        nows.push(GpuNow {
            index: idx,
            util: parse_f(parts[3]),
            temp: parse_f(parts[4]),
            power: parse_f(parts[5]),
            power_limit: parse_f(parts[6]),
            mem_used,
            mem_total,
            sm_clock: parse_f(parts[9]),
            mem_clock: parse_f(parts[10]),
            pcie_gen: parse_f(parts[11]).map(|v| v as u32).filter(|&v| v > 0),
            pcie_width: parse_f(parts[12]).map(|v| v as u32).filter(|&v| v > 0),
        });
        statics.push(GpuStatic {
            index: idx,
            name,
            compute_cap: None,
        });
    }

    let mut cuda = String::new();
    let mut c2 = Command::new("nvidia-smi");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c2.creation_flags(0x0800_0000);
    }
    if let Ok(o2) = c2.output() {
        let t2 = String::from_utf8_lossy(&o2.stdout);
        if let Ok(re) = regex::Regex::new(r"CUDA Version:\s*([0-9.]+)") {
            if let Some(c) = re.captures(&t2) {
                cuda = c[1].to_string();
            }
        }
    }
    (nows, statics, driver, cuda)
}

#[cfg(windows)]
fn get_ram_bytes() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    unsafe {
        let mut st: MEMORYSTATUSEX = std::mem::zeroed();
        st.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        if GlobalMemoryStatusEx(&mut st) != 0 {
            let total = st.ullTotalPhys;
            let used = total.saturating_sub(st.ullAvailPhys);
            return (used, total);
        }
    }
    (0, 0)
}

#[cfg(not(windows))]
fn get_ram_bytes() -> (u64, u64) {
    (0, 0)
}

#[cfg(windows)]
fn sample_cpu(prev: &mut Option<(u64, u64)>) -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    let ft_to_u64 = |ft: FILETIME| ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64);
    unsafe {
        let mut idle: FILETIME = std::mem::zeroed();
        let mut kernel: FILETIME = std::mem::zeroed();
        let mut user: FILETIME = std::mem::zeroed();
        if GetSystemTimes(&mut idle, &mut kernel, &mut user) == 0 {
            return 0.0;
        }
        let cur_idle = ft_to_u64(idle);
        let cur_total = ft_to_u64(kernel).saturating_add(ft_to_u64(user));
        let out = if let Some((pi, pt)) = *prev {
            let d_idle = cur_idle.saturating_sub(pi) as f64;
            let d_total = cur_total.saturating_sub(pt) as f64;
            if d_total <= 0.0 {
                0.0
            } else {
                (((1.0 - d_idle / d_total) * 100.0).clamp(0.0, 100.0) * 10.0).round() / 10.0
            }
        } else {
            0.0
        };
        *prev = Some((cur_idle, cur_total));
        out
    }
}

#[cfg(not(windows))]
fn sample_cpu(_prev: &mut Option<(u64, u64)>) -> f64 {
    0.0
}

#[cfg(windows)]
fn get_cpu_name() -> String {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::Registry::{RegGetValueW, HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ};
    let subkey: Vec<u16> = OsStr::new(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let valname: Vec<u16> = OsStr::new("ProcessorNameString")
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut buf = vec![0u16; 256];
    let mut bytes = (buf.len() * 2) as u32;
    let rc = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            subkey.as_ptr(),
            valname.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr() as *mut _,
            &mut bytes,
        )
    };
    if rc == 0 {
        let len = (bytes as usize / 2).saturating_sub(1);
        let s = String::from_utf16_lossy(&buf[..len.min(buf.len())]);
        let trimmed = s.trim_matches('\0').trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "CPU".to_string())
}

#[cfg(not(windows))]
fn get_cpu_name() -> String {
    "CPU".to_string()
}

pub struct HardwareSampler {
    inner: Mutex<HwInner>,
    nvml: Option<Nvml>,
    stop: AtomicBool,
    notify: Notify,
}

impl HardwareSampler {
    pub fn new() -> Arc<Self> {
        let nvml = init_nvml();
        let source = if nvml.is_some() { "nvml" } else { "nvidia-smi" };
        let s = Arc::new(Self {
            inner: Mutex::new(HwInner {
                static_info: HardwareStatic {
                    gpus: Vec::new(),
                    cpu_name: get_cpu_name(),
                    driver: String::new(),
                    cuda: String::new(),
                    source: source.to_string(),
                },
                now: HardwareNow::default(),
                hist_tok_s: VecDeque::with_capacity(HISTORY_LEN),
                hist_prefill: VecDeque::with_capacity(HISTORY_LEN),
                hist_gpu: BTreeMap::new(),
                prev_cpu: None,
            }),
            nvml,
            stop: AtomicBool::new(false),
            notify: Notify::new(),
        });
        s.sample_once(0.0, 0.0);
        s
    }

    pub fn sample_once(&self, dec_rate: f64, pre_rate: f64) {
        let (gpus, statics, driver, cuda, src) = if let Some(ref nvml) = self.nvml {
            if let Some((g, st, d, c)) = query_nvml(nvml) {
                (g, st, d, c, "nvml")
            } else {
                let (g, st, d, c) = query_nvidia_smi();
                (g, st, d, c, "nvidia-smi")
            }
        } else {
            let (g, st, d, c) = query_nvidia_smi();
            (g, st, d, c, "nvidia-smi")
        };
        let (ram_used, ram_total) = get_ram_bytes();
        let mut inner = self.inner.lock().unwrap();
        let cpu = sample_cpu(&mut inner.prev_cpu);
        inner.static_info.source = src.to_string();
        if !statics.is_empty() {
            inner.static_info.gpus = statics;
        }
        if !driver.is_empty() {
            inner.static_info.driver = driver;
        }
        if !cuda.is_empty() {
            inner.static_info.cuda = cuda;
        }
        if inner.hist_tok_s.len() >= HISTORY_LEN {
            inner.hist_tok_s.pop_front();
        }
        inner
            .hist_tok_s
            .push_back((dec_rate * 10.0).round() / 10.0);
        if inner.hist_prefill.len() >= HISTORY_LEN {
            inner.hist_prefill.pop_front();
        }
        inner
            .hist_prefill
            .push_back((pre_rate * 10.0).round() / 10.0);
        for g in &gpus {
            let h = inner.hist_gpu.entry(g.index).or_insert_with(|| GpuDeque {
                util: VecDeque::with_capacity(HISTORY_LEN),
                power: VecDeque::with_capacity(HISTORY_LEN),
                temp: VecDeque::with_capacity(HISTORY_LEN),
            });
            if h.util.len() >= HISTORY_LEN {
                h.util.pop_front();
                h.power.pop_front();
                h.temp.pop_front();
            }
            h.util.push_back(g.util);
            h.power.push_back(g.power);
            h.temp.push_back(g.temp);
        }
        inner.now = HardwareNow {
            gpus,
            cpu,
            ram_used,
            ram_total,
        };
    }

    pub fn start_loop<F>(self: &Arc<Self>, get_rates: F)
    where
        F: Fn() -> (f64, f64) + Send + Sync + 'static,
    {
        let me = Arc::clone(self);
        tokio::spawn(async move {
            while !me.stop.load(Ordering::Relaxed) {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                    _ = me.notify.notified() => {
                        if me.stop.load(Ordering::Relaxed) { break; }
                    }
                }
                let (d, p) = get_rates();
                let me2 = Arc::clone(&me);
                let _ = tokio::task::spawn_blocking(move || me2.sample_once(d, p)).await;
            }
        });
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
        self.notify.notify_waiters();
    }

    pub fn snapshot(&self) -> (HardwareNow, HardwareStatic, HardwareHistory) {
        let inner = self.inner.lock().unwrap();
        let gpus = inner
            .hist_gpu
            .iter()
            .map(|(&index, h)| GpuHistory {
                index,
                util: h.util.iter().copied().collect(),
                power: h.power.iter().copied().collect(),
                temp: h.temp.iter().copied().collect(),
            })
            .collect();
        let hist = HardwareHistory {
            tok_s: inner.hist_tok_s.iter().copied().collect(),
            prefill_tok_s_mean: inner.hist_prefill.iter().copied().collect(),
            gpus,
        };
        (inner.now.clone(), inner.static_info.clone(), hist)
    }
}
