//! What the start-up screen and the status area report about this machine.
//! Every probe is read-only and returns `None` (or nothing) when it cannot
//! tell, so a missing tool never stops the server.

use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Memory {
    pub total: u64,
    pub available: u64,
    pub swap_total: u64,
    pub swap_free: u64,
}

/// Parse `/proc/meminfo` (values in kB) into bytes.
pub fn parse_meminfo(text: &str) -> Option<Memory> {
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.split(':').next() == Some(name))?;
        let kb: u64 = line.split(':').nth(1)?.split_whitespace().next()?.parse().ok()?;
        Some(kb * 1024)
    };
    Some(Memory {
        total: field("MemTotal")?,
        available: field("MemAvailable")?,
        swap_total: field("SwapTotal").unwrap_or(0),
        swap_free: field("SwapFree").unwrap_or(0),
    })
}

pub fn memory() -> Option<Memory> {
    parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Gpu {
    pub name: String,
    pub total_mib: u64,
    pub used_mib: u64,
    pub driver: String,
    pub utilization: Option<u32>,
    pub temperature: Option<u32>,
    /// The generation of the card as CUDA counts it: 7.5 is the RTX 20 series, 8.6 the 30, 8.9 the 40, 12.0 the 50.
    pub generation: Option<f32>,
}

impl Gpu {
    pub fn free_mib(&self) -> u64 {
        self.total_mib.saturating_sub(self.used_mib)
    }
}

pub const GPU_QUERY: &str = "name,memory.total,memory.used,driver_version,utilization.gpu,temperature.gpu,compute_cap";

/// Parse `nvidia-smi --query-gpu=GPU_QUERY --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            if f.len() < 4 {
                return None;
            }
            Some(Gpu {
                name: f[0].to_string(),
                total_mib: f[1].parse().ok()?,
                used_mib: f[2].parse().ok()?,
                driver: f[3].to_string(),
                utilization: f.get(4).and_then(|v| v.parse().ok()),
                temperature: f.get(5).and_then(|v| v.parse().ok()),
                generation: f.get(6).and_then(|v| v.parse().ok()),
            })
        })
        .collect()
}

/// NVIDIA cards, through nvidia-smi. Empty when there is none or no driver.
pub fn gpus() -> Vec<Gpu> {
    Command::new("nvidia-smi")
        .args([&format!("--query-gpu={GPU_QUERY}"), "--format=csv,noheader,nounits"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|text| parse_nvidia_smi(&text))
        .unwrap_or_default()
}

/// The generation of the first card (see `Gpu`). Asked only until it is known: it does not change while this runs.
pub fn generation() -> Option<f32> {
    static KNOWN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    if let Some(known) = KNOWN.get() {
        return Some(*known);
    }
    let found = gpus().first()?.generation?;
    Some(*KNOWN.get_or_init(|| found))
}

pub fn os_name() -> Option<String> {
    let text = std::fs::read_to_string("/etc/os-release").ok()?;
    let line = text.lines().find(|l| l.starts_with("PRETTY_NAME="))?;
    Some(line["PRETTY_NAME=".len()..].trim_matches('"').to_string())
}

pub fn kernel() -> Option<String> {
    Some(std::fs::read_to_string("/proc/sys/kernel/osrelease").ok()?.trim().to_string())
}

pub fn cpu() -> (Option<String>, usize) {
    let model = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|text| {
        let line = text.lines().find(|l| l.starts_with("model name"))?;
        Some(line.split(':').nth(1)?.split_whitespace().collect::<Vec<_>>().join(" "))
    });
    (model, std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Bytes free on the disk holding `path`.
pub fn free_space(path: &Path) -> Option<u64> {
    let out = Command::new("df").args(["-B1", "--output=avail"]).arg(path).stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    String::from_utf8(out.stdout).ok()?.lines().nth(1)?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meminfo() {
        let text = "MemTotal:       32768000 kB\nMemFree:  1000 kB\nMemAvailable:   16384000 kB\nSwapTotal: 8192 kB\nSwapFree: 4096 kB\n";
        let m = parse_meminfo(text).unwrap();
        assert_eq!(m.total, 32768000 * 1024);
        assert_eq!(m.available, 16384000 * 1024);
        assert_eq!((m.swap_total, m.swap_free), (8192 * 1024, 4096 * 1024));
        assert!(parse_meminfo("MemTotal: 1 kB\n").is_none());
    }

    #[test]
    fn nvidia_smi() {
        let gpus = parse_nvidia_smi("NVIDIA GeForce RTX 4070, 12282, 1071, 620.85.02, 3, 41, 8.9\nbroken line\n");
        assert_eq!(gpus.len(), 1);
        let g = &gpus[0];
        assert_eq!(g.name, "NVIDIA GeForce RTX 4070");
        assert_eq!((g.total_mib, g.used_mib, g.free_mib()), (12282, 1071, 11211));
        assert_eq!((g.utilization, g.temperature), (Some(3), Some(41)));
        assert_eq!(g.generation, Some(8.9));
        let no_temp = parse_nvidia_smi("X, 100, 10, 1.0, [N/A], [N/A]");
        assert_eq!((no_temp[0].temperature, no_temp[0].generation), (None, None));
    }
}
