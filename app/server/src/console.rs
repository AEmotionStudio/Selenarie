//! What Selenarie shows in its terminal: the start-up screen (logo, system,
//! settings, installed models, jobs, warnings, link) and, while it runs, one
//! line per event above a status area showing the job in progress.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::jobs::{Hub, Job, Status};
use crate::manifest::Manifest;
use crate::models::{Model, Shelf};
use crate::sysinfo::{self, Gpu, Memory};
use crate::{logo, term};

/// What making a splat asks for on the graphics card (stages/splat/run.py). Drawing a picture from words asks for more.
const JOB_GPU_MIB: u64 = 5000;
/// About what making a splat needs in system memory (Idol and TripoSplat took 2.3 GB; the rest is room for the other steps).
const JOB_RAM: u64 = 5 << 30;
const LOW_DISK: u64 = 20 << 30;
const BIG_JOBS: u64 = 20 << 30;

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// True when `m` runs in `job`: its switch, else the stage's default.
pub fn runs_in(job: &Job, m: &Manifest) -> bool {
    m.serves(&job.kind) && m.is_on(&job.params)
}

fn section(title: &str) -> String {
    let cols = term::width().clamp(40, 100);
    let rule = "━".repeat(cols.saturating_sub(title.chars().count() + 5));
    format!("\n{} {} {}", term::accent("━━"), term::accent(title), term::dim(&rule))
}

fn row(label: &str, value: &str) -> String {
    format!("  {} {value}", term::dim(&format!("{label:<12}")))
}

/// Join `parts` with ` · `, wrapping onto lines that start `indent` columns in.
fn wrap(parts: &[String], first: usize, indent: usize) -> Vec<String> {
    let max = term::width().saturating_sub(1).max(indent + 20);
    let sep = term::dim(" · ");
    let mut lines = vec![String::new()];
    let mut used = first;
    for part in parts {
        let len = term::visible_len(part);
        let line = lines.last_mut().expect("never empty");
        if line.is_empty() {
            line.push_str(part);
            used += len;
        } else if used + 3 + len <= max {
            line.push_str(&sep);
            line.push_str(part);
            used += 3 + len;
        } else {
            lines.push(part.clone());
            used = indent + len;
        }
    }
    lines
}

/// The logo with the wordmark beside it, stacked, or text only, to fit `cols`.
pub fn header(cols: usize) -> Vec<String> {
    let version = env!("CARGO_PKG_VERSION");
    let word = |i: usize| term::accent(logo::WORDMARK[i]);
    let word_width = logo::WORDMARK.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let logo_width = logo::LOGO.iter().map(|l| l.chars().count()).max().unwrap_or(0);
    let text = [
        term::dim("photo → Gaussian splat, video, web page"),
        format!("{} {}", term::dim(&format!("v{version} ·")), term::dim("runs on this machine only")),
        String::new(),
        format!("{} {}", term::dim("made by"), term::bold("Æmotion Studio")),
    ];
    let right_width = text.iter().map(|t| term::visible_len(t)).max().unwrap_or(0).max(word_width);
    let mut out = vec![String::new()];
    if cols >= 2 + logo_width + 3 + right_width {
        // Logo on the left; wordmark and text beside it, centred on it.
        let mut right: Vec<String> = vec![String::new(); 2];
        right.extend((0..logo::WORDMARK.len()).map(word));
        right.push(String::new());
        right.extend(text);
        let top = (logo::LOGO.len().saturating_sub(right.len())) / 2;
        for (i, line) in logo::LOGO.iter().enumerate() {
            let beside = i.checked_sub(top).and_then(|j| right.get(j)).cloned().unwrap_or_default();
            out.push(format!("  {}   {beside}", term::pad(&term::bold(line), logo_width)).trim_end().to_string());
        }
    } else if cols >= 2 + right_width.max(logo_width) {
        out.extend(logo::LOGO.iter().map(|l| format!("  {}", term::bold(l))));
        out.push(String::new());
        if cols >= word_width + 2 {
            out.extend((0..logo::WORDMARK.len()).map(|i| format!("  {}", word(i))));
        } else {
            out.push(format!("  {}", term::accent("Selenarie")));
        }
        out.push(String::new());
        out.extend(text.iter().filter(|t| !t.is_empty()).map(|t| format!("  {t}")));
    } else {
        out.push(format!("  {} {}", term::accent("Selenarie"), term::dim(&format!("v{version}"))));
        out.push(format!("  {} {}", term::dim("made by"), term::bold("Æmotion Studio")));
    }
    out
}

fn gpu_line(gpu: &Gpu) -> String {
    let mut parts = vec![
        term::bold(&gpu.name),
        format!("{} free of {}", gib(gpu.free_mib()), gib(gpu.total_mib)),
        term::dim(&format!("driver {}", gpu.driver)),
    ];
    if let Some(t) = gpu.temperature {
        parts.push(term::dim(&format!("{t} °C")));
    }
    parts.join(&term::dim(" · "))
}

fn gib(mib: u64) -> String {
    format!("{:.1} GB", mib as f64 / 1024.0)
}

fn memory_line(m: &Memory) -> String {
    let mut line = format!("{} free of {}", term::bytes(m.available), term::bytes(m.total));
    if m.swap_total > 0 {
        line.push_str(&term::dim(&format!(" · swap {} free of {}", term::bytes(m.swap_free), term::bytes(m.swap_total))));
    }
    line
}

/// Environment variables Selenarie or its stages read, as `NAME=value`.
fn knobs() -> Vec<String> {
    const OTHERS: [&str; 5] = ["HF_HUB_CACHE", "MAIN_COMFY_MODELS", "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "NO_COLOR"];
    let mut found: Vec<String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("STUDIO_") || OTHERS.contains(&k.as_str()))
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    found.sort();
    found
}

/// One row per stage: is its environment there, and its models.
fn stage_rows(root: &Path, manifests: &[Manifest], models: &[Model], warnings: &mut Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut missing_default = Vec::new();
    let shelf = Shelf::open(root, models);
    for m in manifests {
        let env_ok = m.program().exists();
        let found = m.check_installed(&shelf);
        let needed_missing = found.iter().any(|f| f.when_on && !f.ok());
        let symbol = if !env_ok || needed_missing {
            if m.on_by_default() { term::red("✗") } else { term::yellow("✗") }
        } else if m.on_by_default() {
            term::green("✓")
        } else {
            term::cyan("○")
        };
        let mut parts = Vec::new();
        if !env_ok {
            // Not the setup script itself: some of those download models, and only the page and `studio models` ask about licences.
            parts.push(term::red("environment missing → Models in the page"));
        }
        for f in &found {
            let option = !f.by_default && m.on_by_default();
            let name = if option { format!("{} {}", f.name, term::dim("(option)")) } else { f.name.clone() };
            if f.ok() {
                parts.push(if option { term::dim(&name) } else { name });
            } else {
                let how = f.setup.as_deref().map(|s| format!(" → {s}")).unwrap_or_default();
                let why = match &f.problem {
                    Some(p) if p.contains("accepted") => ": licence not accepted",
                    _ => "",
                };
                let text = format!("✗ {name}{why}{how}");
                parts.push(if f.by_default { term::red(&text) } else { term::yellow(&text) });
                if f.by_default {
                    missing_default.push(f.name.clone());
                }
            }
        }
        if parts.is_empty() {
            parts.push(term::dim("no models"));
        }
        let title = if m.on_by_default() { m.title.clone() } else { format!("{} {}", m.title, term::dim("· opt-in")) };
        let lead = format!("  {symbol} {} {} ", term::pad(&term::bold(&m.name), 9), term::pad(&title, 24));
        let indent = 2 + 2 + 9 + 1 + 24 + 1;
        for (i, line) in wrap(&parts, indent, indent).into_iter().enumerate() {
            out.push(if i == 0 { format!("{lead}{line}") } else { format!("{}{line}", " ".repeat(indent)) });
        }
        if !env_ok && m.on_by_default() {
            missing_default.push(format!("the {} environment", m.name));
        }
    }
    if !missing_default.is_empty() {
        warnings.push(format!("a job with default settings will stop: missing {}", missing_default.join(", ")));
    }
    out.push(term::dim("  ✓ ready  ○ opt-in stage, ready  ✗ missing  (option) used only when a setting picks it"));
    out
}

fn jobs_summary(hub: &Hub) -> Vec<String> {
    let jobs = hub.list();
    if jobs.is_empty() {
        return vec![row("Jobs", &term::dim("none yet: drop a photo in the page"))];
    }
    let count = |s: Status| jobs.iter().filter(|j| j.status == s).count();
    let mut parts = vec![term::bold(&format!("{} jobs", jobs.len()))];
    for (status, label, paint) in [
        (Status::Done, "done", term::green as fn(&str) -> String),
        (Status::Review, "waiting for a check", term::cyan),
        (Status::Failed, "failed or interrupted", term::red),
        (Status::Cancelled, "cancelled", term::yellow),
    ] {
        let n = count(status);
        if n > 0 {
            parts.push(paint(&format!("{n} {label}")));
        }
    }
    let (used, _) = hub.disk();
    let total: u64 = used.values().sum();
    let mut out = vec![row("Jobs", &parts.join(&term::dim(" · ")))];
    out.push(row("On disk", &format!("{} {}", term::bytes(total), term::dim(&format!("in {}", hub.root.join("jobs").display())))));
    if total > BIG_JOBS {
        out.push(row("", &term::dim("“Free space” in the page, or `studio slim`, deletes the versions from before the last rerun")));
    }
    if let Some(last) = jobs.first() {
        out.push(row("Latest", &format!("{} {}", last.name, term::dim(&format!("({:?}, {})", last.status, last.id)).to_lowercase())));
    }
    out
}

fn link_box(url: &str) -> Vec<String> {
    let inner = url.chars().count() + 10;
    if term::width() < inner + 4 {
        // Too narrow for a frame; keep the link on one unbroken line so it stays clickable.
        return vec![
            format!("  {}", term::accent("Open this link in your browser:")),
            String::new(),
            format!("  {}", term::underline(&term::bold(url))),
        ];
    }
    let edge = "─".repeat(inner);
    vec![
        format!("  {}", term::accent(&format!("╭{edge}╮"))),
        format!("  {}  {}  {}  {}", term::accent("│"), term::bold("Open"), term::underline(&term::bold(url)), term::accent("│")),
        format!("  {}", term::accent(&format!("╰{edge}╯"))),
    ]
}

/// The start-up screen of `studio serve`.
pub async fn banner(hub: &Hub, port: u16, url: &str) {
    let cols = term::width();
    let mut out = header(cols);
    let mut warnings = Vec::new();

    out.push(section("System"));
    let os = sysinfo::os_name().unwrap_or_else(|| "unknown".into());
    let kernel = sysinfo::kernel().map(|k| term::dim(&format!(" · kernel {k}"))).unwrap_or_default();
    out.push(row("OS", &format!("{os}{kernel}")));
    let (cpu, threads) = sysinfo::cpu();
    out.push(row("CPU", &format!("{} {}", cpu.unwrap_or_else(|| "unknown".into()), term::dim(&format!("· {threads} threads")))));
    match sysinfo::memory() {
        Some(m) => {
            out.push(row("Memory", &memory_line(&m)));
            if m.available < JOB_RAM {
                warnings.push(format!(
                    "{} of system memory free; making a splat needs about {}",
                    term::bytes(m.available),
                    term::bytes(JOB_RAM)
                ));
            }
        }
        None => out.push(row("Memory", &term::dim("unknown"))),
    }
    if !hub.unreadable.is_empty() {
        warnings.push(format!("the record of {} could not be read, so the page does not show it; its files are still in jobs/", hub.unreadable.join(", ")));
    }
    warnings.extend(crate::folders::theirs(&hub.root).problem.map(|why| format!("your ComfyUI: {why}")));
    warnings.extend(crate::models::setup_notice(&hub.root, &hub.models));
    let gpus = tokio::task::spawn_blocking(sysinfo::gpus).await.unwrap_or_default();
    if gpus.is_empty() {
        out.push(row("GPU", &term::yellow("no NVIDIA card found (nvidia-smi did not answer)")));
        warnings.push("no NVIDIA graphics card found; every model stage needs one".into());
    }
    let need_mib = std::env::var("STUDIO_MIN_FREE_GPU_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(JOB_GPU_MIB);
    for (i, gpu) in gpus.iter().enumerate() {
        out.push(row(if i == 0 { "GPU" } else { "" }, &gpu_line(gpu)));
        if i == 0 && gpu.free_mib() < need_mib {
            warnings.push(format!(
                "only {} of graphics memory free; a job needs about {}. Close other programs using the card",
                gib(gpu.free_mib()),
                gib(need_mib)
            ));
        }
    }
    let jobs_dir = hub.root.join("jobs");
    if let Some(free) = sysinfo::free_space(&jobs_dir) {
        out.push(row("Disk", &format!("{} free {}", term::bytes(free), term::dim("where jobs are kept"))));
        if free < LOW_DISK {
            warnings.push(format!("only {} free on disk; a job can write several hundred MB", term::bytes(free)));
        }
    }

    out.push(section("Settings"));
    out.push(row("Project", &term::dim(&hub.root.display().to_string())));
    out.push(row("Address", &format!("127.0.0.1:{port} {}", term::dim("· this machine only"))));
    if crate::jobs::has_systemd_run().await {
        let ram = std::env::var("STUDIO_MEM_MAX").unwrap_or_else(|_| {
            // As scripts/capped.sh works it out.
            let most = sysinfo::memory().map_or(20, |m| (m.total >> 30).saturating_sub(3).max(2));
            format!("{}G", most.min(20))
        });
        let swap = std::env::var("STUDIO_SWAP_MAX").unwrap_or_else(|_| "4G".into());
        out.push(row("Memory cap", &format!("{ram} RAM + {swap} swap per stage {}", term::dim("(STUDIO_MEM_MAX, STUDIO_SWAP_MAX)"))));
    } else {
        out.push(row("Memory cap", &term::yellow("off: no systemd session of yours")));
        warnings.push("stages run without a memory cap (there is no systemd session for you here); one that runs away can freeze the desktop".into());
    }
    let set = knobs();
    if set.is_empty() {
        out.push(row("Environment", &term::dim("no STUDIO_* variables set; defaults in use")));
    } else {
        let indent = 15;
        for (i, line) in wrap(&set.iter().map(|k| term::cyan(k)).collect::<Vec<_>>(), indent, indent).into_iter().enumerate() {
            out.push(if i == 0 { row("Environment", &line) } else { format!("{}{line}", " ".repeat(indent)) });
        }
    }
    let presets: Vec<String> = hub.presets.iter().map(|p| p.name.clone()).collect();
    if !presets.is_empty() {
        out.push(row("Presets", &term::dim(&presets.join(", "))));
    }

    out.push(section("Stages & models"));
    out.extend(stage_rows(&hub.root, &hub.manifests, &hub.models, &mut warnings));

    out.push(section("Jobs"));
    out.extend(jobs_summary(hub));

    if !hub.root.join("app/ui/dist/index.html").is_file() {
        warnings.push("the page has not been built (app/ui/dist is missing); start with scripts/studio.sh".into());
    }
    if !warnings.is_empty() {
        out.push(section("Warnings"));
        out.extend(warnings.iter().map(|w| format!("  {} {w}", term::yellow("⚠"))));
    }

    out.push(String::new());
    out.extend(link_box(url));
    out.push(format!("  {}", term::dim("The link carries a key for this session only. Ctrl-C stops the server.")));
    out.push(section("Activity"));
    term::print(&out.join("\n"));
}

/// Turns job updates into event lines and draws the status area.
pub struct Watcher {
    last: HashMap<String, Job>,
    started: HashMap<String, Instant>,
    gpu: Option<Gpu>,
    memory: Option<Memory>,
    free_disk: Option<u64>,
    ticks: u64,
}

impl Watcher {
    /// Start from the jobs as they are now, so old jobs are not reported.
    pub fn new(jobs: Vec<Job>) -> Watcher {
        Watcher {
            last: jobs.into_iter().map(|j| (j.id.clone(), j)).collect(),
            started: HashMap::new(),
            gpu: None,
            memory: None,
            free_disk: None,
            ticks: 0,
        }
    }

    /// Event lines for one message from the hub's broadcast.
    pub fn message(&mut self, text: &str, hub: &Hub) -> Vec<String> {
        let Ok(value) = serde_json::from_str::<Value>(text) else { return Vec::new() };
        if let Some(id) = value.get("deleted").and_then(Value::as_str) {
            let name = self.last.remove(id).map_or_else(|| id.to_string(), |j| j.name);
            return vec![format!("{} {} deleted", term::dim("−"), term::bold(&name))];
        }
        match serde_json::from_value::<Job>(value) {
            Ok(job) => self.job(job, &hub.manifests, &hub.root),
            Err(_) => Vec::new(),
        }
    }

    /// Catch up after missing messages.
    pub fn resync(&mut self, hub: &Hub) -> Vec<String> {
        hub.list().into_iter().flat_map(|job| self.job(job, &hub.manifests, &hub.root)).collect()
    }

    /// Compare `job` with how it was last seen.
    pub fn job(&mut self, job: Job, manifests: &[Manifest], root: &Path) -> Vec<String> {
        let mut lines = Vec::new();
        let old = self.last.get(&job.id).cloned();
        let old = old.as_ref();
        let name = term::bold(&term::fit(&job.name, 24));
        let old_status = old.map(|o| o.status);
        let stage_line = |symbol: String, stage: &str, text: String| {
            format!("{symbol} {name} {} {text}", term::pad(&term::cyan(stage), 9))
        };

        if old_status != Some(job.status) && matches!(job.status, Status::Queued) && old_status != Some(Status::Running) {
            lines.push(format!("{} {name} {}", term::dim("+"), term::dim("queued")));
        }
        if old_status != Some(job.status) && job.status == Status::Running {
            self.started.insert(job.id.clone(), Instant::now());
            lines.push(format!("{} {name} {}", term::accent("▶"), "started"));
        }

        for m in manifests {
            let Some(s) = job.stages.get(&m.name) else { continue };
            let before = old.and_then(|o| o.stages.get(&m.name)).map(|s| s.status);
            if before == Some(s.status) {
                continue;
            }
            let took = s.seconds.map(term::duration).unwrap_or_default();
            match s.status {
                Status::Running => lines.push(stage_line(term::accent("▸"), &m.name, term::dim(&m.title))),
                Status::Done if s.skipped => lines.push(stage_line(term::dim("–"), &m.name, term::dim("off, skipped"))),
                Status::Done => lines.push(stage_line(term::green("✓"), &m.name, format!("done {}", term::dim(&format!("in {took}"))))),
                Status::Review => lines.push(stage_line(term::cyan("◆"), &m.name, term::cyan("ready to check in the page"))),
                Status::Failed => {
                    let why = s.error.clone().unwrap_or_else(|| "stopped with an error".into());
                    lines.push(stage_line(term::red("✗"), &m.name, term::red(&format!("FAILED: {why}"))));
                    let log = root.join("jobs").join(&job.id).join("logs").join(format!("{}.log", m.name));
                    lines.push(format!("           {}", term::dim(&format!("log: {}", log.display()))));
                }
                Status::Cancelled if before == Some(Status::Running) => {
                    lines.push(stage_line(term::yellow("■"), &m.name, term::yellow("cancelled")))
                }
                _ => {}
            }
        }

        if old_status != Some(job.status) && old_status.is_some_and(Status::is_active) {
            let took = self
                .started
                .remove(&job.id)
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or_else(|| job.stages.values().filter_map(|s| s.seconds).sum());
            let took = term::dim(&format!("in {}", term::duration(took)));
            match job.status {
                Status::Done => lines.push(format!("{} {name} {} {took}", term::green("✓"), term::green("finished"))),
                Status::Review => lines.push(format!("{} {name} {}", term::cyan("◆"), term::cyan("waiting for you: look at the result in the page, then go on"))),
                Status::Failed => lines.push(format!("{} {name} {} {took}", term::red("✗"), term::red("failed"))),
                Status::Cancelled => lines.push(format!("{} {name} {}", term::yellow("■"), term::yellow("cancelled"))),
                _ => {}
            }
        }
        self.last.insert(job.id.clone(), job);
        lines
    }

    /// Refresh the machine readings: memory every tick, the GPU and disk every 5.
    pub async fn sample(&mut self, root: &Path) {
        self.memory = sysinfo::memory();
        if self.ticks.is_multiple_of(5) {
            self.gpu = tokio::task::spawn_blocking(sysinfo::gpus).await.ok().and_then(|g| g.into_iter().next());
            let jobs = root.join("jobs");
            self.free_disk = tokio::task::spawn_blocking(move || sysinfo::free_space(&jobs)).await.ok().flatten();
        }
        self.ticks += 1;
    }

    /// The status area: the running job and the machine.
    pub fn status(&self, hub: &Hub, page: Option<&str>) -> Vec<String> {
        let mut lines = vec![term::dim(&"─".repeat(term::width().saturating_sub(1).clamp(10, 100)))];
        let running = self.last.values().find(|j| j.status == Status::Running);
        let queued = hub.queue_len();
        match running {
            Some(job) => {
                let stages: Vec<&Manifest> = hub.manifests.iter().filter(|m| job.stages.contains_key(&m.name) && runs_in(job, m)).collect();
                let current = stages.iter().enumerate().find(|(_, m)| job.stages[&m.name].status == Status::Running);
                let job_time = self.started.get(&job.id).map(|t| term::duration(t.elapsed().as_secs_f64()));
                match current {
                    Some((i, m)) => {
                        let s = &job.stages[&m.name];
                        let fraction = s.fraction.unwrap_or(0.0);
                        let stage_time = s.started.map(|t| term::duration(now_secs().saturating_sub(t) as f64)).unwrap_or_default();
                        lines.push(format!(
                            "{} {}  {} {}  {} {:>3.0}%  {}",
                            term::accent("▶"),
                            term::bold(&term::fit(&job.name, 24)),
                            term::cyan(&m.title),
                            term::dim(&format!("{}/{}", i + 1, stages.len())),
                            term::bar(fraction, 24),
                            fraction * 100.0,
                            term::dim(&format!("{stage_time}{}", job_time.map(|t| format!(" · job {t}")).unwrap_or_default())),
                        ));
                        let message = s.message.clone().unwrap_or_default();
                        lines.push(format!("  {}", term::dim(&message)));
                    }
                    None => lines.push(format!("{} {} {}", term::accent("▶"), term::bold(&job.name), term::dim("starting…"))),
                }
            }
            None => {
                let waiting = self.last.values().filter(|j| j.status == Status::Review).count();
                let mut idle = format!("{} {}", term::green("●"), "idle");
                if waiting > 0 {
                    idle.push_str(&term::cyan(&format!(" · {waiting} waiting for a check")));
                }
                lines.push(idle);
            }
        }
        let mut machine = Vec::new();
        if queued > 0 {
            machine.push(term::yellow(&format!("{queued} queued")));
        }
        if let Some(g) = &self.gpu {
            let mut text = format!("GPU {}/{}", gib(g.used_mib), gib(g.total_mib));
            if let Some(u) = g.utilization {
                text.push_str(&format!(" {u}%"));
            }
            if let Some(t) = g.temperature {
                text.push_str(&format!(" {t}°C"));
            }
            machine.push(text);
        }
        if let Some(m) = &self.memory {
            machine.push(format!("RAM {} free", term::bytes(m.available)));
        }
        if let Some(d) = self.free_disk {
            machine.push(format!("disk {} free", term::bytes(d)));
        }
        if let Some(url) = page {
            let room = term::width().saturating_sub(term::visible_len(&machine.join(" · ")) + 6);
            if url.chars().count() + 6 <= room {
                machine.push(format!("open {url}"));
            }
        }
        lines.push(format!("  {}", term::dim(&machine.join(" · "))));
        lines
    }
}

/// Report events and keep the status area up to date until the server stops.
pub async fn watch(hub: Arc<Hub>, url: String) {
    let mut events = hub.subscribe();
    let mut watcher = Watcher::new(hub.list());
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    loop {
        tokio::select! {
            message = events.recv() => match message {
                Ok(text) => watcher.message(&text, &hub).iter().for_each(|l| term::log(l)),
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => watcher.resync(&hub).iter().for_each(|l| term::log(l)),
                Err(_) => return,
            },
            _ = tick.tick() => {
                watcher.sample(&hub.root).await;
                term::status(watcher.status(&hub, Some(&url)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::StageState;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    fn manifests() -> Vec<Manifest> {
        ["cutout", "splat"]
            .iter()
            .map(|n| Manifest::parse(&format!("name = \"{n}\"\ntitle = \"T\"\ncommand = [\"run\"]\n"), &PathBuf::from(format!("/x/stages/{n}"))).unwrap())
            .collect()
    }

    fn job(status: Status, stages: &[(&str, Status)]) -> Job {
        let mut map = BTreeMap::new();
        for (name, s) in stages {
            let mut state: StageState = serde_json::from_value(serde_json::json!({"status": s})).unwrap();
            if *s == Status::Failed {
                state.error = Some("CUDA out of memory".into());
            }
            if *s == Status::Done {
                state.seconds = Some(42.0);
            }
            map.insert(name.to_string(), state);
        }
        serde_json::from_value(serde_json::json!({"id": "j1", "name": "frog", "created": 0, "status": status, "stages": map})).unwrap()
    }

    fn events(w: &mut Watcher, j: Job) -> Vec<String> {
        w.job(j, &manifests(), Path::new("/root"))
    }

    #[test]
    fn events_follow_a_job() {
        let mut w = Watcher::new(vec![]);
        let queued = events(&mut w, job(Status::Queued, &[("cutout", Status::Queued), ("splat", Status::Queued)]));
        assert_eq!(queued.len(), 1);
        assert!(queued[0].contains("queued"));

        let started = events(&mut w, job(Status::Running, &[("cutout", Status::Running), ("splat", Status::Queued)]));
        assert!(started[0].contains("started") && started[1].contains("cutout"), "{started:?}");

        let done = events(&mut w, job(Status::Running, &[("cutout", Status::Done), ("splat", Status::Running)]));
        assert!(done[0].contains("cutout") && done[0].contains("done") && done[0].contains("42 s"), "{done:?}");
        assert!(done[1].contains("splat"));

        let failed = events(&mut w, job(Status::Failed, &[("cutout", Status::Done), ("splat", Status::Failed)]));
        assert!(failed[0].contains("FAILED: CUDA out of memory"), "{failed:?}");
        assert!(failed[1].contains("/root/jobs/j1/logs/splat.log"));
        assert!(failed[2].contains("failed"));
        assert_eq!(failed.len(), 3);

        assert!(events(&mut w, job(Status::Failed, &[("cutout", Status::Done), ("splat", Status::Failed)])).is_empty(), "no change, no line");
    }

    #[test]
    fn known_jobs_are_quiet_and_reviews_are_announced() {
        let mut w = Watcher::new(vec![job(Status::Done, &[("cutout", Status::Done)])]);
        assert!(events(&mut w, job(Status::Done, &[("cutout", Status::Done)])).is_empty());
        events(&mut w, job(Status::Running, &[("cutout", Status::Running)]));
        let review = events(&mut w, job(Status::Review, &[("cutout", Status::Review)]));
        assert!(review.iter().any(|l| l.contains("ready to check")));
        assert!(review.iter().any(|l| l.contains("waiting for you")));
    }

    #[test]
    fn header_fits_the_terminal() {
        for cols in [120, 79, 60, 30] {
            let lines = header(cols);
            let widest = lines.iter().map(|l| term::visible_len(l)).max().unwrap();
            assert!(widest <= cols, "{cols} columns: a line is {widest} wide");
        }
        assert!(header(120).iter().any(|l| l.contains('█') && l.contains("▀▀██")), "logo and wordmark side by side");
        assert!(!header(30).iter().any(|l| l.contains('█')), "text only when narrow");
    }
}
