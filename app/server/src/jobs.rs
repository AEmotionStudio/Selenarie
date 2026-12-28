//! Job folders, the single-slot queue and the stage runner.
//!
//! One job is one photo, description or splat file going through the stages of its kind. Only one stage process runs
//! at a time on the whole machine, because each needs most of the GPU.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::{Notify, broadcast};

use crate::console::runs_in;
use crate::downloads::Downloads;
use crate::manifest::{self, Manifest};
use crate::models::{self, Model, Shelf, UsedModel};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Pending,
    Queued,
    Running,
    Done,
    /// Stopped on purpose so the user can look at a result before going on.
    Review,
    Failed,
    Cancelled,
}

impl Status {
    pub fn is_active(self) -> bool {
        matches!(self, Status::Queued | Status::Running)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageState {
    pub status: Status,
    #[serde(default)]
    pub fraction: Option<f64>,
    #[serde(default)]
    pub message: Option<String>,
    #[serde(default)]
    pub started: Option<u64>,
    #[serde(default)]
    pub seconds: Option<f64>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub outputs: BTreeMap<String, String>,
    /// The stage was switched off and did nothing.
    #[serde(default)]
    pub skipped: bool,
    /// What the user should know about the result: a doubt, or why a stage that was switched on did nothing.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// The models that made the result, with what their licences allow.
    #[serde(default)]
    pub models: Vec<UsedModel>,
    /// Kept from the version before, because nothing it depends on had changed.
    #[serde(default)]
    pub reused: bool,
}

impl StageState {
    fn new(status: Status) -> Self {
        StageState { status, fraction: None, message: None, started: None, seconds: None, error: None, outputs: BTreeMap::new(), skipped: false, warnings: Vec::new(), models: Vec::new(), reused: false }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub name: String,
    pub created: u64,
    pub status: Status,
    /// What the job makes. Only the stages whose `kinds` name it take part.
    #[serde(default = "object")]
    pub kind: String,
    /// Stop after the cut-out and wait for the user's go-ahead.
    #[serde(default)]
    pub review: bool,
    /// Settings per stage, as supplied by the user (defaults are not stored).
    #[serde(default)]
    pub params: Map<String, Value>,
    #[serde(default)]
    pub stages: BTreeMap<String, StageState>,
    /// Set while the job waits in the queue, so that a restart can put it back.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub waiting: Option<Waiting>,
    /// What the job had made before its stages were last run again.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous: Option<Previous>,
    /// Why the last change could not be written to `job.json`. Until it can, a restart would forget that change.
    #[serde(default, skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub unsaved: Option<String>,
    /// Why its turn has come and it does not begin yet.
    #[serde(default, skip_deserializing, skip_serializing_if = "Option::is_none")]
    pub held: Option<String>,
}

/// A job's place in the queue, and how to undo the request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Waiting {
    /// First stage to run; none means all of them.
    from: Option<String>,
    resume: bool,
    /// Milliseconds since 1970: the order of the queue.
    at: u64,
    was: Status,
    /// The settings from before the request, if it changed them.
    params: Option<Map<String, Value>>,
}

/// The version of a job from before a rerun. The folders of its stages, from `from` on, lie in `<job>/previous`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Previous {
    pub from: String,
    pub status: Status,
    pub params: Map<String, Value>,
    pub stages: BTreeMap<String, StageState>,
}

/// Where the results that a rerun replaces were put.
enum Aside {
    /// Nowhere: there was nothing to keep, or it is written over.
    Nothing,
    /// `PREVIOUS`: they become the job's earlier version.
    Previous,
    /// `UNDO`: they come back if the rerun is cancelled early, and go when it is done.
    Undo(Previous),
}

/// Folder inside a job that holds the version from before the last rerun.
const PREVIOUS: &str = "previous";
/// Holds what a rerun replaces while it runs, when the earlier version is kept for an older splat.
/// Stages look here too for costly files (`Stage.earlier` in stagelib.py).
const UNDO: &str = "undo";
/// Says inside `UNDO` how the job was, so that a run that broke off can be undone after a restart.
const UNDO_NOTE: &str = "before.json";
/// Where a stage may put what it needs only while it runs.
const WORK: &str = "work";
/// Extras made from the finished model. They do not count when two versions are compared for how far they got.
const EXTRAS: [&str; 2] = ["render", EXPORT];
/// The stage and setting that hold the parts removed by hand, in the axes of the splat that stage is given.
const CUTS: (&str, &str) = ("finish", "edits");
/// Takes seconds and changes no model, so running it again keeps no earlier version.
const EXPORT: &str = "export";
/// No work begins with less than this free on the disk. The largest jobs so far, people as filmed, take about 1 GB,
/// and a full disk harms the files of other programs as well.
const LEAST_FREE: u64 = 4_000_000_000;

/// One turn of a job in the queue.
#[derive(Debug, Clone)]
struct Turn {
    id: String,
    steps: Vec<Step>,
    /// First stage that is run again: an index into the manifests.
    start: usize,
    /// A stage that was waiting for review and stays as it is.
    kept: Option<String>,
    resume: bool,
}

/// One stage run. `force` overrides a setting for this run only; `pause`
/// means the job stops for review after it.
#[derive(Debug, Clone)]
struct Step {
    stage: String,
    force: Option<(String, Value)>,
    pause: bool,
}

struct Cancel {
    flag: AtomicBool,
    notify: Notify,
}

struct Inner {
    jobs: BTreeMap<String, Job>,
    queue: VecDeque<Turn>,
    running: Option<(String, Arc<Cancel>)>,
}

pub struct Hub {
    pub root: PathBuf,
    pub manifests: Vec<Manifest>,
    pub models: Vec<Model>,
    pub presets: Vec<manifest::Preset>,
    /// Job folders whose job.json could not be read; they are left alone and not shown.
    pub unreadable: Vec<String>,
    /// Held for as long as this process lives, so two never run jobs at once.
    _lock: std::fs::File,
    inner: Mutex<Inner>,
    wake: Notify,
    events: broadcast::Sender<String>,
    /// Models being fetched for the page.
    pub downloads: Downloads,
    /// Held while a job runs, and while a setup script changes the programs that jobs use.
    pub programs: tokio::sync::Mutex<()>,
    /// Bytes that have to be free on the disk before work begins (see `LEAST_FREE`).
    least_free: AtomicU64,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64)
}

fn random_hex(bytes: usize) -> std::io::Result<String> {
    use std::io::Read;
    let mut buf = vec![0u8; bytes];
    std::fs::File::open("/dev/urandom")?.read_exact(&mut buf)?;
    Ok(buf.iter().map(|b| format!("{b:02x}")).collect())
}

/// A fresh secret for the browser session.
pub fn new_token() -> std::io::Result<String> {
    random_hex(32)
}

/// Image type from the first bytes of a file. Only these are accepted as photos.
pub fn sniff_image(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else if head.starts_with(b"\xff\xd8\xff") {
        Some("jpg")
    } else if head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        Some("webp")
    } else {
        None
    }
}

/// How much of a file is read to tell its type.
pub const HEAD: usize = 64;

/// Video type from the first bytes of a file.
pub fn sniff_video(head: &[u8]) -> Option<&'static str> {
    if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        return Some("gif");
    }
    if head.starts_with(b"\x1a\x45\xdf\xa3") {
        // Matroska, of which WebM is a part. MKV is refused: browsers do not show it.
        return head.windows(4).any(|w| w == b"webm").then_some("webm");
    }
    match (head.get(4..8)?, head.get(8..12)?) {
        (b"ftyp", b"qt  ") => Some("mov"),
        // Photos (HEIC, AVIF) and sound (M4A) come in the same container.
        (b"ftyp", brand) if [&b"hei"[..], b"hev", b"mif", b"msf", b"avi", b"M4A", b"M4B", b"crx"].iter().any(|b| brand.starts_with(b)) => None,
        (b"ftyp", _) => Some("mp4"),
        (b"moov" | b"mdat" | b"wide", _) => Some("mov"), // QuickTime from before there was an ftyp
        _ => None,
    }
}

/// Type of a recording from the first bytes of a file.
pub fn sniff_sound(head: &[u8]) -> Option<&'static str> {
    if head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WAVE" {
        return Some("wav");
    }
    match head {
        [b'f', b'L', b'a', b'C', ..] => Some("flac"),
        [b'O', b'g', b'g', b'S', ..] => Some("ogg"),
        [b'I', b'D', b'3', ..] => Some("mp3"),
        [0xff, second, ..] if second & 0xe6 == 0xe2 => Some("mp3"), // a frame of layer 3
        [_, _, _, _, b'f', b't', b'y', b'p', b'M', b'4', b'A' | b'B', ..] => Some("m4a"),
        // Phones and browsers record into the containers of videos, with or without pictures.
        _ => sniff_video(head).filter(|kind| *kind != "gif"),
    }
}

/// Splat type from the file name, cross-checked with the content where possible.
pub fn sniff_splat(file_name: &str, head: &[u8]) -> Option<&'static str> {
    let lower = file_name.to_ascii_lowercase();
    if lower.ends_with(".ply") {
        head.starts_with(b"ply").then_some("ply")
    } else if lower.ends_with(".spz") {
        // Gzip up to version 3, "NGSP" from version 4 on.
        (head.starts_with(b"\x1f\x8b") || head.starts_with(b"NGSP")).then_some("spz")
    } else if lower.ends_with(".sog") {
        head.starts_with(b"PK").then_some("sog")
    } else if lower.ends_with(".ksplat") {
        Some("ksplat")
    } else if lower.ends_with(".splat") {
        Some("splat")
    } else {
        None
    }
}

/// The kind of job that makes one object from a picture or a description.
pub const OBJECT: &str = "object";

fn object() -> String {
    OBJECT.into()
}

/// Where the concept stage writes the picture it draws from a description.
pub const CONCEPT_IMAGE: &str = "concept/image.png";

/// Longest description accepted, in characters.
pub const PROMPT_MAX_CHARS: usize = 2000;

/// A description for the concept stage: trimmed, spaces evened out, line breaks
/// kept, other control characters dropped. Refused when empty or too long.
pub fn clean_prompt(text: &str) -> Result<String, String> {
    let kept: String = text.chars().map(|c| if c == '\t' || c == '\r' { ' ' } else { c }).filter(|c| *c == '\n' || !c.is_control()).collect();
    let lines: Vec<String> = kept.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect();
    let text = lines.join("\n").trim().to_string();
    if text.is_empty() {
        return Err("The description is empty.".into());
    }
    if text.chars().count() > PROMPT_MAX_CHARS {
        return Err(format!("The description is longer than {PROMPT_MAX_CHARS} characters."));
    }
    Ok(text)
}

/// A job name from a description: its first line, at most 80 characters.
pub fn name_from_prompt(prompt: &str) -> String {
    let first = prompt.lines().next().unwrap_or("").trim();
    let name: String = first.chars().take(80).collect();
    if name.is_empty() { "Untitled".into() } else { name }
}

/// The kinds of file a job can be given. A stage takes one by giving a path setting the `role` of that name in its
/// stage.toml, so nothing here has to know which stages there are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Upload {
    Image,
    Splat,
    /// How it should move. On its own it starts a job as well: its first frame is then the photo.
    Video,
    /// One more photo of what is in the photo, from another side, with its number: 1 for the first one after it.
    View(u8),
    /// One photo of a place, with its number from 1.
    Photo(u16),
    /// A video of walking through a place.
    Walk,
    /// A recording for a head that is there already to talk along with.
    Voice,
}

/// How many more photos of the same object or person a job takes, and where they are kept.
pub const MOST_VIEWS: usize = 7;
const VIEWS: &str = "input/views";
/// How many photos of a place a job takes, and where they are kept.
pub const MOST_PHOTOS: usize = 200;
/// Splats can be fitted from this many photos on. Fewer are looked at all at once, and a single one takes a way of its own.
const FEWEST_PHOTOS: usize = 8;
const PHOTOS: &str = "input/photos";
/// What makes a splat from several photos, unless the job says otherwise. For people that is lhmpp, which has to be asked for.
const FOR_VIEWS: (&str, &str, &str) = ("splat", "model", "reconviagen");
/// The models whose splats can move by themselves, and what those then follow instead of a film (`drive.follow`).
const MOVED_BY: [(&str, &str); 2] = [("lhmpp", "skeleton"), ("uika", "face")];

/// What a splat follows when nothing else is chosen, by what the splat stage made beside it. None: a film.
pub fn follows(outputs: &BTreeMap<String, String>) -> Option<&'static str> {
    MOVED_BY.iter().map(|(_, follow)| *follow).find(|follow| outputs.contains_key(*follow))
}

/// Whether a job can start from these files, with or without a description.
pub fn check_start(uploads: &[Upload], prompt: bool) -> Result<(), String> {
    if uploads.contains(&Upload::Voice) {
        return Err("A recording is for a talking head that is finished: make the head first.".into());
    }
    let video = uploads.contains(&Upload::Video);
    let photos = uploads.iter().filter(|u| matches!(u, Upload::Photo(_))).count();
    if photos > 0 || uploads.contains(&Upload::Walk) {
        return match (photos, uploads.len()) {
            _ if prompt => Err("A place cannot be made from a description.".into()),
            (0, 1) => Ok(()),
            (n, all) if n < all => Err("A place is made from photos or from one video, and from nothing else.".into()),
            (n, _) if n > MOST_PHOTOS => Err(format!("At most {MOST_PHOTOS} photos of a place can be used.")),
            _ => Ok(()),
        };
    }
    let views = uploads.iter().filter(|u| matches!(u, Upload::View(_))).count();
    if views > MOST_VIEWS {
        return Err(format!("At most {} photos of one object or person can be used.", MOST_VIEWS + 1));
    }
    if views > 0 && !uploads.contains(&Upload::Image) {
        return Err("More photos need a first one, sent as the photo.".into());
    }
    match uploads.iter().filter(|u| matches!(u, Upload::Image | Upload::Splat)).count() + usize::from(prompt) {
        0 if !video => Err("A photo, a description, a video or a splat file is required.".into()),
        1 if video && prompt => Err("A drawn picture never has the pose a video starts in. Give the video alone, or say in words how it should move.".into()),
        0 | 1 => Ok(()),
        _ => Err("Give one of these: a photo, a description or a splat file.".into()),
    }
}

impl Upload {
    pub fn from_field(name: &str) -> Option<Upload> {
        match name {
            "image" => Some(Upload::Image),
            "splat" => Some(Upload::Splat),
            "video" => Some(Upload::Video),
            "view" => Some(Upload::View(1)),
            "photo" => Some(Upload::Photo(1)),
            "walk" => Some(Upload::Walk),
            "voice" => Some(Upload::Voice),
            _ => None,
        }
    }

    /// The role that marks the settings this file goes to.
    pub fn role(self) -> &'static str {
        match self {
            Upload::Image => "image",
            Upload::Splat => "splat",
            Upload::Video => "video",
            Upload::View(_) => "views",
            Upload::Photo(_) => "photos",
            Upload::Walk => "walk",
            Upload::Voice => "voice",
        }
    }

    /// The kind of job that starts from this file.
    pub fn job_kind(self) -> &'static str {
        match self {
            Upload::Image | Upload::Video | Upload::View(_) | Upload::Voice => OBJECT,
            Upload::Splat => "import",
            Upload::Photo(_) | Upload::Walk => "place",
        }
    }

    /// What to call it when a file of another type was sent.
    pub fn wanted(self) -> &'static str {
        match self {
            Upload::Image | Upload::View(_) | Upload::Photo(_) => "a PNG, JPEG or WebP image",
            Upload::Splat => "a Gaussian splat (PLY, SPZ, SOG, SPLAT or KSPLAT)",
            Upload::Video | Upload::Walk => "a video (MP4, MOV, WebM or GIF)",
            Upload::Voice => "a recording (WAV, MP3, M4A, OGG or FLAC)",
        }
    }

    pub fn max_bytes(self) -> u64 {
        match self {
            Upload::Image | Upload::View(_) | Upload::Photo(_) => 64 * 1024 * 1024,
            Upload::Splat | Upload::Video | Upload::Walk => 1024 * 1024 * 1024,
            Upload::Voice => 256 * 1024 * 1024,
        }
    }

    /// Path inside the job folder for this upload, or None when the content is not accepted.
    pub fn target(self, file_name: &str, head: &[u8]) -> Option<String> {
        match self {
            Upload::Image => sniff_image(head).map(|e| format!("input/image.{e}")),
            Upload::Splat => sniff_splat(file_name, head).map(|e| format!("input/splat.{e}")),
            Upload::Video => sniff_video(head).map(|e| format!("input/video.{e}")),
            Upload::View(n) => sniff_image(head).map(|e| format!("{VIEWS}/{n}.{e}")),
            Upload::Photo(n) => sniff_image(head).map(|e| format!("{PHOTOS}/{n:03}.{e}")),
            Upload::Walk => sniff_video(head).map(|e| format!("input/walk.{e}")),
            Upload::Voice => sniff_sound(head).map(|e| format!("input/voice.{e}")),
        }
    }
}

impl Hub {
    pub fn open(root: PathBuf) -> Result<Arc<Hub>, String> {
        let manifests = manifest::load_all(&root)?;
        let models = models::load(&root)?;
        let presets = manifest::load_presets(&root, &manifests)?;
        let jobs_dir = root.join("jobs");
        std::fs::create_dir_all(&jobs_dir).map_err(|e| format!("{}: {e}", jobs_dir.display()))?;
        // One Selenarie at a time: a second one would run its own queue and
        // fight the first for the graphics card.
        let lock_path = jobs_dir.join(".lock");
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(|e| format!("{}: {e}", lock_path.display()))?;
        if lock.try_lock().is_err() {
            return Err("Selenarie is already running here (the page's server, or another command). \
                        Use the page, or stop the other one first."
                .into());
        }
        let (mut jobs, mut unreadable) = (BTreeMap::new(), Vec::new());
        for entry in std::fs::read_dir(&jobs_dir).map_err(|e| e.to_string())?.flatten() {
            let file = entry.path().join("job.json");
            let Ok(text) = std::fs::read_to_string(&file) else { continue };
            let Ok(mut job) = serde_json::from_str::<Job>(&text) else {
                unreadable.push(entry.file_name().to_string_lossy().into_owned());
                continue;
            };
            if entry.file_name().to_str() != Some(job.id.as_str()) || !manifest::is_safe_name(&job.id) {
                continue;
            }
            // Nothing survives a restart of the server: whatever was running is gone.
            // A job that was only waiting keeps its place (see `requeue_waiting`).
            if job.status == Status::Running || (job.status == Status::Queued && job.waiting.is_none()) {
                job.status = Status::Failed;
                for state in job.stages.values_mut() {
                    if state.status == Status::Running {
                        state.status = Status::Failed;
                        state.error = Some("Interrupted: the server was stopped while this was running.".into());
                    } else if state.status == Status::Queued {
                        state.status = Status::Cancelled;
                    }
                }
            }
            jobs.insert(job.id.clone(), job);
        }
        let (events, _) = broadcast::channel(256);
        let hub = Hub {
            root,
            manifests,
            models,
            presets,
            unreadable,
            _lock: lock,
            inner: Mutex::new(Inner { jobs, queue: VecDeque::new(), running: None }),
            wake: Notify::new(),
            events,
            downloads: Downloads::default(),
            programs: tokio::sync::Mutex::new(()),
            // The tests should not depend on how full the disk is.
            least_free: AtomicU64::new(if cfg!(test) { 0 } else { least_free() }),
        };
        hub.stop_leftovers(); // before anything is put back where it may still be writing
        let ids: Vec<String> = hub.lock().jobs.keys().cloned().collect();
        for id in ids {
            hub.update(&id, |_| {});
            hub.restore(&id);
        }
        Ok(Arc::new(hub))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn manifest(&self, name: &str) -> Option<&Manifest> {
        self.manifests.iter().find(|m| m.name == name)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<String> {
        self.events.subscribe()
    }

    pub fn list(&self) -> Vec<Job> {
        let mut jobs: Vec<Job> = self.lock().jobs.values().cloned().collect();
        jobs.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
        jobs
    }

    pub fn get(&self, id: &str) -> Option<Job> {
        self.lock().jobs.get(id).cloned()
    }

    /// Folder of a known job. Unknown ids get nothing, so an id can never be used as a path.
    pub fn job_dir(&self, id: &str) -> Option<PathBuf> {
        self.lock().jobs.contains_key(id).then(|| self.root.join("jobs").join(id))
    }

    /// Change a job, save it to `job.json` and tell every listener.
    fn update(&self, id: &str, change: impl FnOnce(&mut Job)) {
        // Saved while the lock is held, so an older state can never be written over a newer one.
        let mut inner = self.lock();
        let Some(job) = inner.jobs.get_mut(id) else { return };
        change(job);
        let failed_before = job.unsaved.take().is_some();
        let held = job.held.take(); // means nothing after a restart
        let text = serde_json::to_string_pretty(job);
        job.held = held;
        let Ok(text) = text else { return };
        let dir = self.root.join("jobs").join(id);
        let tmp = dir.join("job.json.tmp");
        if let Err(e) = std::fs::write(&tmp, &text).and_then(|()| std::fs::rename(&tmp, dir.join("job.json"))) {
            job.unsaved = Some(e.to_string());
            if !failed_before {
                crate::term::log(&crate::term::red(&format!("“{}” could not be saved: {e}", job.name)));
            }
        }
        if let Ok(line) = serde_json::to_string(job) {
            let _ = self.events.send(line);
        }
    }

    /// Bytes free on the disk when they are too few to begin any work.
    fn short_of_space(&self) -> Option<u64> {
        crate::sysinfo::free_space(&self.root.join("jobs")).filter(|free| *free < self.least_free.load(Ordering::Relaxed))
    }

    /// Refuse a request the disk has no room for, before anything is set aside for it.
    fn check_space(&self) -> Result<(), String> {
        let gb = |bytes: u64| bytes as f64 / 1e9;
        self.short_of_space().map_or(Ok(()), |free| {
            let least = gb(self.least_free.load(Ordering::Relaxed));
            Err(format!("Only {:.1} GB are free on the disk, and {least:.0} GB are needed to begin. Delete jobs you no longer need, or make room elsewhere.", gb(free)))
        })
    }

    /// It broke off between moving the results of a job to `PREVIOUS` and noting that. The version that was there before
    /// had been deleted by then, so what lies there is what the job still calls its own.
    fn bring_back(&self, id: &str) {
        let Some(job) = self.get(id).filter(|j| j.status == Status::Queued) else { return };
        let dir = self.root.join("jobs").join(id);
        let lost = |name: &String| job.stages.get(name).is_some_and(|s| !s.outputs.is_empty()) && !dir.join(name).exists() && dir.join(PREVIOUS).join(name).exists();
        let names: Vec<&String> = self.manifests.iter().map(|m| &m.name).filter(|n| lost(n)).collect();
        if !names.is_empty() && move_folders(&names, &dir.join(PREVIOUS), &dir).is_ok() {
            self.update(id, |j| j.previous = None);
        }
    }

    /// After a crash or a power cut in the middle of a rerun: put back what it was to replace, unless it had finished
    /// a stage by then. That is what cancelling it would have done.
    fn restore(&self, id: &str) {
        self.bring_back(id);
        let undo = self.root.join("jobs").join(id).join(UNDO);
        let Some(before) = std::fs::read(undo.join(UNDO_NOTE)).ok().and_then(|b| serde_json::from_slice::<Previous>(&b).ok()) else { return };
        let Some(job) = self.get(id) else { return };
        let Some(start) = self.manifests.iter().position(|m| m.name == before.from) else { return };
        if job.status == Status::Queued {
            // It broke off while the results were being set aside: the job itself still knows them as they were.
            let names: Vec<&String> = self.manifests[start..].iter().map(|m| &m.name).filter(|n| !self.root.join("jobs").join(id).join(n).exists()).collect();
            let _ = move_folders(&names, &undo, &self.root.join("jobs").join(id));
            return;
        }
        let made = self.manifests[start..].iter().any(|m| job.stages.get(&m.name).is_some_and(|s| s.status == Status::Done && !s.outputs.is_empty()));
        // With the job done or cancelled, only the tidying up was missed, and the next rerun does that.
        if job.status == Status::Failed && !made {
            let _ = self.undo(id, before);
        }
    }

    /// Validate settings for all stages: `{"cutout": {...}, "splat": {...}}`.
    pub fn validate_params(&self, given: &Value) -> Result<Map<String, Value>, String> {
        let mut out = Map::new();
        let Some(by_stage) = given.as_object() else {
            return if given.is_null() { Ok(out) } else { Err("settings must be an object keyed by stage".into()) };
        };
        for (stage, settings) in by_stage {
            let m = self.manifest(stage).ok_or_else(|| format!("unknown stage {stage:?}"))?;
            let settings = settings.as_object().ok_or_else(|| format!("{stage}: settings must be an object"))?;
            out.insert(stage.clone(), Value::Object(m.validate(settings)?));
        }
        Ok(out)
    }

    /// Make an empty job folder and return its id and path.
    pub fn new_job_dir(&self) -> Result<(String, PathBuf), String> {
        let id = format!("{:08x}-{}", now(), random_hex(3).map_err(|e| e.to_string())?);
        let dir = self.root.join("jobs").join(&id);
        std::fs::create_dir_all(dir.join("input")).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(dir.join("logs")).map_err(|e| e.to_string())?;
        Ok((id, dir))
    }

    /// Copy a local file into a new job's input folder (command-line use).
    pub fn import_file(&self, dir: &Path, kind: Upload, source: &Path) -> Result<String, String> {
        use std::io::Read;
        let meta = std::fs::metadata(source).map_err(|e| format!("{}: {e}", source.display()))?;
        if !meta.is_file() || meta.len() > kind.max_bytes() {
            return Err(format!("{}: not a file, or larger than allowed", source.display()));
        }
        let mut head = [0u8; HEAD];
        let n = std::fs::File::open(source).and_then(|mut f| f.read(&mut head)).map_err(|e| e.to_string())?;
        let name = source.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let rel = kind
            .target(name, &head[..n])
            .ok_or_else(|| format!("{}: not an accepted file type", source.display()))?;
        let target = dir.join(&rel);
        std::fs::create_dir_all(target.parent().unwrap_or(dir)).map_err(|e| e.to_string())?;
        std::fs::copy(source, target).map_err(|e| e.to_string())?;
        Ok(rel)
    }

    /// True when a job can be given several photos of one object or person (the cut-out stage reads them).
    pub fn takes_views(&self) -> bool {
        self.manifests.iter().any(|m| m.settings.iter().any(|s| s.role.as_deref() == Some(Upload::View(1).role())))
    }

    /// True when a job can make a place (the place stage is installed).
    pub fn takes_places(&self) -> bool {
        self.manifests.iter().any(|m| m.settings.iter().any(|s| s.role.as_deref() == Some(Upload::Walk.role())))
    }

    /// True when jobs can be started from a description (the concept stage is installed).
    pub fn takes_prompts(&self) -> bool {
        self.manifest("concept").is_some_and(|m| m.setting("prompt").is_some() && m.setting("enabled").is_some())
    }

    /// True when a job can be given a video to move by (the drive stage is installed).
    pub fn takes_videos(&self) -> bool {
        self.takes(Upload::Video)
    }

    /// True when a stage reads such a file.
    pub fn takes(&self, upload: Upload) -> bool {
        self.manifests.iter().any(|m| m.settings.iter().any(|s| s.role.as_deref() == Some(upload.role())))
    }

    /// A folder inside a job for a file that is still arriving, and the name the file will get.
    pub fn new_part(&self, id: &str, upload: Upload) -> Result<(String, PathBuf), String> {
        let name = format!("{}-{}", upload.role(), random_hex(4).map_err(|e| e.to_string())?);
        let part = self.job_dir(id).ok_or("no such job")?.join("input").join(format!("{name}.part"));
        std::fs::create_dir_all(part.join("input")).map_err(|e| e.to_string())?;
        Ok((name, part))
    }

    /// Give a video or a recording that has arrived its place among the job's files. Those added before go, unless a version of the job uses them.
    pub fn keep_added(&self, id: &str, name: &str, file: &Path) -> Result<String, String> {
        let (job, dir) = (self.get(id).ok_or("no such job")?, self.root.join("jobs").join(id));
        let ending = file.extension().and_then(|e| e.to_str()).unwrap_or("bin");
        let kind = name.split_inclusive('-').next().unwrap_or(name); // "video-" or "voice-"
        let used = [Some(&job.params), job.waiting.as_ref().and_then(|w| w.params.as_ref()), job.previous.as_ref().map(|p| &p.params)];
        let used = used.into_iter().flatten().map(|p| Value::Object(p.clone()).to_string()).collect::<String>();
        for old in std::fs::read_dir(dir.join("input")).map_err(|e| e.to_string())?.flatten() {
            let old_name = old.file_name().to_string_lossy().into_owned();
            if old_name.starts_with(kind) && !used.contains(&old_name) && old.path().is_file() {
                let _ = std::fs::remove_file(old.path());
            }
        }
        let rel = format!("input/{name}.{ending}");
        std::fs::rename(file, dir.join(&rel)).map_err(|e| e.to_string())?;
        Ok(rel)
    }

    /// Record a job whose folder and input files are in place. With `prompt`
    /// (already passed through [`clean_prompt`]) the concept stage draws the
    /// picture and every stage that reads the photo reads that picture instead.
    pub fn register(&self, id: &str, name: &str, mut params: Map<String, Value>, uploads: &[(Upload, String)], prompt: Option<&str>, review: bool) -> Job {
        let start = uploads.iter().find(|(upload, _)| matches!(upload, Upload::Image | Upload::Splat)).or(uploads.first());
        let kind = start.map_or(OBJECT, |(upload, _)| upload.job_kind());
        // Settings of a stage that takes no part, such as those of a place in a job for an object, would mislead the others.
        params.retain(|stage, _| self.manifest(stage).is_none_or(|m| m.serves(kind)));
        let by_role = |role: &str| -> Vec<(String, String)> {
            let of = |m: &Manifest| m.settings.iter().filter(|s| s.role.as_deref() == Some(role)).map(|s| (m.name.clone(), s.key.clone())).collect::<Vec<_>>();
            self.manifests.iter().flat_map(of).collect()
        };
        let (stage, key, model) = FOR_VIEWS;
        let chosen = params.get(stage).and_then(|p| p.get(key)).and_then(Value::as_str).is_some_and(|v| v != "auto");
        let film = params.get("render").cloned().unwrap_or_default();
        let is_person = moves(&params) && params["place"].get("filmed").is_some_and(|f| f == "person");
        let mut set = |stage: &str, key: &str, value: Value| {
            if self.manifest(stage).is_some_and(|m| m.setting(key).is_some()) {
                let entry = params.entry(stage.to_string()).or_insert_with(|| Value::Object(Map::new()));
                if let Some(obj) = entry.as_object_mut() {
                    obj.insert(key.to_string(), value);
                }
            }
        };
        for (upload, rel) in uploads {
            // Photos that come in numbers go by their folder.
            let path = match upload {
                Upload::View(_) => VIEWS,
                Upload::Photo(_) => PHOTOS,
                _ => rel,
            };
            for (stage, key) in by_role(upload.role()) {
                set(&stage, &key, Value::String(path.to_string()));
            }
            if *upload == Upload::Video {
                set("drive", "source", Value::String("video".into()));
            }
        }
        let one = uploads.len() == 1 && matches!(start, Some((Upload::Photo(_), _)));
        if kind == "place" {
            set("place", "from", if one { "one" } else { "many" }.into());
            if (2..FEWEST_PHOTOS).contains(&uploads.iter().filter(|(upload, _)| matches!(upload, Upload::Photo(_))).count()) {
                set("place", "method", "at once".into());
            }
        }
        if !chosen && uploads.iter().any(|(upload, _)| matches!(upload, Upload::View(_))) {
            set(stage, key, Value::String(model.into()));
        }
        // Started from a video alone: the cut-out takes the photo from it.
        if let Some((Upload::Video, rel)) = start {
            for (stage, key) in by_role(Upload::Image.role()) {
                set(&stage, &key, Value::String(rel.clone()));
            }
        }
        // Nobody wants to see a room from outside its walls. A person is seen from all sides.
        if kind == "place" && is_person {
            if film.get("shape").is_none() {
                set("render", "shape", "tall".into());
            }
        } else if kind == "place" && film.get("move").is_none_or(|m| m == "walk") {
            for (key, value) in [("move", Value::from("walk")), ("seconds", 12.into()), ("shape", "as filmed".into())] {
                if film.get(key).is_none() && !(one && key == "seconds") {
                    set("render", key, value);
                }
            }
        }
        if let Some(prompt) = prompt {
            set("concept", "enabled", Value::Bool(true));
            set("concept", "prompt", Value::String(prompt.to_string()));
            for (stage, key) in by_role(Upload::Image.role()) {
                set(&stage, &key, Value::String(CONCEPT_IMAGE.into()));
            }
        }
        let model = params.get("splat").and_then(|p| p.get("model")).and_then(Value::as_str);
        let own = MOVED_BY.iter().find(|(id, _)| Some(*id) == model).map(|(_, follow)| *follow);
        // A head is best seen from the front, and there is not much to see behind it.
        if own == Some("face") && film.get("move").is_none() && self.manifest("render").is_some_and(|m| m.setting("move").is_some())
            && let Some(render) = params.entry("render").or_insert_with(|| Value::Object(Map::new())).as_object_mut() {
                render.insert("move".into(), "swing".into());
            }
        // A person is stood up in a pose of its own, which no film starts in: its skeleton follows instead. A head moves its face.
        let of = |stage: &str, key: &str| params.get(stage).and_then(|p| p.get(key)).and_then(Value::as_str);
        if let Some(own) = own && of("drive", "source").is_some_and(|s| s != "off") && of("drive", "follow").is_none()
            && let Some(drive) = params.get_mut("drive").and_then(Value::as_object_mut)
            && self.manifest("drive").is_some_and(|m| m.setting("follow").is_some()) {
                drive.insert("follow".into(), own.into());
            }
        self.follow_alike(&mut params);
        let job = Job {
            id: id.to_string(),
            name: name.to_string(),
            created: now(),
            status: Status::Pending,
            kind: kind.to_string(),
            review,
            params,
            stages: self.manifests.iter().filter(|m| m.serves(kind)).map(|m| (m.name.clone(), StageState::new(Status::Pending))).collect(),
            waiting: None,
            previous: None,
            unsaved: None,
            held: None,
        };
        self.lock().jobs.insert(id.to_string(), job.clone());
        self.update(id, |_| {});
        job
    }

    /// Whether a film, a skeleton or a face is followed is chosen for the drive stage; the motion stage has to know as well.
    /// A place that moves was made moving, and has nothing to follow.
    fn follow_alike(&self, params: &mut Map<String, Value>) {
        if self.manifest("motion").is_none_or(|m| m.setting("follow").is_none()) {
            return;
        }
        let chosen = if moves(params) { Some("moments".into()) } else { params.get("drive").and_then(|p| p.get("follow")).cloned() };
        if chosen.is_none() && params.get("motion").is_none_or(|p| p.get("follow").is_none()) {
            return;
        }
        if let Some(motion) = params.entry("motion").or_insert_with(|| Value::Object(Map::new())).as_object_mut() {
            match chosen {
                Some(value) => motion.insert("follow".into(), value),
                None => motion.remove("follow"),
            };
        }
    }

    /// Replace the settings of one stage of an existing job.
    pub fn set_params(&self, id: &str, stage: &str, settings: &Map<String, Value>) -> Result<(), String> {
        let m = self.manifest(stage).ok_or_else(|| format!("unknown stage {stage:?}"))?;
        let mut checked = m.validate(settings)?;
        let job = self.get(id).ok_or("no such job")?;
        if job.status.is_active() {
            return Err("the job is running; cancel it first".into());
        }
        // Keep the wiring to uploaded files, and the description a job was
        // started from, unless the caller replaces them.
        if let Some(old) = job.params.get(stage).and_then(Value::as_object) {
            let from_creation = |key: &str| stage == "concept" && (key == "prompt" || key == "enabled");
            for spec in m.settings.iter().filter(|s| s.kind == "path" || from_creation(&s.key)) {
                if let (Some(v), false) = (old.get(&spec.key), checked.contains_key(&spec.key)) {
                    checked.insert(spec.key.clone(), v.clone());
                }
            }
        }
        self.update(id, |j| {
            j.params.insert(stage.to_string(), Value::Object(checked));
        });
        Ok(())
    }

    /// Queue a job: all stages, or the stages from `from` onward. With `resume`,
    /// the job goes on from the pause it is waiting at instead of pausing there again.
    pub fn enqueue(&self, id: &str, from: Option<&str>, resume: bool) -> Result<(), String> {
        self.check_space()?;
        self.enqueue_at(id, from, resume, false, None)
    }

    /// Run a job again from a stage on, with new settings for the stages in `changes`.
    pub fn rerun(&self, id: &str, from: &str, changes: &Map<String, Value>) -> Result<(), String> {
        self.check_space()?;
        let before = self.get(id).ok_or("no such job")?.params;
        let queued = self
            .change_params(id, changes)
            .and_then(|()| self.enqueue_at(id, Some(from), false, false, Some(before.clone())));
        if queued.is_err() && self.get(id).is_some_and(|j| !j.status.is_active()) {
            self.update(id, |j| j.params = before);
        }
        queued
    }

    /// Replace the settings of the stages in `changes`. Cuts made by hand are dropped when the splat they were
    /// made on will be another one: they would hit the wrong places.
    pub fn change_params(&self, id: &str, changes: &Map<String, Value>) -> Result<(), String> {
        let before = self.get(id).ok_or("no such job")?.params;
        changes
            .iter()
            .try_for_each(|(stage, settings)| {
                self.set_params(id, stage, settings.as_object().ok_or_else(|| format!("{stage}: settings must be an object"))?)
            })?;
        let of = |params: &Map<String, Value>, stage: &str| params.get(stage).and_then(Value::as_object).cloned().unwrap_or_default();
        self.update(id, |j| {
            let earlier = self.manifests.iter().take_while(|m| m.name != CUTS.0);
            if earlier.into_iter().any(|m| of(&before, &m.name) != of(&j.params, &m.name))
                && let Some(settings) = j.params.get_mut(CUTS.0).and_then(Value::as_object_mut) {
                    settings.remove(CUTS.1);
                }
            self.follow_alike(&mut j.params);
        });
        Ok(())
    }

    /// Put the jobs that were waiting when the server stopped back in the queue, in their old order.
    pub fn requeue_waiting(&self) {
        let mut waiting: Vec<(String, Waiting)> =
            self.lock().jobs.values().filter(|j| j.status == Status::Queued).filter_map(|j| Some((j.id.clone(), j.waiting.clone()?))).collect();
        waiting.sort_by_key(|(_, w)| w.at);
        for (id, w) in waiting {
            if let Some(job) = self.lock().jobs.get_mut(&id) {
                job.status = w.was;
            }
            if let Err(why) = self.enqueue_at(&id, w.from.as_deref(), w.resume, false, w.params) {
                self.update(&id, |j| {
                    j.status = Status::Failed;
                    j.waiting = None;
                    if let Some(s) = j.stages.values_mut().find(|s| s.status == Status::Queued) {
                        s.status = Status::Failed;
                        s.error = Some(why);
                    }
                    for s in j.stages.values_mut().filter(|s| s.status == Status::Queued) {
                        s.status = Status::Cancelled;
                    }
                });
            }
        }
    }

    fn enqueue_at(&self, id: &str, from: Option<&str>, resume: bool, front: bool, before: Option<Map<String, Value>>) -> Result<(), String> {
        let asked_to_resume = resume;
        let mut start = match from {
            None => 0,
            Some(name) => self.manifests.iter().position(|m| m.name == name).ok_or_else(|| format!("unknown stage {name:?}"))?,
        };
        // Said now rather than minutes into the job.
        if let Some(job) = self.get(id) {
            if from.is_some() && !self.manifests[start].serves(&job.kind) {
                return Err(format!("{} is no step of this job", self.manifests[start].title));
            }
            let _ = crate::folders::refresh(&self.root); // Another studio command may have written the list with other settings, or a disk may be back.
            let shelf = Shelf::open(&self.root, &self.models);
            for m in self.manifests[start..].iter().filter(|m| runs_in(&job, m)) {
                let given = job.params.get(&m.name).and_then(Value::as_object).cloned().unwrap_or_default();
                shelf.resolve(m, &given)?;
                self.has_inputs(&job, m, start)?;
            }
        }
        let mut resume = resume;
        // A pause that comes after a finished stage: that stage stays as it is.
        let mut kept: Option<String> = None;
        if resume && self.manifests[start].pause.as_ref().is_some_and(|p| p.setting.is_none()) {
            kept = Some(self.manifests[start].name.clone());
            start += 1;
            resume = false;
        }
        {
            // Checked and queued under one lock, so two requests at once cannot queue a job twice.
            let mut guard = self.lock();
            let inner = &mut *guard;
            let job = inner.jobs.get_mut(id).ok_or("no such job")?;
            if job.status.is_active() {
                return Err("the job is already queued or running".into());
            }
            let mut steps = Vec::new();
            let kind = job.kind.clone();
            for (i, m) in self.manifests[start..].iter().enumerate().filter(|(_, m)| m.serves(&kind)) {
                let step = |force: Option<(String, Value)>, pause: bool| Step { stage: m.name.clone(), force, pause };
                let own = job.params.get(&m.name).and_then(Value::as_object).cloned().unwrap_or_default();
                match m.pause.as_ref().filter(|p| p.applies(m, &own)) {
                    _ if !runs_in(job, m) => steps.push(step(None, false)), // switched off: nothing to look at
                    Some(p) if job.review && !(resume && i == 0) => {
                        steps.push(step(p.force(true), true));
                        break;
                    }
                    Some(p) if job.review => steps.push(step(p.force(false), false)),
                    _ => steps.push(step(None, false)),
                }
            }
            job.waiting = Some(Waiting { from: from.map(String::from), resume: asked_to_resume, at: now_ms(), was: job.status, params: before });
            job.status = Status::Queued;
            // Results there already stay as they are until the job's turn comes.
            for step in &steps {
                let state = job.stages.entry(step.stage.clone()).or_insert_with(|| StageState::new(Status::Pending));
                if matches!(state.status, Status::Pending | Status::Cancelled) {
                    *state = StageState::new(Status::Queued);
                }
            }
            let turn = Turn { id: id.to_string(), steps, start, kept, resume: asked_to_resume };
            if front {
                inner.queue.push_front(turn);
            } else {
                inner.queue.push_back(turn);
            }
        }
        self.update(id, |_| {});
        self.wake.notify_one();
        Ok(())
    }

    /// Whether the files a stage reads from stages before the rerun's start are there: a job that waits for the user or
    /// was stopped has not made all of them yet, and Free space deletes the large ones.
    fn has_inputs(&self, job: &Job, m: &Manifest, start: usize) -> Result<(), String> {
        let dir = self.root.join("jobs").join(&job.id);
        for input in &m.inputs {
            let (Some(from), Some(output)) = (&input.from, &input.output) else { continue };
            let Some(source) = self.manifests[..start].iter().find(|s| s.name == *from) else { continue };
            if input.required && runs_in(job, source) && job.stages.get(from).is_none_or(|s| s.status != Status::Done && s.outputs.is_empty()) {
                let checked = self.manifests.iter().find(|m| job.stages.get(&m.name).is_some_and(|s| s.status == Status::Review));
                return Err(match checked {
                    Some(waits) => format!("{} has to wait: the job is not finished. It stopped for you to check {}; go on with it first", m.title, waits.title),
                    None => format!("{} has to wait: the job is not finished. Run it again from {} first", m.title, source.title),
                });
            }
            let Some(state) = job.stages.get(from).filter(|s| s.status == Status::Done && !s.skipped) else { continue };
            let gone = match state.outputs.get(output) {
                Some(rel) => !dir.join(rel).is_file(),
                None => source.is_bulky(output),
            };
            if gone {
                let maker = self.manifests.iter().find(|s| state.outputs.get(output).is_some_and(|rel| Path::new(rel).starts_with(&s.name))).unwrap_or(source);
                return Err(format!("{} needs a file that Free space deleted. Run the job again from {} to make it anew", m.title, maker.title));
            }
        }
        Ok(())
    }

    /// Go on with a job that is waiting for review.
    pub fn resume(&self, id: &str) -> Result<(), String> {
        self.check_space()?;
        self.resume_at(id, false)
    }

    fn resume_at(&self, id: &str, front: bool) -> Result<(), String> {
        let job = self.get(id).ok_or("no such job")?;
        let stage = self
            .manifests
            .iter()
            .find(|m| job.stages.get(&m.name).is_some_and(|s| s.status == Status::Review))
            .ok_or("the job is not waiting for review")?;
        self.enqueue_at(id, Some(&stage.name), true, front, None)
    }

    /// Give a job a new name.
    pub fn rename(&self, id: &str, name: &str) -> Result<(), String> {
        let name: String = name.trim().chars().filter(|c| !c.is_control()).take(80).collect();
        if name.is_empty() {
            return Err("a name cannot be empty".into());
        }
        if self.get(id).is_none() {
            return Err("no such job".into());
        }
        self.update(id, |j| j.name = name);
        Ok(())
    }

    /// Free space: delete a finished job's bulky outputs (the ones a stage
    /// rebuilds when run again). Returns the bytes freed.
    pub fn slim(&self, id: &str) -> Result<u64, String> {
        let job = self.get(id).ok_or("no such job")?;
        if job.status.is_active() || job.status == Status::Review {
            return Err("the job is still in progress".into());
        }
        let dir = self.root.join("jobs").join(id);
        let mut freed = 0;
        let mut gone: Vec<(String, String)> = Vec::new();
        for m in &self.manifests {
            let Some(state) = job.stages.get(&m.name) else { continue };
            for (key, rel) in &state.outputs {
                // Only files the stage itself wrote; never an uploaded input.
                let own = Path::new(rel).starts_with(&m.name) && manifest::is_safe_relative(Path::new(rel));
                if !own || !m.is_bulky(key) {
                    continue;
                }
                let path = dir.join(rel);
                if let Ok(meta) = std::fs::symlink_metadata(&path)
                    && meta.is_file()
                    && std::fs::remove_file(&path).is_ok()
                {
                    freed += meta.len();
                }
                gone.push((m.name.clone(), key.clone()));
            }
        }
        // Those of a run that was cancelled are no longer among the outputs.
        for path in self.manifests.iter().flat_map(|m| m.bulky_files().map(|f| dir.join(&m.name).join(f))) {
            if let Ok(meta) = std::fs::symlink_metadata(&path)
                && meta.is_file()
                && std::fs::remove_file(&path).is_ok()
            {
                freed += meta.len();
            }
        }
        if job.previous.is_some() {
            let old = dir.join(PREVIOUS);
            let bytes = folder_size(&old);
            if std::fs::remove_dir_all(&old).is_ok() {
                freed += bytes;
            }
        }
        if !gone.is_empty() || job.previous.is_some() {
            self.update(id, |j| {
                j.previous = None;
                for (stage, key) in &gone {
                    if let Some(s) = j.stages.get_mut(stage) {
                        s.outputs.remove(key);
                    }
                }
            });
        }
        Ok(freed)
    }

    /// Bytes used by each job folder, and bytes free on the disk they are on.
    pub fn disk(&self) -> (BTreeMap<String, u64>, Option<u64>) {
        let jobs_dir = self.root.join("jobs");
        let ids: Vec<String> = self.lock().jobs.keys().cloned().collect();
        let used = ids.into_iter().map(|id| { let bytes = folder_size(&jobs_dir.join(&id)); (id, bytes) }).collect();
        (used, crate::sysinfo::free_space(&jobs_dir))
    }

    pub fn cancel(&self, id: &str) -> Result<(), String> {
        let was_queued = {
            let mut inner = self.lock();
            if !inner.jobs.contains_key(id) {
                return Err("no such job".into());
            }
            let before = inner.queue.len();
            inner.queue.retain(|turn| turn.id != id);
            if let Some((running, cancel)) = &inner.running
                && running == id {
                    cancel.flag.store(true, Ordering::SeqCst);
                    cancel.notify.notify_one();
                    return Ok(());
                }
            inner.queue.len() != before || inner.jobs.get(id).is_some_and(|j| j.status == Status::Queued)
        };
        if !was_queued {
            return Err("the job is not queued or running".into());
        }
        self.leave_queue(id);
        Ok(())
    }

    /// Nothing of the request was begun: the job is as it was before.
    fn leave_queue(&self, id: &str) {
        self.update(id, |j| {
            j.held = None;
            j.status = Status::Cancelled;
            // Nothing was touched yet: a job that had results is as it was before it was asked to run again.
            if let Some(w) = j.waiting.take() {
                if w.was != Status::Pending {
                    j.status = w.was;
                }
                if let Some(params) = w.params {
                    j.params = params;
                }
            }
            for s in j.stages.values_mut().filter(|s| s.status == Status::Queued) {
                s.status = Status::Cancelled;
            }
        });
    }

    /// Hold a job, and with it the queue, until there is room on the disk. A disk that is full would fail one job after
    /// the other, and results moved now could not be noted in `job.json`. False when it was cancelled meanwhile.
    async fn wait_for_room(&self, id: &str, cancel: &Cancel) -> bool {
        let mut said = false;
        while let Some(free) = self.short_of_space() {
            let why = no_room(free);
            if !said {
                crate::term::log(&crate::term::yellow(&why));
            }
            said = true;
            self.update(id, |j| j.held = Some(why));
            tokio::select! {
                _ = tokio::time::sleep(LOOK_AGAIN) => {}
                _ = cancel.notify.notified() => return false,
            }
        }
        if said {
            self.update(id, |j| j.held = None);
        }
        true
    }

    /// Clear the way for a rerun. The results from the first stage on move to the job's `previous` folder, unless the
    /// version kept there got further than this one. Returns whether they were kept.
    fn set_aside(&self, turn: &Turn) -> Result<Aside, String> {
        let job = self.get(&turn.id).ok_or("no such job")?;
        let dir = self.root.join("jobs").join(&turn.id);
        self.drop_undo(&dir); // left there when the program was stopped in the middle of a rerun
        let names: Vec<&String> = self.manifests[turn.start..].iter().map(|m| &m.name).collect();
        let made = names.iter().any(|n| job.stages.get(*n).is_some_and(|s| !s.outputs.is_empty()));
        let only_export = names.first().is_none_or(|n| *n == EXPORT);
        // Moving and filming change no splat, so they may not cost the user the earlier version of it.
        let begins = |stage: &str| self.manifests.iter().position(|m| m.name == stage);
        let only_extras = begins(CUTS.0).is_some_and(|splat| turn.start > splat) && job.previous.as_ref().is_some_and(|old| begins(&old.from) < Some(turn.start));
        let further = job.previous.as_ref().is_some_and(|old| {
            let unchanged = job.stages.iter().filter(|(n, _)| !old.stages.contains_key(*n));
            progress_of(unchanged.chain(old.stages.iter())) > progress_of(job.stages.iter())
        });
        let before = |job: &Job| {
            let (status, params) = match &job.waiting {
                Some(w) => (w.was, w.params.clone().unwrap_or_else(|| job.params.clone())),
                None => (Status::Done, job.params.clone()),
            };
            let stages = names.iter().filter_map(|n| Some(((*n).clone(), job.stages.get(*n)?.clone()))).collect();
            Previous { from: names[0].clone(), status, params, stages }
        };
        if only_extras && made && !turn.resume && !only_export {
            let undo = dir.join(UNDO);
            let was = before(&job);
            // The note goes first: a break between the two leaves nothing that is only half known.
            let moved = std::fs::create_dir_all(&undo)
                .and_then(|()| std::fs::write(undo.join(UNDO_NOTE), serde_json::to_vec(&was)?))
                .and_then(|()| move_folders(&names, &dir, &undo));
            return match moved {
                Ok(()) => Ok(Aside::Undo(was)),
                Err(e) => {
                    let _ = move_folders(&names, &undo, &dir);
                    Err(format!("could not set the present results aside: {e}"))
                }
            };
        }
        if turn.resume || only_export || only_extras || !made || further {
            // A stage trusts any result.json it finds, so none from an earlier run may stay.
            for name in names {
                let _ = std::fs::remove_file(dir.join(name).join("result.json"));
            }
            return Ok(Aside::Nothing);
        }
        let old = dir.join(PREVIOUS);
        self.save_costly(&old, &dir);
        let failed = |e: std::io::Error| format!("could not set the earlier results aside: {e}");
        match std::fs::remove_dir_all(&old) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(failed(e)),
            _ => std::fs::create_dir_all(&old).map_err(failed)?,
        }
        let mut moved: Vec<&String> = Vec::new();
        for &name in &names {
            match std::fs::rename(dir.join(name), old.join(name)) {
                Ok(()) => moved.push(name),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    for name in moved {
                        let _ = std::fs::rename(old.join(name), dir.join(name));
                    }
                    self.update(&turn.id, |j| j.previous = None);
                    return Err(failed(e));
                }
            }
        }
        self.update(&turn.id, |j| j.previous = Some(before(j)));
        Ok(Aside::Previous)
    }

    /// Before a set of results is thrown away: keep the files of it that took long to make and that a stage may ask
    /// for again (`Stage.keep` in stagelib.py), unless there is a newer one or it is large.
    fn save_costly(&self, from: &Path, to: &Path) {
        for m in &self.manifests {
            let (from, to) = (from.join(&m.name), to.join(&m.name));
            for entry in std::fs::read_dir(&from).into_iter().flatten().flatten() {
                let note = entry.file_name();
                let Some(name) = note.to_str().and_then(|n| n.strip_suffix(".key")) else { continue };
                if m.bulky_files().any(|f| f == name) || to.join(name).exists() || std::fs::create_dir_all(&to).is_err() {
                    continue;
                }
                if std::fs::rename(from.join(name), to.join(name)).is_ok() {
                    let _ = std::fs::rename(entry.path(), to.join(&note));
                }
            }
        }
    }

    fn drop_undo(&self, dir: &Path) {
        let undo = dir.join(UNDO);
        if undo.is_dir() {
            self.save_costly(&undo, dir);
            let _ = std::fs::remove_dir_all(&undo);
        }
    }

    /// Bring back what a cancelled rerun had moved to `UNDO`.
    fn undo(&self, id: &str, before: Previous) -> std::io::Result<()> {
        let dir = self.root.join("jobs").join(id);
        let start = self.manifests.iter().position(|m| m.name == before.from).unwrap_or(0);
        let names: Vec<&String> = self.manifests[start..].iter().map(|m| &m.name).collect();
        // Breaking off here and doing it again must lose nothing: what has come back already stays.
        let replaced = |name: &String| dir.join(UNDO).join(name).exists() || before.stages.get(name).is_none_or(|s| s.outputs.is_empty());
        for name in names.iter().filter(|n| replaced(n)) {
            if let Err(e) = std::fs::remove_dir_all(dir.join(name))
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(e);
            }
        }
        move_folders(&names, &dir.join(UNDO), &dir)?;
        self.update(id, |j| {
            for name in &names {
                let back = before.stages.get(*name).cloned().unwrap_or_else(|| StageState::new(Status::Pending));
                j.stages.insert((*name).clone(), back);
            }
            (j.status, j.params) = (before.status, before.params);
        });
        let _ = std::fs::remove_dir_all(dir.join(UNDO));
        Ok(())
    }

    /// Take a stage's result over from the version just set aside, when its settings and the files it reads are the same.
    /// Returns false when it has to run.
    fn keep_unchanged(&self, id: &str, m: &Manifest) -> bool {
        let Some(job) = self.get(id) else { return false };
        let Some(old) = job.previous.as_ref().and_then(|p| p.stages.get(&m.name)) else { return false };
        if old.status != Status::Done || old.skipped || old.outputs.is_empty() {
            return false;
        }
        let dir = self.root.join("jobs").join(id);
        let before = dir.join(PREVIOUS);
        if !old.outputs.values().all(|rel| before.join(rel).is_file()) {
            return false;
        }
        let given = job.params.get(&m.name).and_then(Value::as_object).cloned().unwrap_or_default();
        let Ok(params) = Shelf::open(&self.root, &self.models).resolve(m, &given) else { return false };
        let then = std::fs::read(before.join(&m.name).join("params.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
        if then != Some(Value::Object(params)) {
            return false;
        }
        for input in &m.inputs {
            let (Some(from), Some(output)) = (&input.from, &input.output) else { return false };
            // A stage from before the rerun's start is not among those set aside, so its files are the same.
            let begins = |stage: &str| self.manifests.iter().position(|m| m.name == stage);
            let Some(previous) = job.previous.as_ref().filter(|p| begins(from) >= begins(&p.from)) else { continue };
            let was = previous.stages.get(from).and_then(|s| s.outputs.get(output));
            let is = job.stages.get(from).filter(|s| s.status == Status::Done).and_then(|s| s.outputs.get(output));
            match (was, is) {
                (Some(was), Some(is)) if same_file(&before.join(was), &dir.join(is)) => {}
                (None, None) => {} // neither version has it, such as the motion of a still splat
                _ => return false,
            }
        }
        let target = dir.join(&m.name);
        if copy_folder(&before.join(&m.name), &target).is_err() {
            let _ = std::fs::remove_dir_all(&target);
            return false;
        }
        let state = StageState { reused: true, seconds: Some(0.0), ..old.clone() };
        self.update(id, |j| {
            j.stages.insert(m.name.clone(), state);
        });
        true
    }

    /// Exchange the job's results with the version from before its last rerun. Doing it twice changes nothing.
    pub fn swap_previous(&self, id: &str) -> Result<(), String> {
        if self.get(id).ok_or("no such job")?.status.is_active() {
            return Err("the job is running; cancel it first".into());
        }
        self.exchange(id)
    }

    fn exchange(&self, id: &str) -> Result<(), String> {
        let job = self.get(id).ok_or("no such job")?;
        let previous = job.previous.ok_or("this job has no earlier version")?;
        let start = self.manifests.iter().position(|m| m.name == previous.from).ok_or("the stage it began with no longer exists")?;
        let names: Vec<&String> = self.manifests[start..].iter().filter(|m| m.serves(&job.kind)).map(|m| &m.name).collect();
        let dir = self.root.join("jobs").join(id);
        let (old, between) = (dir.join(PREVIOUS), dir.join("previous.tmp"));
        let _ = std::fs::remove_dir_all(&between);
        let go = || -> std::io::Result<()> {
            let shift = |from: &Path, to: &Path| {
                std::fs::create_dir_all(to)?;
                move_folders(&names, from, to)
            };
            shift(&dir, &between)?;
            shift(&old, &dir)?;
            shift(&between, &old)?;
            std::fs::remove_dir(&between)
        };
        go().map_err(|e| format!("could not bring the earlier results back: {e}"))?;
        self.update(id, |j| {
            let Some(old) = j.previous.take() else { return };
            let mut now = BTreeMap::new();
            for name in &names {
                let back = old.stages.get(*name).cloned().unwrap_or_else(|| StageState::new(Status::Pending));
                if let Some(state) = j.stages.insert((*name).clone(), back) {
                    now.insert((*name).clone(), state);
                }
            }
            let params = std::mem::replace(&mut j.params, old.params);
            let status = std::mem::replace(&mut j.status, old.status);
            j.previous = Some(Previous { from: old.from, status, params, stages: now });
        });
        Ok(())
    }

    /// Remove a finished job and its folder.
    pub fn delete(&self, id: &str) -> Result<(), String> {
        {
            let mut inner = self.lock();
            let job = inner.jobs.get(id).ok_or("no such job")?;
            if job.status.is_active() {
                return Err("the job is running; cancel it first".into());
            }
            inner.jobs.remove(id);
        }
        let dir = self.root.join("jobs").join(id);
        std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let _ = self.events.send(serde_json::json!({"deleted": id}).to_string());
        Ok(())
    }

    /// Start the worker that runs queued jobs one at a time.
    pub fn spawn_worker(self: &Arc<Self>) {
        let hub = self.clone();
        tokio::spawn(async move {
            loop {
                if hub.queue_len() == 0 {
                    hub.wake.notified().await;
                    continue;
                }
                // The job stays in the queue, and can be cancelled, while a setup script is busy.
                let _programs = hub.programs.lock().await;
                let next = {
                    let mut inner = hub.lock();
                    let next = inner.queue.pop_front();
                    if let Some(Turn { id, .. }) = &next {
                        let cancel = Arc::new(Cancel { flag: AtomicBool::new(false), notify: Notify::new() });
                        inner.running = Some((id.clone(), cancel));
                    }
                    next
                };
                if let Some(turn) = next {
                    hub.run_job(&turn).await;
                    hub.lock().running = None;
                }
            }
        });
    }

    /// What the scopes of this folder's stages are called, up to the job's id. Another copy of Selenarie has other names.
    fn scope_prefix(&self) -> String {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        self.root.hash(&mut hasher);
        format!("studio-{:08x}-", hasher.finish() as u32)
    }

    /// A server that was killed leaves its stage running, which would hold the graphics card and write into the job's
    /// folder beside a rerun. The lock on the jobs folder says that no other server owns it.
    fn stop_leftovers(&self) {
        let prefix = self.scope_prefix();
        if scopes(&prefix).is_empty() {
            return;
        }
        crate::term::log(&crate::term::yellow("Stopping a step that was still running from last time…"));
        for signal in ["SIGTERM", "SIGKILL"] {
            for unit in scopes(&prefix) {
                let _ = std::process::Command::new("systemctl").args(["--user", "kill", "--signal", signal, &format!("{unit}.scope")]).stderr(Stdio::null()).status();
            }
            for _ in 0..50 {
                if scopes(&prefix).is_empty() {
                    return;
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }

    /// Stop whatever is running (used when the server shuts down).
    pub fn cancel_all(&self) {
        let mut inner = self.lock();
        inner.queue.clear();
        if let Some((_, cancel)) = &inner.running {
            cancel.flag.store(true, Ordering::SeqCst);
            cancel.notify.notify_one();
        }
    }

    /// Jobs waiting behind the one that is running.
    pub fn queue_len(&self) -> usize {
        self.lock().queue.len()
    }

    pub fn is_idle(&self) -> bool {
        let inner = self.lock();
        inner.running.is_none() && inner.queue.is_empty()
    }

    async fn run_job(&self, turn: &Turn) {
        let Some(cancel) = self.lock().running.as_ref().map(|(_, c)| c.clone()) else { return };
        let (id, steps) = (turn.id.as_str(), &turn.steps);
        if !self.wait_for_room(id, &cancel).await {
            return self.leave_queue(id);
        }
        // Results are only moved when that can be written down: after a restart they would not be found again.
        self.update(id, |_| {});
        let unsaved = self.get(id).and_then(|j| j.unsaved);
        let aside = match unsaved.map_or_else(|| self.set_aside(turn), |e| Err(format!("the job could not be saved: {e}"))) {
            Ok(aside) => aside,
            Err(why) => {
                self.update(id, |j| {
                    j.status = Status::Failed;
                    j.waiting = None;
                    if let Some(s) = j.stages.get_mut(&self.manifests[turn.start].name) {
                        s.error = Some(why);
                    }
                });
                return;
            }
        };
        self.update(id, |j| {
            j.status = Status::Running;
            j.waiting = None;
            if let Some(s) = turn.kept.as_ref().and_then(|name| j.stages.get_mut(name)) {
                s.status = Status::Done;
            }
            let kind = j.kind.clone();
            for m in self.manifests[turn.start..].iter().filter(|m| m.serves(&kind)) {
                let queued = steps.iter().any(|s| s.stage == m.name);
                j.stages.insert(m.name.clone(), StageState::new(if queued { Status::Queued } else { Status::Pending }));
            }
        });
        let mut outcome = Status::Done;
        let mut made_something = false;
        for step in steps {
            if outcome == Status::Done && cancel.flag.load(Ordering::SeqCst) {
                outcome = Status::Cancelled;
            }
            if outcome != Status::Done {
                let skipped = if outcome == Status::Cancelled { Status::Cancelled } else { Status::Pending };
                self.update(id, |j| {
                    j.stages.insert(step.stage.clone(), StageState::new(skipped));
                });
                continue;
            }
            outcome = match self.manifest(&step.stage) {
                // Never the stage the rerun began with: that one was asked for.
                Some(m) if !self.get(id).is_some_and(|j| runs_in(&j, m)) => self.skip_stage(id, m, step),
                Some(m) if matches!(aside, Aside::Previous) && m.reuse && self.manifests[turn.start].name != m.name && self.keep_unchanged(id, m) => Status::Done,
                Some(m) => self.run_stage(id, m, &cancel, step).await,
                None => Status::Failed,
            };
            made_something |= outcome == Status::Done && self.get(id).is_some_and(|j| j.stages.get(&step.stage).is_some_and(|s| !s.outputs.is_empty()));
        }
        // Cancelled before anything new was made: put everything back as it was.
        let back = outcome == Status::Cancelled && !made_something;
        match aside {
            Aside::Previous if back && self.exchange(id).is_ok() => {
                let _ = std::fs::remove_dir_all(self.root.join("jobs").join(id).join(PREVIOUS));
                self.update(id, |j| j.previous = None);
                return;
            }
            Aside::Undo(before) if back && self.undo(id, before.clone()).is_ok() => return,
            Aside::Undo(_) => self.drop_undo(&self.root.join("jobs").join(id)),
            _ => {}
        }
        // An export that worked does not make up for an earlier stage that failed.
        if outcome == Status::Done
            && let Some(job) = self.get(id)
            && self.manifests[..turn.start].iter().any(|m| job.stages.get(&m.name).is_some_and(|s| s.status == Status::Failed))
        {
            outcome = Status::Failed;
        }
        if outcome == Status::Done && steps.last().is_some_and(|s| s.pause) {
            outcome = Status::Review;
        }
        self.update(id, |j| j.status = outcome);
        // Nothing to look at (the stage was switched off, or its result is the one looked at before): go straight on.
        if outcome == Status::Review
            && let Some(last) = steps.last()
            && last.force.is_none()
            && self.get(id).is_some_and(|j| j.stages.get(&last.stage).is_some_and(|s| s.skipped || s.reused))
        {
            let _ = self.resume_at(id, true);
        }
    }

    /// Note that a stage is switched off. Its program is not started: it may not even be installed.
    fn skip_stage(&self, id: &str, m: &Manifest, step: &Step) -> Status {
        let dir = self.root.join("jobs").join(id).join(&m.name);
        let result = serde_json::json!({ "stage": m.name, "params": {}, "outputs": {}, "metrics": { "skipped": true }, "seconds": 0.0 });
        let saved = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(dir.join("result.json"), result.to_string()));
        for file in m.bulky_files() {
            let _ = std::fs::remove_file(dir.join(file));
        }
        let status = match (&saved, step.pause) {
            (Err(_), _) => Status::Failed,
            (_, true) => Status::Review,
            _ => Status::Done,
        };
        let error = saved.err().map(|e| format!("could not prepare the job folder: {e}"));
        let outcome = if error.is_some() { Status::Failed } else { Status::Done };
        self.update(id, |j| {
            j.stages.insert(m.name.clone(), StageState { skipped: error.is_none(), seconds: Some(0.0), error, ..StageState::new(status) });
        });
        outcome
    }

    async fn run_stage(&self, id: &str, m: &Manifest, cancel: &Cancel, step: &Step) -> Status {
        let started = Instant::now();
        let stage = m.name.clone();
        let fail = |hub: &Hub, why: String| {
            hub.update(id, |j| {
                if let Some(s) = j.stages.get_mut(&stage) {
                    s.status = Status::Failed;
                    s.error = Some(why);
                    s.seconds = Some(started.elapsed().as_secs_f64());
                }
            });
            Status::Failed
        };

        let job_dir = self.root.join("jobs").join(id);
        let out_dir = job_dir.join(&m.name);
        let mut params = self.get(id).and_then(|j| j.params.get(&m.name).cloned()).unwrap_or_else(|| Value::Object(Map::new()));
        if let (Some((key, value)), Some(obj)) = (&step.force, params.as_object_mut()) {
            obj.insert(key.clone(), value.clone());
        }
        // "auto" becomes the model that will be used, so the stage's params.json says which one it was.
        if self.get(id).is_some_and(|j| runs_in(&j, m))
            && let Some(given) = params.as_object() {
                let _ = crate::folders::refresh(&self.root);
                match Shelf::open(&self.root, &self.models).resolve(m, given) {
                    Ok(resolved) => params = Value::Object(resolved),
                    Err(why) => return fail(self, why),
                }
            }
        let finished = if step.pause { Status::Review } else { Status::Done };
        // The disk filled up while earlier stages ran.
        let waiting_since = now();
        while let Some(free) = self.short_of_space() {
            self.update(id, |j| {
                let mut s = StageState::new(Status::Running);
                s.started = Some(waiting_since);
                s.message = Some(no_room(free));
                j.stages.insert(stage.clone(), s);
            });
            tokio::select! {
                _ = tokio::time::sleep(LOOK_AGAIN) => {}
                _ = cancel.notify.notified() => {
                    self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                        s.status = Status::Cancelled;
                        s.message = None;
                    });
                    return Status::Cancelled;
                }
            }
        }

        let prepared = async {
            tokio::fs::create_dir_all(&out_dir).await?;
            tokio::fs::create_dir_all(job_dir.join("logs")).await?;
            tokio::fs::write(out_dir.join("params.json"), serde_json::to_vec_pretty(&params).unwrap_or_default()).await?;
            match tokio::fs::remove_file(out_dir.join("result.json")).await {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
                _ => Ok(()),
            }?;
            tokio::fs::File::create(job_dir.join("logs").join(format!("{}.log", m.name))).await
        };
        let mut log = match prepared.await {
            Ok(file) => file,
            Err(e) => return fail(self, format!("could not prepare the job folder: {e}")),
        };

        let program = m.dir.join(&m.command[0]);
        let capped = self.root.join("scripts").join("capped.sh");
        let unit = format!("{}{id}-{}-{}", self.scope_prefix(), m.name, now());
        let scoped = capped.is_file() && has_systemd_run().await;
        let mut cmd = if scoped {
            let mut c = Command::new(&capped);
            c.arg(&program).env("STUDIO_UNIT", &unit);
            c
        } else {
            Command::new(&program)
        };
        if let Some(gb) = m.memory_gb.filter(|_| std::env::var_os("STUDIO_MEM_MAX").is_none()) {
            cmd.env("STUDIO_MEM_MAX", format!("{gb}G"));
        }
        cmd.args(&m.command[1..])
            .arg("--job")
            .arg(&job_dir)
            .current_dir(&m.dir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(e) => {
                let script = self.root.join("scripts/setup").join(format!("{}.sh", m.name));
                let hint = if script.is_file() { format!("run scripts/setup/{}.sh first", m.name) } else { "has this stage been set up?".into() };
                return fail(self, format!("could not start {}: {e}; {hint}", program.display()));
            }
        };
        self.update(id, |j| {
            let mut s = StageState::new(Status::Running);
            s.started = Some(now());
            j.stages.insert(stage.clone(), s);
        });

        let mut out = BufReader::new(child.stdout.take().expect("stdout is piped"));
        let mut err = BufReader::new(child.stderr.take().expect("stderr is piped"));
        let (mut out_buf, mut err_buf) = (Vec::new(), Vec::new());
        let (mut out_open, mut err_open, mut stopping) = (true, true, false);
        let mut last_error_line: Option<String> = None;
        while out_open || err_open {
            tokio::select! {
                line = read_line(&mut out, &mut out_buf), if out_open => match line {
                    Some(line) => {
                        let _ = log.write_all(format!("{line}\n").as_bytes()).await;
                        if let Ok(Value::Object(event)) = serde_json::from_str::<Value>(&line)
                            && event.get("event").and_then(Value::as_str) == Some("progress") {
                                let fraction = event.get("fraction").and_then(Value::as_f64).map(|f| f.clamp(0.0, 1.0));
                                let message = event.get("message").and_then(Value::as_str).map(|s| s.chars().take(200).collect::<String>());
                                self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                                    s.fraction = fraction.or(s.fraction);
                                    s.message = message;
                                });
                            }
                    }
                    None => out_open = false,
                },
                line = read_line(&mut err, &mut err_buf), if err_open => match line {
                    Some(line) => {
                        // Progress bars redraw with carriage returns; keep only the final state.
                        let line = line.rsplit('\r').find(|s| !s.trim().is_empty()).unwrap_or("").to_string();
                        if !line.trim().is_empty() {
                            let _ = log.write_all(format!("{line}\n").as_bytes()).await;
                            last_error_line = Some(line.trim().chars().take(400).collect());
                        }
                    }
                    None => err_open = false,
                },
                _ = cancel.notify.notified(), if !stopping => {
                    stopping = true;
                    if scoped {
                        stop_unit(&unit, "SIGTERM").await;
                        let unit = unit.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_secs(10)).await;
                            stop_unit(&unit, "SIGKILL").await;
                        });
                    } else {
                        let _ = child.start_kill();
                    }
                },
                else => break,
            }
        }
        let exit = child.wait().await;
        let _ = log.flush().await;
        // A stage that was stopped has no time to clean up.
        let _ = tokio::fs::remove_dir_all(out_dir.join(WORK)).await;
        let seconds = started.elapsed().as_secs_f64();

        if stopping || cancel.flag.load(Ordering::SeqCst) {
            self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                s.status = Status::Cancelled;
                s.seconds = Some(seconds);
            });
            return Status::Cancelled;
        }
        let result = tokio::fs::read(out_dir.join("result.json")).await.ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
        match (exit, result) {
            (Ok(code), Some(result)) if code.success() => {
                let outputs: BTreeMap<String, String> = result
                    .get("outputs")
                    .and_then(Value::as_object)
                    .map(|o| o.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect())
                    .unwrap_or_default();
                let skipped = result.pointer("/metrics/skipped").and_then(Value::as_bool) == Some(true);
                let warnings = warnings_of(&result);
                let models = if skipped { Vec::new() } else { models::used(&self.models, m, &params, &result) };
                self.update(id, |j| if let Some(s) = j.stages.get_mut(&stage) {
                    s.skipped = skipped;
                    s.reused = result.pointer("/metrics/reused").and_then(Value::as_bool) == Some(true);
                    s.warnings = warnings;
                    s.models = models;
                    s.status = finished;
                    s.fraction = Some(1.0);
                    s.message = None;
                    s.seconds = Some(seconds);
                    s.outputs = outputs;
                });
                Status::Done
            }
            (Ok(code), _) => {
                let detail = last_error_line.unwrap_or_else(|| "no error message was printed".into());
                let how = match code.code() {
                    Some(n) => format!("exit code {n}"),
                    None => "stopped by the system, most likely for using too much memory".into(),
                };
                fail(self, format!("{detail} ({how})"))
            }
            (Err(e), _) => fail(self, format!("lost track of the stage process: {e}")),
        }
    }
}

/// One line from a pipe, tolerating bytes that are not UTF-8. None at end of stream.
fn same_file(a: &Path, b: &Path) -> bool {
    let size = |p: &Path| std::fs::metadata(p).map(|m| m.len()).ok();
    size(a).is_some() && size(a) == size(b) && matches!((std::fs::read(a), std::fs::read(b)), (Ok(a), Ok(b)) if a == b)
}

/// Move the folders of these stages; one that is not there is no error.
fn move_folders(names: &[&String], from: &Path, to: &Path) -> std::io::Result<()> {
    names.iter().try_for_each(|n| match std::fs::rename(from.join(n), to.join(n)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    })
}

fn copy_folder(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_folder(&entry.path(), &target)?;
        } else {
            std::fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}

async fn read_line<R: AsyncBufRead + Unpin>(reader: &mut R, buf: &mut Vec<u8>) -> Option<String> {
    // Bytes read before a cancelled call stay in `buf`, so nothing is lost.
    match reader.read_until(b'\n', buf).await {
        Ok(0) | Err(_) if buf.is_empty() => None,
        _ => {
            let line = String::from_utf8_lossy(buf).trim_end_matches(['\n', '\r']).to_string();
            buf.clear();
            Some(line)
        }
    }
}

pub async fn has_systemd_run() -> bool {
    let works = |program, args: &'static [&'static str]| async move {
        Command::new(program).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status().await.is_ok_and(|s| s.success())
    };
    // Without a session of the user's own, as in some containers, scripts/capped.sh runs a stage without a scope.
    works("systemd-run", &["--version"]).await && works("systemctl", &["--user", "show-environment"]).await
}

/// How often to look again whether there is room on the disk.
const LOOK_AGAIN: Duration = Duration::from_millis(if cfg!(test) { 20 } else { 15_000 });

fn no_room(free: u64) -> String {
    format!("Waiting for room on the disk: only {:.1} GB are free. Delete something, and it goes on by itself.", free as f64 / 1e9)
}

/// The running scopes whose names begin so, without their ending.
fn scopes(prefix: &str) -> Vec<String> {
    let out = std::process::Command::new("systemctl")
        .args(["--user", "list-units", "--type=scope", "--plain", "--no-legend", &format!("{prefix}*")])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    let text = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
    text.lines().filter_map(|l| l.split_whitespace().next()?.strip_suffix(".scope")).filter(|u| u.starts_with(prefix)).map(String::from).collect()
}

/// `LEAST_FREE`, or what STUDIO_MIN_FREE_DISK_GB says.
fn least_free() -> u64 {
    std::env::var("STUDIO_MIN_FREE_DISK_GB").ok().and_then(|v| v.parse::<f64>().ok()).map_or(LEAST_FREE, |gb| (gb.max(0.0) * 1e9) as u64)
}

async fn stop_unit(unit: &str, signal: &str) {
    let _ = Command::new("systemctl")
        .args(["--user", "kill", "--signal", signal, &format!("{unit}.scope")])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .await;
}

fn folder_size(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else { return 0 };
    entries
        .flatten()
        .map(|e| match e.metadata() {
            Ok(m) if m.is_dir() => folder_size(&e.path()),
            Ok(m) if m.is_file() => m.len(),
            _ => 0,
        })
        .sum()
}

/// How many stages made something or had nothing to do, leaving out the extras.
fn progress_of<'a>(stages: impl Iterator<Item = (&'a String, &'a StageState)>) -> usize {
    stages.filter(|(name, s)| (s.skipped || !s.outputs.is_empty()) && !EXTRAS.contains(&name.as_str())).count()
}

/// The sentences in a stage's result.json that are meant for the user: `warnings` (a list), `warning`, and
/// the `reason` a stage that was switched on gives for doing nothing.
fn warnings_of(result: &Value) -> Vec<String> {
    let list = result.pointer("/metrics/warnings").and_then(Value::as_array).into_iter().flatten();
    let single = ["/metrics/warning", "/metrics/reason"].into_iter().filter_map(|key| result.pointer(key));
    list.chain(single).filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(String::from).collect()
}

/// A place that is made moving, from a few seconds of video.
fn moves(params: &Map<String, Value>) -> bool {
    params.get("place").and_then(|p| p.get("moving")) == Some(&Value::Bool(true))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hub in a folder of its own with three stages that run in an instant: `one` and `two`, which copies what
    /// `one` made, and `export`. A file called `slow-<stage>` or `broken-<stage>` makes that stage wait or fail.
    fn hub(name: &str) -> Arc<Hub> {
        let root = std::env::temp_dir().join(format!("selenarie-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (order, stage) in ["one", "two", "export"].iter().enumerate() {
            let dir = root.join("stages").join(stage);
            std::fs::create_dir_all(&dir).unwrap();
            let manifest = format!("name = {stage:?}\norder = {order}\ncommand = [\"run.sh\"]\n[[settings]]\nkey = \"seed\"\ntype = \"int\"\ndefault = 1\n");
            std::fs::write(dir.join("stage.toml"), manifest).unwrap();
            let script = format!(
                "#!/bin/sh\ncd \"$2\"\n[ -e ../../broken-{stage} ] && exit 1\nwhile [ -e ../../slow-{stage} ]; do sleep 0.02; done\n\
                 tr -d ' \\n' < {stage}/params.json > {stage}/made.txt\n[ {stage} = two ] && cat one/made.txt >> two/made.txt\n\
                 [ {stage} = export ] && [ -e two/result.json ] && cat two/made.txt >> export/made.txt\n\
                 echo '{{\"outputs\":{{\"mesh\":\"{stage}/made.txt\"}},\"metrics\":{{}}}}' > {stage}/result.json\n"
            );
            let run = dir.join("run.sh");
            std::fs::write(&run, script).unwrap();
            std::fs::set_permissions(&run, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        }
        std::fs::write(root.join("stages/models.toml"), "model = []").unwrap();
        Hub::open(root).unwrap()
    }

    /// A program that another test is just starting holds a copy of the lock for a moment.
    fn open_again(root: &Path) -> Arc<Hub> {
        for _ in 0..100 {
            if let Ok(hub) = Hub::open(root.to_path_buf()) {
                return hub;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Hub::open(root.to_path_buf()).unwrap()
    }

    fn job(hub: &Hub) -> String {
        let (id, _) = hub.new_job_dir().unwrap();
        hub.register(&id, "test", Map::new(), &[], None, false);
        id
    }

    async fn until(hub: &Hub, id: &str, what: impl Fn(&Job) -> bool) -> Job {
        for _ in 0..500 {
            let job = hub.get(id).unwrap();
            if what(&job) && (job.status.is_active() || hub.is_idle()) {
                return job;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("waited too long: {:?}", hub.get(id));
    }

    fn made(hub: &Hub, id: &str, stage: &str) -> String {
        std::fs::read_to_string(hub.root.join("jobs").join(id).join(stage).join("made.txt")).unwrap_or_default()
    }

    fn seed(stage: &str, seed: u64) -> Map<String, Value> {
        serde_json::json!({ stage: { "seed": seed } }).as_object().unwrap().clone()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_waits_while_a_setup_script_changes_programs() {
        let hub = hub("programs");
        hub.spawn_worker();
        let busy = hub.programs.lock().await;
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(hub.get(&id).unwrap().status, Status::Queued);
        drop(busy);
        until(&hub, &id, |j| j.status == Status::Done).await;
        let _ = std::fs::remove_dir_all(&hub.root);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_terminal_notices_that_its_job_is_over() {
        let hub = hub("follow");
        let id = job(&hub);
        hub.lock().jobs.get_mut(&id).unwrap().status = Status::Done;
        // The last message has gone out, but the queue is not marked as empty until a moment later, without another message.
        let cancel = Arc::new(Cancel { flag: AtomicBool::new(false), notify: Notify::new() });
        hub.lock().running = Some((id.clone(), cancel));
        let (later, root) = (hub.clone(), hub.root.clone());
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(200)).await;
            later.lock().running = None;
        });
        let over = tokio::time::timeout(Duration::from_secs(10), crate::follow(&hub, &id, || Ok(()))).await;
        assert!(over.expect("it waits for ever").is_ok());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_job_waits_for_room_on_the_disk() {
        let hub = hub("room");
        let id = job(&hub);
        hub.least_free.store(u64::MAX, Ordering::Relaxed);
        assert!(hub.enqueue(&id, None, false).unwrap_err().contains("free on the disk"));
        // The disk fills up after the job was queued.
        hub.least_free.store(0, Ordering::Relaxed);
        hub.enqueue(&id, None, false).unwrap();
        hub.least_free.store(u64::MAX, Ordering::Relaxed);
        hub.spawn_worker();
        let waits = |j: &Job| j.held.as_ref().is_some_and(|m| m.starts_with("Waiting for room"));
        until(&hub, &id, waits).await;
        assert!(!hub.root.join("jobs").join(&id).join("one").exists()); // nothing was begun
        hub.least_free.store(0, Ordering::Relaxed);
        let done = until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(done.held, None);
        // While it waits it can be cancelled, and nothing was touched.
        let busy = hub.programs.lock().await;
        hub.rerun(&id, "one", &seed("one", 7)).unwrap();
        hub.least_free.store(u64::MAX, Ordering::Relaxed);
        drop(busy);
        until(&hub, &id, waits).await;
        hub.cancel(&id).unwrap();
        let job = until(&hub, &id, |j| !j.status.is_active()).await;
        assert!(job.status == Status::Done && job.held.is_none() && job.previous.is_none() && job.params.get("one").is_none());
        assert_eq!(made(&hub, &id, "one"), "{}");
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[test]
    fn a_change_that_cannot_be_saved_is_said() {
        let hub = hub("unsaved");
        let id = job(&hub);
        // A folder in the way of the file, which stops the administrator too.
        let tmp = hub.root.join("jobs").join(&id).join("job.json.tmp");
        std::fs::create_dir(&tmp).unwrap();
        hub.rename(&id, "New").unwrap();
        assert!(hub.get(&id).unwrap().unsaved.is_some());
        std::fs::remove_dir(&tmp).unwrap();
        hub.rename(&id, "Newer").unwrap();
        assert!(hub.get(&id).unwrap().unsaved.is_none());
        let saved = std::fs::read_to_string(hub.root.join("jobs").join(&id).join("job.json")).unwrap();
        assert!(saved.contains("Newer") && !saved.contains("unsaved"));
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_crash_during_filming_loses_nothing() {
        let first = renamed(hub("crash"), [("one", "finish"), ("two", "render")]);
        first.spawn_worker();
        let id = job(&first);
        first.enqueue(&id, None, false).unwrap();
        until(&first, &id, |j| j.status == Status::Done).await;
        first.rerun(&id, "finish", &seed("finish", 7)).unwrap();
        until(&first, &id, |j| j.status == Status::Done).await;
        let film = made(&first, &id, "render");
        std::fs::write(first.root.join("slow-two"), "").unwrap();
        first.rerun(&id, "render", &seed("render", 3)).unwrap();
        until(&first, &id, |j| j.stages["render"].status == Status::Running).await;
        // What is on the disk at this moment is what a power cut would leave.
        let root = first.root.with_extension("after");
        let _ = std::fs::remove_dir_all(&root);
        copy_folder(&first.root, &root).unwrap();
        std::fs::remove_file(first.root.join("slow-two")).unwrap();
        until(&first, &id, |j| j.status == Status::Done).await;

        let hub = open_again(&root);
        let job = hub.get(&id).unwrap();
        assert_eq!((job.status, made(&hub, &id, "render")), (Status::Done, film));
        assert!(job.params.get("render").is_none() && !root.join("jobs").join(&id).join(UNDO).exists());
        assert_eq!(job.previous.unwrap().from, "finish");
        std::fs::remove_dir_all(&first.root).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn results_that_were_moved_but_not_noted_are_found_again() {
        let first = hub("moved");
        first.spawn_worker();
        let id = job(&first);
        first.enqueue(&id, None, false).unwrap();
        until(&first, &id, |j| j.status == Status::Done).await;
        let busy = first.programs.lock().await;
        first.rerun(&id, "one", &seed("one", 7)).unwrap();
        // As a power cut would leave it: still queued, with its results in the other folder.
        let root = first.root.with_extension("after");
        let _ = std::fs::remove_dir_all(&root);
        copy_folder(&first.root, &root).unwrap();
        drop(busy);
        let dir = root.join("jobs").join(&id);
        std::fs::create_dir_all(dir.join(PREVIOUS)).unwrap();
        for name in ["one", "two"] {
            std::fs::rename(dir.join(name), dir.join(PREVIOUS).join(name)).unwrap();
        }
        let hub = open_again(&root);
        assert_eq!((made(&hub, &id, "one"), made(&hub, &id, "two")), ("{}".into(), "{}{}".into()));
        hub.requeue_waiting();
        hub.spawn_worker();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(job.previous.is_some());
        assert_eq!((made(&hub, &id, "previous/one"), made(&hub, &id, "one")), ("{}".into(), "{\"seed\":7}".into()));
        until(&first, &id, |j| j.status == Status::Done).await;
        std::fs::remove_dir_all(&first.root).unwrap();
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn undoing_twice_loses_nothing() {
        let hub = hub("twice");
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        let done = until(&hub, &id, |j| j.status == Status::Done).await;
        // The first time broke off after the folders had come back.
        let before = Previous { from: "two".into(), status: done.status, params: done.params, stages: done.stages };
        hub.undo(&id, before).unwrap();
        assert_eq!(made(&hub, &id, "two"), "{}{}");
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[test]
    fn settings_of_stages_that_take_no_part_are_dropped() {
        let first = hub("kinds");
        let root = first.root.clone();
        drop(first);
        let file = root.join("stages/two/stage.toml");
        let text = std::fs::read_to_string(&file).unwrap().replacen("command", "kinds = [\"place\"]\ncommand", 1);
        std::fs::write(&file, text).unwrap();
        let hub = open_again(&root);
        let (id, _) = hub.new_job_dir().unwrap();
        let given = serde_json::json!({"one": {"seed": 2}, "two": {"seed": 3}}).as_object().unwrap().clone();
        let job = hub.register(&id, "test", given, &[], None, false);
        assert_eq!(Value::Object(job.params), serde_json::json!({"one": {"seed": 2}}));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_rerun_keeps_the_version_before_it() {
        let hub = hub("keeps");
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(hub.get(&id).unwrap().previous.is_none());

        hub.rerun(&id, "one", &seed("one", 7)).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(made(&hub, &id, "two"), "{}{\"seed\":7}");
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        assert!(job.previous.is_some());

        // Back and forth, files and settings together.
        hub.swap_previous(&id).unwrap();
        assert_eq!(made(&hub, &id, "two"), "{}{}");
        assert!(hub.get(&id).unwrap().params.get("one").is_none());
        hub.swap_previous(&id).unwrap();
        assert_eq!(made(&hub, &id, "two"), "{}{\"seed\":7}");

        // An export changes no model and leaves the kept version alone.
        hub.enqueue(&id, Some("export"), false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        assert!(hub.slim(&id).unwrap() > 0);
        assert!(hub.get(&id).unwrap().previous.is_none() && !hub.root.join("jobs").join(&id).join(PREVIOUS).exists());
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    /// The hub of a test again, with stage folders under other names.
    fn renamed(first: Arc<Hub>, names: [(&str, &str); 2]) -> Arc<Hub> {
        let root = first.root.clone();
        drop(first);
        for (old, new) in names {
            std::fs::rename(root.join("stages").join(old), root.join("stages").join(new)).unwrap();
            let file = root.join("stages").join(new).join("stage.toml");
            let text = std::fs::read_to_string(&file).unwrap().replace(&format!("name = {old:?}"), &format!("name = {new:?}"));
            std::fs::write(&file, text + "[[settings]]\nkey = \"edits\"\ntype = \"string\"\n").unwrap();
            let script = root.join("stages").join(new).join("run.sh");
            let text = std::fs::read_to_string(&script).unwrap().replace(&format!("{old}/"), &format!("{new}/"));
            std::fs::write(&script, text).unwrap();
        }
        open_again(&root)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn filming_again_keeps_the_earlier_splat() {
        let hub = renamed(hub("films"), [("one", "finish"), ("two", "render")]);
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        // With no earlier splat to lose, the earlier video is kept as before.
        hub.rerun(&id, "render", &seed("render", 2)).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(job.previous.unwrap().from, "render");
        hub.rerun(&id, "finish", &seed("finish", 7)).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        hub.rerun(&id, "render", &seed("render", 3)).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(job.previous.unwrap().from, "finish");
        assert_eq!((made(&hub, &id, "previous/finish"), made(&hub, &id, "finish")), ("{}".into(), "{\"seed\":7}".into()));
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn cuts_go_with_the_splat_they_were_made_on() {
        let hub = renamed(hub("cuts"), [("one", "splat"), ("two", "finish")]);
        let id = job(&hub);
        let cuts = |hub: &Hub| hub.get(&id).unwrap().params["finish"].get("edits").cloned();
        let set = |value: Value| hub.change_params(&id, value.as_object().unwrap()).unwrap();
        set(serde_json::json!({"finish": {"edits": "[1]"}}));
        set(serde_json::json!({"finish": {"edits": "[1]", "seed": 4}}));
        set(serde_json::json!({"splat": {}}));
        assert_eq!(cuts(&hub), Some("[1]".into()));
        set(serde_json::json!({"splat": {"seed": 9}}));
        assert_eq!(cuts(&hub), None);
        assert_eq!(hub.get(&id).unwrap().params["finish"]["seed"], 4);
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_stage_with_unchanged_input_is_kept() {
        let first = hub("reuse");
        let root = first.root.clone();
        drop(first);
        let two = root.join("stages/two/stage.toml");
        let text = std::fs::read_to_string(&two).unwrap().replace("[[settings]]", "reuse = true\n[[inputs]]\nkey = \"mesh\"\nfrom = \"one\"\noutput = \"mesh\"\n[[settings]]");
        std::fs::write(&two, text).unwrap();
        std::fs::create_dir_all(root.join("jobs/broken")).unwrap();
        std::fs::write(root.join("jobs/broken/job.json"), "{").unwrap();
        let hub = open_again(&root);
        assert_eq!(hub.unreadable, ["broken"]);
        hub.spawn_worker();
        let id = job(&hub);
        let mut runs = Vec::new();
        for (from, params) in [("one", Map::new()), ("one", Map::new()), ("one", seed("one", 7)), ("two", Map::new()), ("one", seed("two", 5))] {
            hub.rerun(&id, from, &params).unwrap();
            let job = until(&hub, &id, |j| j.status == Status::Done).await;
            runs.push((job.stages["two"].reused, made(&hub, &id, "two")));
        }
        let same = "{}{}".to_string();
        let new = "{}{\"seed\":7}".to_string();
        assert_eq!(runs[..4], [(false, same.clone()), (true, same), (false, new.clone()), (false, new)]);
        assert!(!runs[4].0); // its own settings changed
        std::fs::remove_file(hub.root.join("jobs").join(&id).join("one/made.txt")).unwrap();
        assert!(hub.enqueue(&id, Some("two"), false).unwrap_err().contains("Free space"));
        hub.enqueue(&id, Some("one"), false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn cancelling_brings_results_back() {
        let hub = hub("cancel");
        hub.spawn_worker();
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;

        // While it runs, before anything new was made.
        std::fs::write(hub.root.join("slow-one"), "").unwrap();
        hub.rerun(&id, "one", &seed("one", 7)).unwrap();
        until(&hub, &id, |j| j.stages["one"].status == Status::Running).await;
        // A second request is refused and changes no settings; another job waits and is cancelled in the queue.
        assert!(hub.rerun(&id, "one", &seed("one", 8)).is_err());
        assert_eq!(hub.get(&id).unwrap().params["one"]["seed"], 7);
        hub.cancel(&id).unwrap();
        let back = until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(back.previous.is_none() && back.params.get("one").is_none());
        assert_eq!(made(&hub, &id, "export"), "{}{}{}");
        assert!(back.stages.values().all(|s| s.status == Status::Done && !s.outputs.is_empty()));

        // After a new first stage: the new one stays, the old version is kept, and no export can use it by mistake.
        std::fs::remove_file(hub.root.join("slow-one")).unwrap();
        std::fs::write(hub.root.join("slow-two"), "").unwrap();
        hub.rerun(&id, "one", &seed("one", 9)).unwrap();
        until(&hub, &id, |j| j.stages["two"].status == Status::Running).await;
        hub.cancel(&id).unwrap();
        until(&hub, &id, |j| j.status == Status::Cancelled).await;
        assert_eq!(made(&hub, &id, "one"), "{\"seed\":9}");
        hub.enqueue(&id, Some("export"), false).unwrap();
        until(&hub, &id, |j| j.stages["export"].status == Status::Done && !j.status.is_active()).await;
        assert_eq!(made(&hub, &id, "export"), "{}");
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        // Trying again from there does not replace the complete version with the half one.
        std::fs::remove_file(hub.root.join("slow-two")).unwrap();
        hub.enqueue(&id, Some("two"), false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(made(&hub, &id, "previous/two"), "{}{}");
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn waiting_jobs_survive_a_restart() {
        let first = hub("restart");
        let (a, b) = (job(&first), job(&first));
        first.enqueue(&a, None, false).unwrap();
        first.enqueue(&b, None, false).unwrap();
        assert!(first.enqueue(&a, None, false).is_err());
        let root = first.root.clone();
        drop(first);
        let hub = open_again(&root);
        hub.requeue_waiting();
        assert_eq!(hub.queue_len(), 2);
        hub.cancel(&b).unwrap();
        assert_eq!(hub.get(&b).unwrap().status, Status::Cancelled);
        hub.spawn_worker();
        until(&hub, &a, |j| j.status == Status::Done).await;
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_stage_is_not_hidden_by_a_later_export() {
        let hub = hub("failed");
        hub.spawn_worker();
        let id = job(&hub);
        std::fs::write(hub.root.join("broken-two"), "").unwrap();
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Failed).await;
        hub.enqueue(&id, Some("export"), false).unwrap();
        let job = until(&hub, &id, |j| j.stages["export"].status == Status::Done && !j.status.is_active()).await;
        assert_eq!(job.status, Status::Failed);
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[test]
    fn warnings_reach_the_job() {
        let of = |metrics: Value| warnings_of(&serde_json::json!({ "metrics": metrics }));
        assert_eq!(of(serde_json::json!({ "warnings": ["No usable skeleton", 3, " "], "bones": 19 })), ["No usable skeleton"]);
        assert_eq!(of(serde_json::json!({ "warning": "Almost the whole photo was kept." })), ["Almost the whole photo was kept."]);
        assert_eq!(of(serde_json::json!({ "skipped": true, "reason": "no rigged model to animate" })), ["no rigged model to animate"]);
        assert!(of(serde_json::json!({ "skipped": true })).is_empty());
        assert!(of(serde_json::json!({ "warning": null })).is_empty());
        // A job saved before stages could warn still loads.
        assert!(serde_json::from_str::<StageState>(r#"{"status":"done"}"#).unwrap().warnings.is_empty());
    }

    #[test]
    fn prompts_are_cleaned() {
        assert_eq!(clean_prompt("  a  bronze\tfrog \r\n\n on a rock\u{7}  ").unwrap(), "a bronze frog\n\non a rock");
        assert!(clean_prompt(" \n\t ").is_err());
        assert!(clean_prompt(&"x".repeat(PROMPT_MAX_CHARS + 1)).is_err());
        assert!(clean_prompt(&"é".repeat(PROMPT_MAX_CHARS)).is_ok());
        assert_eq!(name_from_prompt("a knight\nwith a shield"), "a knight");
        assert_eq!(name_from_prompt(&"y".repeat(100)).chars().count(), 80);
    }

    #[test]
    fn image_types() {
        assert_eq!(sniff_image(b"\x89PNG\r\n\x1a\n...."), Some("png"));
        assert_eq!(sniff_image(b"\xff\xd8\xff\xe0...."), Some("jpg"));
        assert_eq!(sniff_image(b"RIFF\0\0\0\0WEBPVP8 "), Some("webp"));
        assert_eq!(sniff_image(b"<svg xmlns="), None);
        assert_eq!(sniff_image(b"<html>"), None);
        assert_eq!(sniff_image(b""), None);
    }

    #[test]
    fn splat_types() {
        assert_eq!(sniff_splat("A.PLY", b"ply\nformat"), Some("ply"));
        assert_eq!(sniff_splat("a.ply", b"\x7fELF"), None);
        assert_eq!(sniff_splat("a.spz", b"\x1f\x8b\x08\0"), Some("spz"));
        assert_eq!(sniff_splat("a.spz", b"NGSP\x04\0"), Some("spz"));
        assert_eq!(sniff_splat("a.sog", b"PK\x03\x04"), Some("sog"));
        assert_eq!(sniff_splat("a.exe", b"ply"), None);
    }

    #[test]
    fn upload_targets_ignore_the_given_name() {
        assert_eq!(Upload::Image.target("../../x.sh", b"\x89PNG\r\n\x1a\n"), Some("input/image.png".into()));
        assert_eq!(Upload::Splat.target("../../m.ply", b"ply\n"), Some("input/splat.ply".into()));
        assert_eq!(Upload::Image.target("a.png", b"plain text"), None);
        assert_eq!(Upload::from_field("splat"), Some(Upload::Splat));
        assert_eq!(Upload::from_field("splat/../x"), None);
        assert_eq!(Upload::View(3).target("../../x.sh", b"\x89PNG\r\n\x1a\n"), Some("input/views/3.png".into()));
    }

    /// A hub with the stages of a moving splat: finish, drive, motion, render and export. Drive has a pause and says that
    /// its result is the earlier one when its settings are; motion has no program at all while `ready` is false.
    fn moving(name: &str, ready: bool) -> Arc<Hub> {
        let first = hub(name);
        let root = first.root.clone();
        drop(first);
        let stages = root.join("stages");
        let script = std::fs::read_to_string(stages.join("one/run.sh")).unwrap();
        std::fs::remove_dir_all(stages.join("one")).unwrap();
        std::fs::remove_dir_all(stages.join("two")).unwrap();
        std::fs::remove_dir_all(stages.join("export")).unwrap();
        let input = |from: &str| format!("[[inputs]]\nkey = \"{from}\"\nfrom = \"{from}\"\noutput = \"mesh\"\nrequired = true\n");
        let follow = "[[settings]]\nkey = \"follow\"\ntype = \"string\"\ndefault = \"film\"\nchoices = [\"film\", \"skeleton\", \"face\"]\n";
        let drive = "[pause]\nwhen = \"follow=film\"\n[[settings]]\nkey = \"source\"\ntype = \"string\"\ndefault = \"off\"\nchoices = [\"off\", \"words\", \"video\"]\n\
                     [[settings]]\nkey = \"video\"\ntype = \"path\"\nrole = \"video\"\n";
        let photo = "[[settings]]\nkey = \"image\"\ntype = \"path\"\nrole = \"image\"\n[[settings]]\nkey = \"edits\"\ntype = \"string\"\n";
        for (order, (stage, top, rest)) in [
            ("finish", "", photo.to_string()),
            ("drive", "switch = \"source\"\n", drive.to_string() + follow),
            ("motion", "with = \"drive.source\"\n", input("drive") + follow),
            ("render", "reuse = true\n", input("finish") + &input("motion")),
            ("export", "reuse = true\n", input("finish") + &input("motion")),
        ]
        .into_iter()
        .enumerate()
        {
            let dir = stages.join(stage);
            std::fs::create_dir_all(&dir).unwrap();
            let text = format!("name = {stage:?}\norder = {order}\ncommand = [\"run.sh\"]\n{top}{rest}[[settings]]\nkey = \"seed\"\ntype = \"int\"\n");
            std::fs::write(dir.join("stage.toml"), text).unwrap();
            if stage == "motion" && !ready {
                continue;
            }
            let mut script = script.replace("one", stage).replace(&format!("d{stage}"), "done");
            if stage == "drive" {
                script += "cmp -s drive/params.json previous/drive/params.json && sed -i 's/\"metrics\":{/\"metrics\":{\"reused\":true/' drive/result.json\nexit 0\n";
            }
            std::fs::write(dir.join("run.sh"), script).unwrap();
            std::fs::set_permissions(dir.join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        }
        let hub = open_again(&root);
        hub.spawn_worker();
        hub
    }

    fn settings(value: Value) -> Map<String, Value> {
        value.as_object().unwrap().clone()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_still_job_starts_no_motion_program() {
        let hub = moving("still", false);
        let (id, _) = hub.new_job_dir().unwrap();
        // Also with "check before going on": there is nothing to check.
        hub.register(&id, "still", Map::new(), &[], None, true);
        hub.enqueue(&id, None, false).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(job.stages["drive"].skipped && job.stages["motion"].skipped && !job.stages["render"].outputs.is_empty());
        assert!(!hub.root.join("jobs").join(&id).join("logs/drive.log").exists());
        // Its video is kept when nothing changed: that there is no motion is no change.
        hub.rerun(&id, "finish", &Map::new()).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(job.stages["render"].reused && job.stages["export"].reused);
        // Made to move without the program for it: an error, not a still video that passes for a moving one.
        hub.rerun(&id, "drive", &settings(serde_json::json!({"drive": {"source": "words"}}))).unwrap();
        until(&hub, &id, |j| j.status == Status::Review).await;
        hub.resume(&id).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Failed).await;
        assert!(job.stages["motion"].error.as_ref().unwrap().contains("could not start"));
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    /// Both stages have to agree on what is followed, and turned joints leave nothing to check.
    #[tokio::test(flavor = "multi_thread")]
    async fn people_follow_a_skeleton() {
        let hub = moving("bones", true);
        let made = |params: Value| {
            let (id, _) = hub.new_job_dir().unwrap();
            hub.register(&id, "x", settings(params), &[], None, true);
            id
        };
        let follows = |id: &str, stage: &str| hub.get(id).unwrap().params.get(stage).and_then(|p| p.get("follow")).and_then(Value::as_str).map(String::from);
        let object = made(serde_json::json!({"splat": {"model": "reconviagen"}, "drive": {"source": "words"}}));
        let still = made(serde_json::json!({"splat": {"model": "lhmpp"}}));
        let asked = made(serde_json::json!({"splat": {"model": "lhmpp"}, "drive": {"source": "words", "follow": "film"}}));
        let person = made(serde_json::json!({"splat": {"model": "lhmpp"}, "drive": {"source": "words"}}));
        assert_eq!((follows(&object, "drive"), follows(&still, "drive"), follows(&still, "motion")), (None, None, None));
        assert_eq!(follows(&asked, "motion").as_deref(), Some("film"));
        let head = made(serde_json::json!({"splat": {"model": "uika"}, "drive": {"source": "words"}}));
        assert_eq!((follows(&head, "drive").as_deref(), follows(&head, "motion").as_deref()), (Some("face"), Some("face")));
        assert_eq!((follows(&person, "drive").as_deref(), follows(&person, "motion").as_deref()), (Some("skeleton"), Some("skeleton")));
        hub.enqueue(&person, None, false).unwrap();
        until(&hub, &person, |j| j.status == Status::Done).await; // although it was to stop for a look
        hub.rerun(&person, "drive", &settings(serde_json::json!({"drive": {"source": "words"}}))).unwrap();
        until(&hub, &person, |j| j.status == Status::Review).await;
        assert_eq!(follows(&person, "motion"), None, "a film again, for both");
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_finished_job_is_made_to_move() {
        let hub = moving("moves", true);
        let id = job(&hub);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        let file = |stage: &str| std::fs::metadata(hub.root.join("jobs").join(&id).join(stage).join("made.txt")).unwrap().modified().unwrap();
        let splat = file("finish");
        hub.rerun(&id, "drive", &settings(serde_json::json!({"drive": {"source": "words"}}))).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(file("finish"), splat, "the splat stays");
        assert!(!job.stages["motion"].skipped && !job.stages["render"].reused, "a still video is no video of a moving splat");
        // Filming again leaves the movement alone, and so does a job from before there was motion.
        let moved = file("motion");
        hub.rerun(&id, "render", &seed("render", 2)).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(file("motion"), moved);
        hub.update(&id, |j| {
            j.previous = None;
            j.stages.remove("drive");
            j.stages.remove("motion");
        });
        hub.rerun(&id, "finish", &Map::new()).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(!job.stages["render"].reused);
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_second_movement_can_be_cancelled() {
        let hub = moving("second", true);
        let id = job(&hub);
        let dir = hub.root.join("jobs").join(&id);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        // An earlier splat takes the place of the earlier version.
        hub.rerun(&id, "finish", &seed("finish", 7)).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        let words = |seed: u64| settings(serde_json::json!({"drive": {"source": "words", "seed": seed}}));
        hub.rerun(&id, "drive", &words(1)).unwrap();
        let first = until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(!first.stages["motion"].outputs.is_empty() && !dir.join("undo").exists());
        std::fs::write(dir.join("drive/made.zip"), "long work").unwrap();
        std::fs::write(dir.join("drive/made.zip.key"), "k").unwrap();

        std::fs::write(hub.root.join("slow-drive"), "").unwrap();
        hub.rerun(&id, "drive", &words(2)).unwrap();
        until(&hub, &id, |j| j.stages["drive"].status == Status::Running).await;
        assert!(dir.join("undo/drive/made.zip").exists(), "the stage can still find it");
        std::fs::create_dir_all(dir.join("drive/work")).unwrap();
        hub.cancel(&id).unwrap();
        let _ = std::fs::remove_file(hub.root.join("slow-drive"));
        let job = until(&hub, &id, |j| !j.status.is_active()).await;
        assert_eq!((job.status, &job.params, job.previous.unwrap().from.as_str()), (Status::Done, &first.params, "finish"));
        assert_eq!(job.stages["motion"].outputs, first.stages["motion"].outputs);
        assert_eq!(made(&hub, &id, "drive"), "{\"seed\":1,\"source\":\"words\"}");
        assert!(!dir.join("undo").exists() && !dir.join("drive/work").exists());

        // Back to still and to the same words again: what took long is still there.
        hub.rerun(&id, "drive", &settings(serde_json::json!({"drive": {"source": "off"}}))).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        assert!(dir.join("drive/made.zip.key").exists() && dir.join("drive/made.zip").exists() && !dir.join("undo").exists());
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn long_work_outlives_the_earlier_version() {
        let hub = moving("costly", true);
        let id = job(&hub);
        let dir = hub.root.join("jobs").join(&id);
        hub.enqueue(&id, None, false).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        let source = |source: &str| settings(serde_json::json!({"drive": {"source": source}}));
        for (step, name) in ["words", "off", "words"].iter().enumerate() {
            hub.rerun(&id, "drive", &source(name)).unwrap();
            until(&hub, &id, |j| j.status == Status::Done).await;
            if step == 0 {
                std::fs::write(dir.join("drive/made.zip"), "long work").unwrap();
                std::fs::write(dir.join("drive/made.zip.key"), "k").unwrap();
            }
        }
        assert!(["drive", "previous/drive"].iter().any(|f| dir.join(f).join("made.zip").exists() && dir.join(f).join("made.zip.key").exists()));
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_movement_already_checked_is_not_shown_again() {
        let hub = moving("checked", true);
        let (id, _) = hub.new_job_dir().unwrap();
        hub.register(&id, "checked", settings(serde_json::json!({"drive": {"source": "words"}})), &[], None, true);
        hub.enqueue(&id, None, false).unwrap();
        let job = until(&hub, &id, |j| j.status == Status::Review).await;
        assert_eq!((job.stages["drive"].status, job.stages["motion"].status), (Status::Review, Status::Pending));
        // Filming before there is a movement: refused at once, and the job goes on waiting.
        let why = hub.rerun(&id, "render", &seed("render", 5)).unwrap_err();
        let still = hub.get(&id).unwrap();
        assert!(why.contains("go on with it first") && still.status == Status::Review && still.params == job.params, "{why}");
        hub.resume(&id).unwrap();
        until(&hub, &id, |j| j.status == Status::Done).await;
        // A cut by hand: the same driving video, so no second question.
        hub.rerun(&id, "finish", &settings(serde_json::json!({"finish": {"edits": "[1]"}}))).unwrap();
        let job = until(&hub, &id, |j| matches!(j.status, Status::Done | Status::Review)).await;
        assert_eq!((job.status, job.stages["drive"].reused), (Status::Done, true));
        // Another movement is asked about, and the splat from before the cut stays the earlier version.
        hub.rerun(&id, "drive", &settings(serde_json::json!({"drive": {"source": "words", "seed": 5}}))).unwrap();
        let job = until(&hub, &id, |j| matches!(j.status, Status::Done | Status::Review)).await;
        assert_eq!((job.status, job.previous.unwrap().from.as_str()), (Status::Review, "finish"));
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_video_starts_a_job_or_moves_one() {
        let hub = moving("videos", true);
        let start = |uploads: &[(Upload, String)]| {
            let (id, _) = hub.new_job_dir().unwrap();
            hub.register(&id, "v", Map::new(), uploads, None, false)
        };
        let (photo, video, splat) = ((Upload::Image, "input/image.png".to_string()), (Upload::Video, "input/video.mp4".to_string()), (Upload::Splat, "input/splat.ply".to_string()));
        let alone = start(std::slice::from_ref(&video));
        assert_eq!((alone.kind.as_str(), alone.params["finish"]["image"].as_str(), alone.params["drive"]["source"].as_str()), (OBJECT, Some("input/video.mp4"), Some("video")));
        // In whichever order they arrive.
        let with_photo = start(&[video.clone(), photo]);
        assert_eq!((with_photo.params["finish"]["image"].as_str(), with_photo.params["drive"]["video"].as_str()), (Some("input/image.png"), Some("input/video.mp4")));
        assert_eq!(start(&[video, splat]).kind, "import");
        // One that is added later gets a name of its own; one that no version uses goes.
        let add = || {
            let (name, part) = hub.new_part(&alone.id, Upload::Video).unwrap();
            std::fs::write(part.join("input/video.mov"), "x").unwrap();
            hub.keep_added(&alone.id, &name, &part.join("input/video.mov")).unwrap()
        };
        let dir = hub.root.join("jobs").join(&alone.id);
        let (a, b) = (add(), add());
        assert!(a.ends_with(".mov") && !dir.join(&a).exists() && dir.join(&b).is_file());
        hub.change_params(&alone.id, &settings(serde_json::json!({"drive": {"source": "video", "video": b}}))).unwrap();
        add();
        assert!(dir.join(&b).is_file());
        std::fs::remove_dir_all(&hub.root).unwrap();
    }

    #[test]
    fn more_photos_go_to_the_model_that_takes_them() {
        let first = hub("views");
        let root = first.root.clone();
        drop(first);
        for (from, to, setting) in [("one", "cutout", "key = \"views\"\ntype = \"path\"\nrole = \"views\""), ("two", "splat", "key = \"model\"\ntype = \"string\"\ndefault = \"auto\"")] {
            let folder = root.join("stages").join(to);
            std::fs::rename(root.join("stages").join(from), &folder).unwrap();
            let text = std::fs::read_to_string(folder.join("stage.toml")).unwrap();
            let text = text.replace(&format!("name = \"{from}\""), &format!("name = \"{to}\"")).replacen("[[settings]]", &format!("[[settings]]\n{setting}\n[[settings]]"), 1);
            std::fs::write(folder.join("stage.toml"), text.replace("from = \"one\"", "from = \"cutout\"").replace("from = \"two\"", "from = \"splat\"")).unwrap();
        }
        let hub = open_again(&root);
        assert!(hub.takes_views());
        let start = |given: Value| {
            let (id, dir) = hub.new_job_dir().unwrap();
            let photo = dir.join("mine.png");
            std::fs::write(&photo, b"\x89PNG\r\n\x1a\n").unwrap();
            let uploads: Vec<_> = [Upload::View(1), Upload::Image].into_iter().map(|kind| (kind, hub.import_file(&dir, kind, &photo).unwrap())).collect();
            assert!(dir.join("input/views/1.png").is_file());
            hub.register(&id, "p", settings(given), &uploads, None, false).params
        };
        let made = start(serde_json::json!({}));
        assert_eq!((made["cutout"]["views"].as_str(), made["splat"]["model"].as_str()), (Some("input/views"), Some("reconviagen")));
        assert_eq!(start(serde_json::json!({"splat": {"model": "lhmpp"}}))["splat"]["model"].as_str(), Some("lhmpp"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn what_a_job_can_start_from() {
        use Upload::*;
        for good in [&[Image][..], &[Splat], &[Video], &[Image, Video], &[Video, Splat], &[View(1), Image, View(2)]] {
            assert!(check_start(good, false).is_ok(), "{good:?}");
        }
        assert!(check_start(&[], true).is_ok());
        assert!(check_start(&[View(1)], false).is_err() && check_start(&[Splat, View(1)], false).is_err() && check_start(&[View(1)], true).is_err());
        assert!(check_start(&[Image, View(1), View(2), View(3), View(4), View(5), View(6), View(7), View(8)], false).is_err());
        assert!(check_start(&[], false).is_err() && check_start(&[Image, Splat], false).is_err() && check_start(&[Image], true).is_err() && check_start(&[Video], true).is_err());
    }

    #[test]
    fn a_place_starts_from_photos_or_a_walk() {
        use Upload::*;
        let photos = |n: u16| check_start(&(1..=n).map(Photo).collect::<Vec<_>>(), false);
        assert!(photos(1).is_ok() && photos(8).is_ok() && photos(200).is_ok() && check_start(&[Walk], false).is_ok());
        assert!(photos(2).is_ok() && photos(7).is_ok() && photos(201).is_err());
        for bad in [&[Photo(1), Walk][..], &[Photo(1), Image], &[Walk, Video], &[Walk, Splat]] {
            assert!(check_start(bad, false).is_err(), "{bad:?}");
        }
        assert!(check_start(&[Walk], true).is_err());
        assert_eq!(Photo(7).target("a.jpg", b"\xff\xd8\xff").as_deref(), Some("input/photos/007.jpg"));
        assert_eq!((Photo(1).job_kind(), Walk.job_kind()), ("place", "place"));
    }

    #[test]
    fn a_scene_that_moves_follows_its_moments() {
        let first = hub("scene");
        let root = first.root.clone();
        drop(first);
        let folder = root.join("stages/motion");
        std::fs::rename(root.join("stages/two"), &folder).unwrap();
        let text = std::fs::read_to_string(folder.join("stage.toml")).unwrap();
        let setting = "[[settings]]\nkey = \"follow\"\ntype = \"string\"\ndefault = \"film\"\n[[settings]]";
        std::fs::write(folder.join("stage.toml"), text.replace("name = \"two\"", "name = \"motion\"").replacen("[[settings]]", setting, 1)).unwrap();
        let text = std::fs::read_to_string(root.join("stages/one/stage.toml")).unwrap().replace("name = \"one\"", "name = \"render\"");
        std::fs::rename(root.join("stages/one"), root.join("stages/render")).unwrap();
        let own = ["move", "shape", "seconds"].map(|key| format!("[[settings]]\nkey = {key:?}\ntype = {:?}\ndefault = {}\n", if key == "seconds" { "int" } else { "string" }, if key == "seconds" { "4" } else { "\"\"" }));
        std::fs::write(root.join("stages/render/stage.toml"), text + &own.concat()).unwrap();
        let hub = open_again(&root);
        let follow = |given: Value| {
            let (id, _) = hub.new_job_dir().unwrap();
            let made = hub.register(&id, "s", settings(given), &[(Upload::Walk, "input/walk.mp4".into())], None, false);
            made.params.get("motion").and_then(|p| p.get("follow")).and_then(Value::as_str).map(String::from)
        };
        assert_eq!(follow(serde_json::json!({"place": {"moving": true}})).as_deref(), Some("moments"));
        assert_eq!(follow(serde_json::json!({"place": {"moving": false}})), None);
        // One walks along with a scene, and around a person.
        let film = |given: Value| {
            let (id, _) = hub.new_job_dir().unwrap();
            let made = hub.register(&id, "s", settings(given), &[(Upload::Walk, "input/walk.mp4".into())], None, false);
            made.params.get("render").cloned().unwrap_or_default()
        };
        assert_eq!(film(serde_json::json!({"place": {"moving": true}}))["move"], "walk");
        // An upright video gives an upright film; a wide one would show what nobody recorded.
        assert_eq!(film(serde_json::json!({"place": {"moving": false}}))["shape"], "as filmed");
        let person = film(serde_json::json!({"place": {"moving": true, "filmed": "person"}}));
        assert!(person.get("move").is_none() && person["shape"] == "tall", "{person}");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn video_types() {
        assert_eq!(sniff_video(b"\0\0\0\x20ftypisom\0\0\x02\0"), Some("mp4"));
        assert_eq!(sniff_video(b"\0\0\0\x14ftypqt  \0\0\0\0"), Some("mov"));
        assert_eq!(sniff_video(b"\0\0\0\x08wide\0\0\0\0mdat"), Some("mov"));
        assert_eq!(sniff_video(b"\0\0\0\x18ftypheic\0\0\0\0"), None);
        assert_eq!(sniff_video(b"\0\0\0\x18ftypavif\0\0\0\0"), None);
        assert_eq!(sniff_video(b"\x1a\x45\xdf\xa3\x9fB\x86\x81\x01B\xf7\x81\x01B\xf2\x81\x04B\xf3\x81\x08B\x82\x84webm"), Some("webm"));
        assert_eq!(sniff_video(b"\x1a\x45\xdf\xa3\xa3B\x86\x81\x01B\xf7\x81\x01B\xf2\x81\x04B\xf3\x81\x08B\x82\x88matroska"), None);
        assert_eq!(sniff_video(b"GIF89a\x40\x01"), Some("gif"));
        assert_eq!(sniff_video(b"#EXTM3U\nhttp://x"), None);
        assert_eq!(sniff_video(b""), None);
        assert_eq!(sniff_sound(b"RIFF\x24\0\0\0WAVEfmt "), Some("wav"));
        assert_eq!(sniff_sound(b"\0\0\0\x20ftypM4A \0\0\0\0"), Some("m4a"));
        assert_eq!((sniff_sound(b"ID3\x04"), sniff_sound(b"\xff\xfb\x90\x64"), sniff_sound(b"\xff\xd8\xff\xe0")), (Some("mp3"), Some("mp3"), None));
        assert_eq!((sniff_sound(b"OggS\0"), sniff_sound(b"fLaC\0"), sniff_sound(b"GIF89a\x40\x01"), sniff_sound(b"")), (Some("ogg"), Some("flac"), None, None));
        assert_eq!(Upload::Voice.target("x", b"OggS\0"), Some("input/voice.ogg".into()));
        assert!(check_start(&[Upload::Image, Upload::Voice], false).is_err());
        assert_eq!(Upload::Video.target("../../x.sh", b"GIF89a\x40\x01"), Some("input/video.gif".into()));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_reaches_the_stages_of_its_kind() {
        let first = hub("kinds");
        let root = first.root.clone();
        drop(first);
        for (stage, kinds, role) in [("one", "\"object\"", "image"), ("two", "\"object\", \"import\"", "splat")] {
            let file = root.join("stages").join(stage).join("stage.toml");
            let text = std::fs::read_to_string(&file).unwrap().replace("[[settings]]", &format!("kinds = [{kinds}]\n[[settings]]\nkey = \"file\"\ntype = \"path\"\nrole = {role:?}\n[[settings]]"));
            std::fs::write(&file, text).unwrap();
        }
        let hub = open_again(&root);
        hub.spawn_worker();
        let (id, _) = hub.new_job_dir().unwrap();
        let made = hub.register(&id, "mine", Map::new(), &[(Upload::Splat, "input/splat.ply".into())], None, false);
        assert_eq!((made.kind.as_str(), made.stages.contains_key("one")), ("import", false));
        assert_eq!((made.params["two"]["file"].as_str(), made.params.get("one")), (Some("input/splat.ply"), None));
        hub.enqueue(&id, None, false).unwrap();
        let done = until(&hub, &id, |j| j.status == Status::Done).await;
        assert_eq!(done.stages.keys().collect::<Vec<_>>(), ["export", "two"]);
        assert!(!root.join("jobs").join(&id).join("one").exists());
        assert!(hub.rerun(&id, "one", &Map::new()).unwrap_err().contains("no step of this job"));
        assert_eq!(serde_json::from_str::<Job>(r#"{"id":"a","name":"b","created":1,"status":"done"}"#).unwrap().kind, OBJECT);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
