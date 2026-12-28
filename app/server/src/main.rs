//! `studio`: runs the Selenarie pipeline from the command line or serves the local UI.

mod console;
mod downloads;
mod folders;
mod http;
mod jobs;
mod logo;
mod manifest;
mod models;
mod sysinfo;
mod term;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use serde_json::{Map, Value};

use jobs::{Hub, Status, Upload};

#[derive(Parser)]
#[command(name = "studio", version, about = "Selenarie: photo to Gaussian splat, on this machine")]
struct Cli {
    /// Project folder (the one containing stages/). Found automatically when omitted.
    #[arg(long, env = "STUDIO_ROOT", global = true)]
    root: Option<PathBuf>,
    /// Colour in the terminal: auto (when it is a terminal and NO_COLOR is unset), always or never.
    #[arg(long, value_enum, default_value_t = term::ColorChoice::Auto, global = true)]
    color: term::ColorChoice,
    #[command(subcommand)]
    command: Cmd,
}

// Parsed once at start-up, so the size of the Run variant does not matter.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Cmd {
    /// List the stages and their settings.
    Stages,
    /// List the presets and what each one changes.
    Presets,
    /// Choose which models to use and download them (also under Models in the page).
    Models {
        #[command(subcommand)]
        action: Option<ModelsCmd>,
    },
    /// Turn one photo, a description, a video or a splat file of your own into a finished splat and wait for it.
    #[command(group(clap::ArgGroup::new("source").required(true).multiple(true).args(["image", "prompt", "splat", "video", "place"])))]
    Run {
        /// PNG, JPEG or WebP photo.
        #[arg(conflicts_with_all = ["prompt", "splat"])]
        image: Option<PathBuf>,
        /// Up to seven more photos of the same object, taken from other sides. For a person add --set splat.model=lhmpp, for a head that can talk splat.model=uika.
        #[arg(num_args = 0..=jobs::MOST_VIEWS, requires = "image")]
        more: Vec<PathBuf>,
        /// Describe the object instead of giving a photo; a picture is drawn from it first.
        #[arg(long, conflicts_with_all = ["splat", "video"])]
        prompt: Option<String>,
        /// Move the splat as in this video (MP4, MOV, WebM or GIF), which has to start in the pose of the photo or the splat.
        /// Given alone, its first frame is the photo.
        #[arg(long)]
        video: Option<PathBuf>,
        /// Start from a splat you already have (PLY, SPZ, SOG, SPLAT or KSPLAT), to clean, film and export it.
        #[arg(long)]
        splat: Option<PathBuf>,
        /// Make a place, such as a room or a garden, from many overlapping photos, a folder of them, or one video of walking through it. With --set place.moving=true a few seconds of video become a scene that moves
        #[arg(long, num_args = 1.., conflicts_with_all = ["image", "prompt", "splat", "video"])]
        place: Vec<PathBuf>,
        /// Name shown for the job.
        #[arg(long)]
        name: Option<String>,
        /// Start from a named preset (see `studio presets`); --set still wins.
        #[arg(long)]
        preset: Option<String>,
        /// Change a setting, for example --set splat.gaussians=524288
        #[arg(long = "set", value_name = "STAGE.KEY=VALUE")]
        set: Vec<String>,
        /// Stop to check the picture (from a description) and the cut-out; go on with `studio continue <job>`.
        #[arg(long)]
        review: bool,
    },
    /// Go on with a job that stopped for you to check its cut-out.
    Continue {
        /// Job id (folder name under jobs/).
        job: String,
        /// A choice made while checking, for example --set splat.seed=2
        #[arg(long = "set", value_name = "STAGE.KEY=VALUE")]
        set: Vec<String>,
    },
    /// Make the splat of a finished job move. The splat itself stays as it is.
    #[command(group(clap::ArgGroup::new("how").required(true).args(["words", "video", "voice"])))]
    Animate {
        /// Job id (folder name under jobs/).
        job: String,
        /// What it should do, for example "walks slowly forward". For a talking head: what it says.
        #[arg(long)]
        words: Option<String>,
        /// Move it as in this video, which has to start in the pose of the splat.
        #[arg(long)]
        video: Option<PathBuf>,
        /// Only for a talking head: say what is said in this recording (WAV, MP3, M4A, OGG or FLAC).
        #[arg(long)]
        voice: Option<PathBuf>,
        #[arg(long = "set", value_name = "STAGE.KEY=VALUE")]
        set: Vec<String>,
    },
    /// Free disk space: delete the versions of finished jobs from before their last rerun.
    Slim {
        /// Job id; leave out to do every finished job.
        job: Option<String>,
    },
    /// Run an existing job again from one stage onward.
    Rerun {
        /// Job id (folder name under jobs/).
        job: String,
        /// First stage to run again.
        #[arg(long)]
        from: String,
        #[arg(long = "set", value_name = "STAGE.KEY=VALUE")]
        set: Vec<String>,
    },
    /// Serve the browser UI on this machine only.
    Serve {
        #[arg(long, default_value_t = 7861)]
        port: u16,
        /// Open the page in the browser. When Selenarie runs already, only that.
        #[arg(long)]
        open: bool,
    },
}

#[derive(Subcommand)]
enum ModelsCmd {
    /// List every model with its licence and size.
    List,
    /// Add models by id, for example `studio models add triposplat`.
    Add {
        #[arg(required = true)]
        ids: Vec<String>,
    },
    /// Show or choose the ComfyUI whose models are used too. Selenarie only reads there.
    Folder {
        /// Your ComfyUI, its models folder or an extra_model_paths.yaml; `auto` to look in the usual places
        place: Option<String>,
    },
}

fn find_root(given: Option<PathBuf>) -> Result<PathBuf, String> {
    let is_root = |p: &Path| p.join("stages").join("stagelib.py").is_file();
    if let Some(root) = given {
        // The stages are started in folders of their own, where a relative path would lead nowhere.
        return if is_root(&root) { std::path::absolute(&root).map_err(|e| format!("{}: {e}", root.display())) } else { Err(format!("{} is not a Selenarie folder", root.display())) };
    }
    let starts = [std::env::current_dir().ok(), std::env::current_exe().ok()];
    for start in starts.into_iter().flatten() {
        if let Some(found) = start.ancestors().find(|p| is_root(p)) {
            return Ok(found.to_path_buf());
        }
    }
    Err("could not find the Selenarie folder; run from inside it or pass --root".into())
}

/// Parse `stage.key=value` pairs into `{stage: {key: value}}`. The stages say which settings are text.
fn parse_sets(sets: &[String], stages: &[manifest::Manifest]) -> Result<Value, String> {
    let mut out = Map::new();
    for item in sets {
        let (path, raw) = item.split_once('=').ok_or_else(|| format!("--set {item}: expected STAGE.KEY=VALUE"))?;
        let (stage, key) = path.split_once('.').ok_or_else(|| format!("--set {item}: expected STAGE.KEY=VALUE"))?;
        // No setting holds a list or a table; text that looks like one, such as placed joints, stays text.
        let text = stages.iter().find(|m| m.name == stage).and_then(|m| m.setting(key)).is_some_and(|s| !matches!(s.kind.as_str(), "int" | "float" | "bool"));
        let value = match serde_json::from_str(raw) {
            _ if text => Value::String(raw.to_string()),
            Ok(Value::Array(_) | Value::Object(_)) | Err(_) => Value::String(raw.to_string()),
            Ok(value) => value,
        };
        let entry = out.entry(stage.to_string()).or_insert_with(|| Value::Object(Map::new()));
        if let Some(obj) = entry.as_object_mut() {
            obj.insert(key.to_string(), value);
        }
    }
    Ok(Value::Object(out))
}

/// Lay `over` on top of `base`; both are `{stage: {key: value}}`.
fn overlay(base: &Map<String, Value>, over: &Value) -> Value {
    let mut out = base.clone();
    for (stage, settings) in over.as_object().into_iter().flatten() {
        let entry = out.entry(stage.clone()).or_insert_with(|| Value::Object(Map::new()));
        match (entry.as_object_mut(), settings.as_object()) {
            (Some(target), Some(given)) => target.extend(given.clone()),
            // Not a table: keep it so validation reports the mistake.
            _ => *entry = settings.clone(),
        }
    }
    Value::Object(out)
}

/// The files a place is made from: photos, those in a folder, or one video.
fn files_of_place(given: &[PathBuf]) -> Result<Vec<(Upload, PathBuf)>, String> {
    let ending = |p: &Path| p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if let [one] = given
        && ["mp4", "mov", "webm", "gif"].contains(&ending(one).as_str())
    {
        return Ok(vec![(Upload::Walk, one.clone())]);
    }
    let mut photos = Vec::new();
    for path in given {
        if path.is_dir() {
            let entries = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?.flatten().map(|e| e.path());
            let mut found: Vec<_> = entries.filter(|p| ["jpg", "jpeg", "png", "webp"].contains(&ending(p).as_str())).collect();
            if found.is_empty() {
                return Err(format!("{}: there are no photos in this folder", path.display()));
            }
            found.sort();
            photos.extend(found);
        } else {
            photos.push(path.clone());
        }
    }
    let files: Vec<_> = (1..).zip(photos).map(|(n, path)| (Upload::Photo(n), path)).collect();
    if !files.is_empty() {
        jobs::check_start(&files.iter().map(|(kind, _)| *kind).collect::<Vec<_>>(), false)?;
    }
    Ok(files)
}

/// The ways to be asked to stop: Ctrl-C, `kill` or the end of the session, and the closing of the terminal. Each would
/// otherwise end the program at once and leave its stage running.
struct Stop {
    interrupt: tokio::signal::unix::Signal,
    terminate: tokio::signal::unix::Signal,
    /// None when started with `nohup`, which asks to outlive the terminal.
    hangup: Option<tokio::signal::unix::Signal>,
}

impl Stop {
    fn new() -> Result<Stop, String> {
        use tokio::signal::unix::{SignalKind, signal};
        let on = |kind| signal(kind).map_err(|e| format!("could not listen for signals: {e}"));
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let ignored = status.lines().find_map(|l| u64::from_str_radix(l.strip_prefix("SigIgn:")?.trim(), 16).ok()).unwrap_or(0);
        let hangup = if ignored & 1 == 0 { Some(on(SignalKind::hangup())?) } else { None };
        Ok(Stop { interrupt: on(SignalKind::interrupt())?, terminate: on(SignalKind::terminate())?, hangup })
    }

    async fn asked(&mut self) {
        let hangup = async {
            match &mut self.hangup {
                Some(signal) => signal.recv().await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = self.interrupt.recv() => {}
            _ = self.terminate.recv() => {}
            _ = hangup => {}
        }
    }
}

/// Start the job with `start`, then report its progress until it stops;
/// Ctrl-C cancels it.
async fn follow(hub: &Arc<Hub>, id: &str, start: impl FnOnce() -> Result<(), String>) -> Result<ExitCode, String> {
    // Listen before starting, so the first events are not missed.
    let mut events = hub.subscribe();
    let mut watcher = console::Watcher::new(hub.list());
    let mut stop = Stop::new()?;
    hub.spawn_worker();
    start()?;
    let mut tick = tokio::time::interval(std::time::Duration::from_secs(1));
    let mut interrupted = false;
    loop {
        // True when the job may have stopped and is worth looking at.
        let check = tokio::select! {
            message = events.recv() => match message {
                Ok(text) => {
                    watcher.message(&text, hub).iter().for_each(|l| term::log(l));
                    true
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                    watcher.resync(hub).iter().for_each(|l| term::log(l));
                    true
                }
                Err(_) => return Ok(ExitCode::FAILURE),
            },
            _ = tick.tick() => {
                watcher.sample(&hub.root).await;
                term::status(watcher.status(hub, None));
                // The last message comes a moment before the queue is empty, and no other follows.
                true
            }
            _ = stop.asked(), if !interrupted => {
                interrupted = true;
                term::log(&term::yellow("Stopping…"));
                let _ = hub.cancel(id);
                true
            }
        };
        let Some(job) = hub.get(id).filter(|_| check) else { continue };
        if job.status.is_active() || !hub.is_idle() {
            continue;
        }
        // Everything has been said by now, but perhaps not all of it was read.
        loop {
            use tokio::sync::broadcast::error::TryRecvError;
            match events.try_recv() {
                Ok(text) => watcher.message(&text, hub).iter().for_each(|l| term::log(l)),
                Err(TryRecvError::Lagged(_)) => watcher.resync(hub).iter().for_each(|l| term::log(l)),
                Err(_) => break,
            }
        }
        term::clear_status();
        let dir = hub.root.join("jobs").join(id);
        term::print(&format!("\n{}", term::accent(&format!("━━ {} ", job.name))));
        let mut next = Vec::new();
        for m in &hub.manifests {
            let Some(s) = job.stages.get(&m.name) else { continue };
            if matches!(s.status, Status::Pending | Status::Queued) {
                if console::runs_in(&job, m) {
                    next.push(m.name.clone());
                }
                continue;
            }
            let took = term::dim(&term::duration(s.seconds.unwrap_or(0.0)));
            let name = term::pad(&m.name, 9);
            term::print(&match (s.status, &s.error) {
                (Status::Done, _) if s.skipped => format!("  {} {name} {}", term::dim("–"), term::dim("off")),
                (Status::Done, _) if s.reused => format!("  {} {name} {}", term::green("✓"), term::dim("unchanged, kept")),
                (Status::Done, _) => format!("  {} {name} {took}", term::green("✓")),
                (Status::Review, _) => format!("  {} {name} {took} {}", term::cyan("◆"), term::cyan("ready to check")),
                (Status::Failed, Some(e)) => format!("  {} {name} {}", term::red("✗"), term::red(&format!("FAILED: {e}"))),
                (Status::Cancelled, _) => format!("  {} {name} {took} {}", term::yellow("■"), term::yellow("cancelled")),
                (status, _) => format!("  {} {name} {}", term::dim("·"), term::dim(&format!("{status:?}").to_lowercase())),
            });
            for warning in &s.warnings {
                term::print(&format!("    {}", term::yellow(warning)));
            }
        }
        if !next.is_empty() {
            term::print(&format!("  {} {}", term::dim("…"), term::dim(&format!("next: {}", next.join(", ")))));
        }
        if job.status == Status::Review {
            term::print(&format!(
                "\nLook at the result, then: {}   {}",
                term::bold(&format!("studio continue {id}")),
                term::dim(&format!("(or: studio rerun {id} --from <stage> for another try)"))
            ));
        }
        return if matches!(job.status, Status::Done | Status::Review) {
            if let Some(note) = models::commercial_note(job.stages.values().filter(|s| s.status == Status::Done).flat_map(|s| &s.models)) {
                term::print(&format!("\n{}", term::yellow(&note)));
            }
            term::print(&format!("\n{}", term::accent("Files")));
            for m in &hub.manifests {
                if let Some(s) = job.stages.get(&m.name) {
                    for (key, rel) in &s.outputs {
                        term::print(&format!("  {} {}", term::pad(&term::cyan(&format!("{}.{key}", m.name)), 24), dir.join(rel).display()));
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        } else {
            term::print(&format!("\n{} {}", term::dim("Logs:"), dir.join("logs").display()));
            Ok(ExitCode::FAILURE)
        };
    }
}

/// Where the running server leaves the link to its page, for a second start with `--open`. The link lets its reader in, so
/// it goes only where nobody else on this computer can look; without such a folder there is none.
fn link_file(port: u16) -> Option<PathBuf> {
    std::env::var_os("XDG_RUNTIME_DIR").map(|dir| PathBuf::from(dir).join(format!("selenarie-{port}.link")))
}

fn leave_link(file: &Path, url: &str) -> std::io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let _ = std::fs::remove_file(file);
    std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(file)?.write_all(url.as_bytes())
}

/// The link to the page of a server that runs at this port. A server that was killed leaves its link behind; nobody answers then.
fn running(port: u16) -> Option<String> {
    let url = std::fs::read_to_string(link_file(port)?).ok()?;
    let at = std::net::SocketAddr::from((std::net::Ipv4Addr::LOCALHOST, port));
    std::net::TcpStream::connect_timeout(&at, std::time::Duration::from_secs(1)).ok().map(|_| url)
}

/// Show the page in the user's browser. The link is printed as well, so nothing is lost when this does not work.
fn open_page(url: &str) {
    use std::process::{Command, Stdio};
    if let Ok(mut child) = Command::new("xdg-open").arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn() {
        std::thread::spawn(move || child.wait());
    }
}

async fn serve(hub: Arc<Hub>, port: u16, open: bool) -> Result<(), String> {
    let token = jobs::new_token().map_err(|e| e.to_string())?;
    let app = Arc::new(http::App { hub: hub.clone(), token: token.clone(), port });
    let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port))
        .await
        .map_err(|e| format!("could not listen on 127.0.0.1:{port}: {e}"))?;
    let url = format!("http://127.0.0.1:{port}/?token={token}");
    console::banner(&hub, port, &url).await;
    let link = link_file(port).filter(|file| leave_link(file, &url).is_ok());
    if open {
        open_page(&url);
    }
    let mut asked = Stop::new()?;
    hub.requeue_waiting();
    hub.spawn_worker();
    let watcher = tokio::spawn(console::watch(hub.clone(), url));
    let stop = {
        let hub = hub.clone();
        async move {
            asked.asked().await;
            term::log(&term::yellow("Stopping…"));
            hub.cancel_all();
            hub.downloads.stop();
            // Give a running stage a moment to shut its processes down.
            for _ in 0..150 {
                if hub.is_idle() && !hub.downloads.running() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            }
        }
    };
    let result = tokio::select! {
        result = axum::serve(listener, http::router(app)) => result.map_err(|e| e.to_string()),
        _ = stop => Ok(()),
    };
    // Let the last events (a stage cancelled by the stop) reach the screen.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    watcher.abort();
    if let Some(file) = link {
        let _ = std::fs::remove_file(file);
    }
    term::clear_status();
    term::print(&term::dim("Selenarie stopped."));
    result
}

async fn run(cli: Cli) -> Result<ExitCode, String> {
    let root = find_root(cli.root)?;
    // Not a reason to stop: jobs that need no models, and the page, work without.
    if let Err(why) = folders::refresh(&root) {
        eprintln!("{}", term::yellow(&format!("Model files were not looked for: {why}")));
    }
    // Listing needs no job queue, so it works while the server is running.
    if matches!(cli.command, Cmd::Stages | Cmd::Presets) {
        let manifests = manifest::load_all(&root)?;
        if matches!(cli.command, Cmd::Stages) {
            let list = models::load(&root)?;
            let shelf = models::Shelf::open(&root, &list);
            for m in &manifests {
                let found = m.check_installed(&shelf);
                let ready = m.program().exists() && found.iter().all(|f| f.ok() || !f.by_default);
                let mark = if ready { term::green("✓") } else { term::red("✗ not set up") };
                term::print(&format!("{} {} {}\n  {}", term::accent(&m.name), term::bold(&format!("— {}", m.title)), mark, term::dim(&m.description)));
                for f in &found {
                    let when = f.when.as_deref().map(|w| term::dim(&format!(" (when {w})"))).unwrap_or_default();
                    let state = if f.ok() { term::green("installed") } else { term::yellow(&format!("{} → {}", f.problem.as_deref().unwrap_or("missing"), f.setup.as_deref().unwrap_or("?"))) };
                    term::print(&format!("    {} {}{when}: {state}", term::magenta("model"), f.name));
                }
                for s in &m.settings {
                    let default = s.default.as_ref().map_or(String::new(), |d| format!(" (default {d})"));
                    term::print(&format!(
                        "    {} {}{}  {}",
                        term::cyan(&format!("{}.{}", m.name, s.key)),
                        term::dim(&format!("[{}]", s.kind)),
                        term::dim(&default),
                        s.label.as_deref().unwrap_or("")
                    ));
                }
            }
        } else {
            for p in manifest::load_presets(&root, &manifests)? {
                term::print(&format!("{} {}\n  {}", term::accent(&p.name), term::bold(&format!("— {}", p.title)), term::dim(&p.description)));
                for (stage, settings) in &p.settings {
                    for (key, value) in settings.as_object().into_iter().flatten() {
                        term::print(&format!("    {} = {value}", term::cyan(&format!("{stage}.{key}"))));
                    }
                }
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    if let Cmd::Models { action } = &cli.command {
        let list = models::load(&root)?;
        match action {
            Some(ModelsCmd::List) => models::print_list(&root, &list)?,
            Some(ModelsCmd::Folder { place }) => folders::show(&root, &list, place.as_deref())?,
            _ if !models::can_ask() => return Err("this asks questions that a person has to answer; run it in a terminal, or use Models in the page".into()),
            Some(ModelsCmd::Add { ids }) => models::add(&root, &list, ids)?,
            None => models::choose(&root, &list)?,
        }
        return Ok(ExitCode::SUCCESS);
    }
    if let Cmd::Serve { port, open: true } = cli.command
        && let Some(url) = running(port)
    {
        term::print(&format!("Selenarie is running already; its page opens in the browser: {url}"));
        open_page(&url);
        return Ok(ExitCode::SUCCESS);
    }
    let hub = Hub::open(root)?;
    match cli.command {
        Cmd::Stages | Cmd::Presets | Cmd::Models { .. } => Ok(ExitCode::SUCCESS),
        Cmd::Slim { job } => {
            let ids = match job {
                Some(id) => vec![id],
                None => hub.list().into_iter().map(|j| j.id).collect(),
            };
            let mut total = 0;
            for id in &ids {
                match hub.slim(id) {
                    Ok(freed) => total += freed,
                    Err(e) if ids.len() == 1 => return Err(e),
                    Err(_) => {}
                }
            }
            term::print(&format!("{} {}", term::green("Freed"), term::bytes(total)));
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Run { image, more, prompt, video, splat, place, name, preset, set, review } => {
            let base = match &preset {
                None => Map::new(),
                Some(name) => {
                    let found = hub.presets.iter().find(|p| &p.name == name);
                    found.ok_or_else(|| format!("no preset {name:?}; see `studio presets`"))?.settings.clone()
                }
            };
            let params = hub.validate_params(&overlay(&base, &parse_sets(&set, &hub.manifests)?))?;
            let prompt = match prompt {
                Some(_) if !hub.takes_prompts() => {
                    return Err("jobs cannot be started from a description: the concept stage is missing".into());
                }
                Some(text) => Some(jobs::clean_prompt(&text)?),
                None => None,
            };
            // A folder of photos gives its name; one of its photos would say little.
            let folder = place.first().filter(|p| p.is_dir()).and_then(|p| p.canonicalize().ok()).and_then(|p| Some(p.file_name()?.to_str()?.to_string()));
            let place = files_of_place(&place)?;
            if !place.is_empty() && !hub.takes_places() {
                return Err("the stage that makes places is missing".into());
            }
            let (id, dir) = hub.new_job_dir()?;
            let mut given = vec![(Upload::Image, image.clone()), (Upload::Splat, splat.clone()), (Upload::Video, video.clone())];
            given.extend((1..).zip(&more).map(|(n, path)| (Upload::View(n), Some(path.clone()))));
            given.extend(place.iter().map(|(kind, path)| (*kind, Some(path.clone()))));
            let mut uploads = Vec::new();
            for (kind, path) in given {
                if let Some(path) = path {
                    match hub.import_file(&dir, kind, &path) {
                        Ok(rel) => uploads.push((kind, rel)),
                        Err(e) => {
                            let _ = std::fs::remove_dir_all(&dir);
                            return Err(e);
                        }
                    }
                }
            }
            let name = name.or(folder).unwrap_or_else(|| match (&prompt, image.as_ref().or(splat.as_ref()).or(video.as_ref()).or(place.first().map(|(_, path)| path))) {
                (Some(text), _) => jobs::name_from_prompt(text),
                (None, Some(file)) => file.file_stem().and_then(|s| s.to_str()).unwrap_or("Untitled").to_string(),
                (None, None) => "Untitled".to_string(),
            });
            hub.register(&id, &name, params, &uploads, prompt.as_deref(), review);
            term::print(&format!("{} {} {}", term::accent("Job"), term::bold(&name), term::dim(&format!("({id})"))));
            follow(&hub, &id, || hub.enqueue(&id, None, false)).await
        }
        Cmd::Animate { job, words, video, voice, set } => {
            let current = hub.get(&job).ok_or_else(|| format!("no job {job:?}"))?;
            if !hub.takes_videos() {
                return Err("the stage that makes splats move is missing".into());
            }
            let mut drive = Map::new();
            match (words, video.map(|f| (Upload::Video, f)).or(voice.map(|f| (Upload::Voice, f)))) {
                (Some(text), _) => {
                    drive.insert("source".into(), "words".into());
                    drive.insert("words".into(), jobs::clean_prompt(&text)?.into());
                }
                (None, Some((kind, file))) => {
                    let (name, part) = hub.new_part(&job, kind)?;
                    let kept = hub.import_file(&part, kind, &file).and_then(|rel| hub.keep_added(&job, &name, &part.join(rel)));
                    let _ = std::fs::remove_dir_all(&part);
                    drive.insert("source".into(), kind.role().into());
                    drive.insert(kind.role().into(), kept?.into());
                }
                (None, None) => {}
            }
            if let Some(own) = current.stages.get("splat").and_then(|s| jobs::follows(&s.outputs)) && current.params.get("drive").is_none_or(|p| p.get("follow").is_none()) {
                drive.insert("follow".into(), own.into());
            }
            let sets = overlay(&Map::from_iter([("drive".to_string(), Value::Object(drive))]), &parse_sets(&set, &hub.manifests)?);
            let changes = with_changes(&current.params, &sets);
            follow(&hub, &job, || hub.rerun(&job, "drive", &changes)).await
        }
        Cmd::Rerun { job, from, set } => {
            let current = hub.get(&job).ok_or_else(|| format!("no job {job:?} (only jobs created by Selenarie can be run again)"))?;
            let changes = with_changes(&current.params, &parse_sets(&set, &hub.manifests)?);
            follow(&hub, &job, || hub.rerun(&job, &from, &changes)).await
        }
        Cmd::Continue { job, set } => {
            let current = hub.get(&job).ok_or_else(|| format!("no job {job:?}"))?;
            hub.change_params(&job, &with_changes(&current.params, &parse_sets(&set, &hub.manifests)?))?;
            follow(&hub, &job, || hub.resume(&job)).await
        }
        Cmd::Serve { port, open } => serve(hub, port, open).await.map(|_| ExitCode::SUCCESS),
    }
}

/// The whole settings of each stage that `--set` touches: the job's own, with the changes in them. A stage's settings are
/// replaced as a whole, so sending only the changes would put all its others back to their defaults.
fn with_changes(params: &Map<String, Value>, sets: &Value) -> Map<String, Value> {
    let mut whole = Map::new();
    for (stage, changes) in sets.as_object().into_iter().flatten() {
        let mut settings = params.get(stage).and_then(Value::as_object).cloned().unwrap_or_default();
        settings.extend(changes.as_object().cloned().unwrap_or_default());
        whole.insert(stage.clone(), Value::Object(settings));
    }
    whole
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    term::init(cli.color);
    match run(cli).await {
        Ok(code) => code,
        Err(e) => {
            term::clear_status();
            term::error(&e);
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rerun_keeps_the_other_settings() {
        let params = Map::from_iter([("retopo".to_string(), serde_json::json!({"enabled": true, "seed": 3})), ("rig".to_string(), serde_json::json!({"enabled": true}))]);
        let whole = with_changes(&params, &parse_sets(&["retopo.seed=4".into(), "export.size=1024".into()], &[]).unwrap());
        assert_eq!(Value::Object(whole), serde_json::json!({"retopo": {"enabled": true, "seed": 4}, "export": {"size": 1024}}));
    }

    #[test]
    fn what_can_be_given_together() {
        let ok = |args: &str| Cli::try_parse_from(args.split(' ')).is_ok();
        assert!(ok("studio run a.png") && ok("studio run --video a.mp4") && ok("studio run a.png --video a.mp4") && ok("studio run --splat a.ply --video a.mp4"));
        assert!(!ok("studio run") && !ok("studio run a.png --splat a.ply") && !ok("studio run --prompt a --video a.mp4") && !ok("studio run a.png --prompt a"));
        assert!(ok("studio animate x --words waves") && !ok("studio animate x") && !ok("studio animate x --words a --video b.mp4") && ok("studio animate x --voice a.wav"));
    }

    #[test]
    fn set_pairs() {
        let v = parse_sets(&["splat.gaussians=75000".into(), "splat.enhance=true".into(), "finish.image=input/a.png".into()], &[]).unwrap();
        assert_eq!(v["splat"]["gaussians"], 75000);
        assert_eq!(v["splat"]["enhance"], true);
        assert_eq!(v["finish"]["image"], "input/a.png");
        let placed = r#"{"skeleton":"ab","at":{"3":[0,1,2]}}"#;
        assert_eq!(parse_sets(&[format!("rig.joints={placed}")], &[]).unwrap()["rig"]["joints"], placed);
        assert!(parse_sets(&["nodot=1".into()], &[]).is_err());
        assert!(parse_sets(&["a.b".into()], &[]).is_err());
    }

    #[test]
    fn text_that_looks_like_a_number_stays_text() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let stages = manifest::load_all(&root).unwrap();
        let v = parse_sets(&["export.spz_version=4".into(), "render.background=1e5".into(), "render.fps=24".into(), "render.enabled=false".into()], &stages).unwrap();
        assert_eq!(v, serde_json::json!({"export": {"spz_version": "4"}, "render": {"background": "1e5", "fps": 24, "enabled": false}}));
    }

    #[test]
    fn the_link_to_the_page_is_for_its_owner_only() {
        use std::os::unix::fs::PermissionsExt;
        let file = std::env::temp_dir().join(format!("selenarie-link-{}", std::process::id()));
        std::fs::write(&file, "an old one, open to all").unwrap();
        leave_link(&file, "http://127.0.0.1:1/?token=a").unwrap();
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "http://127.0.0.1:1/?token=a");
        assert_eq!(std::fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
        let _ = std::fs::remove_file(file);
    }

    #[test]
    fn set_wins_over_preset() {
        let base = serde_json::json!({"splat": {"gaussians": 20000}, "render": {"size": 2048}});
        let over = parse_sets(&["splat.gaussians=50000".into(), "export.size=1024".into()], &[]).unwrap();
        let v = overlay(base.as_object().unwrap(), &over);
        assert_eq!(v["splat"]["gaussians"], 50000);
        assert_eq!(v["render"]["size"], 2048);
        assert_eq!(v["export"]["size"], 1024);
    }
}
