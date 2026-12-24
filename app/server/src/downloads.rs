//! Fetches the chosen models for the page: one step of `models::steps` after
//! the other, in the background. After each step it looks at the choice again,
//! so a model added or left out meanwhile is taken into account.

use std::collections::BTreeSet;
use std::process::Stdio;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde::Serialize;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::{mpsc, watch};

use crate::jobs::Hub;
use crate::models::{self, Step};

/// What the page shows of it.
#[derive(Debug, Clone, Default, Serialize)]
pub struct State {
    pub running: bool,
    /// The step at work.
    pub title: String,
    pub model: Option<String>,
    /// How far the file at work is, when its download says so.
    pub fraction: Option<f64>,
    /// The last thing it printed.
    pub line: String,
    /// It changes programs, so it waits until the running job is done.
    pub waiting: bool,
    pub done: usize,
    /// Steps still to do, with the one at work.
    pub left: usize,
    pub failed: Vec<Failure>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Failure {
    pub title: String,
    pub why: String,
}

pub struct Downloads {
    state: Mutex<State>,
    stop: watch::Sender<bool>,
}

impl Default for Downloads {
    fn default() -> Self {
        Downloads { state: Mutex::default(), stop: watch::channel(false).0 }
    }
}

impl Downloads {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn state(&self) -> State {
        self.lock().clone()
    }

    pub fn running(&self) -> bool {
        self.lock().running
    }

    pub fn stopping(&self) -> bool {
        self.running() && *self.stop.borrow()
    }

    /// What was fetched so far stays, and the next start goes on from there.
    pub fn stop(&self) {
        self.stop.send_replace(true);
    }
}

/// Fetch what is missing of the chosen models. Does nothing more when that is already going on.
pub fn start(hub: &Arc<Hub>) {
    {
        let mut state = hub.downloads.lock();
        if state.running {
            return;
        }
        *state = State { running: true, ..State::default() };
        hub.downloads.stop.send_replace(false);
    }
    let hub = hub.clone();
    tokio::spawn(async move {
        let _ = tokio::fs::create_dir_all(hub.root.join("models")).await;
        let mut log = tokio::fs::File::create(hub.root.join(LOG)).await.ok();
        let mut tried = BTreeSet::new();
        while let Some(step) = next(&hub, &mut tried) {
            let result = run(&hub, &step, &mut log).await;
            let mut state = hub.downloads.lock();
            match result {
                Ok(()) => state.done += 1,
                Err(_) if *hub.downloads.stop.borrow() => {}
                Err(why) => {
                    state.failed.push(Failure { title: step.title, why });
                    if step.model.is_none() {
                        // Nothing works without these programs.
                        *state = State { failed: std::mem::take(&mut state.failed), done: state.done, ..State::default() };
                        return;
                    }
                }
            }
        }
    });
}

/// Everything the scripts print, for when something goes wrong.
const LOG: &str = "models/setup.log";

/// The next step, or none, with which it stops running. Under one lock, so a choice saved just now is never missed:
/// it is on disk before `start` looks whether this is still running.
fn next(hub: &Hub, tried: &mut BTreeSet<String>) -> Option<Step> {
    let mut state = hub.downloads.lock();
    let mut steps = models::steps(&hub.root, &models::chosen(&hub.root, &hub.models));
    steps.retain(|s| !tried.contains(&s.title));
    if steps.is_empty() || *hub.downloads.stop.borrow() {
        *state = State { failed: std::mem::take(&mut state.failed), done: state.done, ..State::default() };
        return None;
    }
    let left = steps.len();
    let step = steps.swap_remove(0);
    tried.insert(step.title.clone());
    *state = State {
        running: true,
        title: step.title.clone(),
        model: step.model.clone(),
        left,
        done: state.done,
        failed: std::mem::take(&mut state.failed),
        ..State::default()
    };
    Some(step)
}

async fn run(hub: &Hub, step: &Step, log: &mut Option<tokio::fs::File>) -> Result<(), String> {
    let mut stop = hub.downloads.stop.subscribe();
    let _programs = if step.changes_programs {
        hub.downloads.lock().waiting = true;
        let held = tokio::select! {
            held = hub.programs.lock() => held,
            _ = stopped(&mut stop) => return Err("stopped".into()),
        };
        hub.downloads.lock().waiting = false;
        Some(held)
    } else {
        None
    };
    let mut child = Command::new(hub.root.join(step.program))
        .args(&step.args)
        .current_dir(&hub.root)
        // Hugging Face's progress bars, which it otherwise only draws in a terminal.
        .env("TQDM_POSITION", "-1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        // A group of its own, so that the scripts and downloads it starts stop with it.
        .process_group(0)
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("could not start {}: {e}", step.program))?;
    let group = child.id();
    let (lines, mut printed) = mpsc::channel(64);
    tokio::spawn(read(child.stdout.take().expect("stdout is piped"), false, lines.clone()));
    tokio::spawn(read(child.stderr.take().expect("stderr is piped"), true, lines));
    // The two pipes arrive in any order, so the reason for a failure is the last line on the one for errors, if any.
    let (mut last, mut last_error) = (String::new(), String::new());
    let exit = loop {
        tokio::select! {
            Some(line) = printed.recv() => {
                let ordinary = line.whole && !line.error;
                last = keep(line, log, &mut last_error).await;
                let mut state = hub.downloads.lock();
                // Two bars can take turns, one without a share; an ordinary line means that the file is done.
                state.fraction = percent(&last).or(if ordinary { None } else { state.fraction });
                state.line = last.clone();
            }
            exit = child.wait() => break exit,
            _ = stopped(&mut stop) => {
                signal(group, "-TERM").await;
                if tokio::time::timeout(Duration::from_secs(8), child.wait()).await.is_err() {
                    signal(group, "-KILL").await;
                    let _ = child.wait().await;
                }
                return Err("stopped".into());
            }
        }
    };
    // What it printed last may still be on its way.
    while let Ok(Some(line)) = tokio::time::timeout(Duration::from_millis(300), printed.recv()).await {
        last = keep(line, log, &mut last_error).await;
    }
    let last = if last_error.is_empty() { last } else { last_error };
    match exit {
        Ok(code) if !code.success() => Err(if last.is_empty() { format!("it stopped with {code}") } else { last }),
        Err(e) => Err(e.to_string()),
        Ok(_) if hub.models.iter().any(|m| Some(&m.id) == step.model.as_ref() && !m.installed(&hub.root)) => {
            Err("it was downloaded, but not every file is where it should be".into())
        }
        Ok(_) => Ok(()),
    }
}

struct Line {
    text: String,
    /// False for one state of a progress bar, which the next one overwrites.
    whole: bool,
    error: bool,
}

/// Write a line to the log, and give back what the page shows of it.
async fn keep(line: Line, log: &mut Option<tokio::fs::File>, last_error: &mut String) -> String {
    if line.whole && let Some(log) = log {
        let _ = log.write_all(format!("{}\n", line.text).as_bytes()).await;
    }
    let short: String = line.text.trim().chars().take(300).collect();
    if line.whole && line.error {
        last_error.clone_from(&short);
    }
    short
}

async fn stopped(stop: &mut watch::Receiver<bool>) {
    let _ = stop.wait_for(|s| *s).await;
}

/// Send on each line, and each state of a progress bar (which ends in a carriage return).
async fn read(mut pipe: impl AsyncRead + Unpin, error: bool, lines: mpsc::Sender<Line>) {
    let (mut chunk, mut line) = ([0u8; 4096], Vec::new());
    while let Ok(n @ 1..) = pipe.read(&mut chunk).await {
        for &byte in &chunk[..n] {
            if byte != b'\n' && byte != b'\r' {
                line.push(byte);
                continue;
            }
            let text = plain(&std::mem::take(&mut line));
            if !text.trim().is_empty() && lines.send(Line { text, whole: byte == b'\n', error }).await.is_err() {
                return;
            }
        }
    }
    if !line.is_empty() {
        let _ = lines.send(Line { text: plain(&line), whole: true, error }).await;
    }
}

/// Without the codes that move a terminal's cursor or colour its text (ESC [ … letter).
fn plain(line: &[u8]) -> String {
    let text = String::from_utf8_lossy(line);
    let mut parts = text.split("\u{1b}[");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        out.push_str(part.find(|c: char| c.is_ascii_alphabetic()).map_or("", |end| &part[end + 1..]));
    }
    out
}

/// The share done that a progress bar shows ("model.safetensors:  34%|███ | 1.2G/3.5G").
fn percent(line: &str) -> Option<f64> {
    let before = &line[..line.find("%|")?];
    let digits = before.rsplit(|c: char| !c.is_ascii_digit()).next()?;
    digits.parse::<f64>().ok().map(|p| (p / 100.0).clamp(0.0, 1.0))
}

async fn signal(group: Option<u32>, signal: &str) {
    if let Some(id) = group {
        let _ = Command::new("kill").args([signal, "--", &format!("-{id}")]).stderr(Stdio::null()).status().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn progress_bars_are_read() {
        assert_eq!(percent("model.safetensors:  34%|███▍      | 1.2G/3.5G [00:10<00:20]"), Some(0.34));
        assert_eq!(percent("100%|██████████| 7/7"), Some(1.0));
        assert_eq!(percent("installed 12 packages"), None);
        assert_eq!(plain("a:  34%|███\u{1b}[A".as_bytes()), "a:  34%|███");
        assert_eq!(plain(b"\x1b[1;32mdone\x1b[0m"), "done");
    }

    /// A project folder where "downloading" is a small script: `a` works, `bad` fails, `slow` never ends.
    fn hub(name: &str) -> Arc<Hub> {
        let root = std::env::temp_dir().join(format!("selenarie-downloads-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for dir in ["stages/one", "stages/.setup", "stages/comfy/.venv/bin", "stages/comfy/ComfyUI", "stages/tools/node_modules/.bin", "scripts", "here"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        std::fs::write(root.join("stages/comfy/ComfyUI/main.py"), "").unwrap();
        std::fs::write(root.join("scripts/setup-comfy.sh"), "x").unwrap();
        std::fs::write(root.join("stages/tools/node_modules/.bin/splat-transform"), "").unwrap();
        std::fs::write(root.join("scripts/setup-tools.sh"), "x").unwrap();
        std::fs::write(root.join("stages/.setup/setup-tools"), "x").unwrap();
        std::fs::write(root.join("scripts/setup-extra.sh"), "x").unwrap();
        std::fs::write(root.join("stages/.setup/setup-extra"), "x").unwrap();
        std::fs::write(root.join("stages/.setup/setup-comfy"), "x").unwrap();
        std::fs::write(root.join("stages/one/stage.toml"), "name = \"one\"\ncommand = [\"run.sh\"]\n").unwrap();
        let python = root.join("stages/comfy/.venv/bin/python");
        std::fs::write(&python, "#!/bin/sh\necho \"getting $2\"\n[ $2 = bad ] && { echo 'no such file' >&2; exit 1; }\n[ $2 = slow ] && { sleep 60 & echo $! > here/pid; wait; }\ntouch here/$2\n").unwrap();
        std::fs::set_permissions(&python, PermissionsExt::from_mode(0o755)).unwrap();
        let list: String = ["a", "bad", "b", "slow", "script"]
            .iter()
            .map(|id| format!("[[model]]\nid = {id:?}\ntitle = {id:?}\nuse = \"u\"\nsize_gb = 1\nlicence = \"MIT\"\nurl = \"u\"\nterms = \"open\"\nfiles = [\"here/{id}\"]\n{}", if *id == "script" { "run = [\"scripts/setup-extra.sh\"]\n" } else { "" }))
            .collect();
        std::fs::write(root.join("stages/models.toml"), list).unwrap();
        Hub::open(root).unwrap()
    }

    fn choose(hub: &Arc<Hub>, ids: &[&str]) {
        models::save_choice(&hub.root, &hub.models, &ids.iter().map(|s| s.to_string()).collect(), &BTreeSet::new()).unwrap();
        start(hub);
    }

    async fn until(hub: &Hub, what: impl Fn(&State) -> bool) -> State {
        for _ in 0..500 {
            let state = hub.downloads.state();
            if what(&state) {
                return state;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("waited too long: {:?}", hub.downloads.state());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn one_failure_does_not_stop_the_others() {
        let hub = hub("failure");
        choose(&hub, &["a", "bad", "b"]);
        let state = until(&hub, |s| !s.running).await;
        assert_eq!((state.done, state.failed.len()), (2, 1));
        assert_eq!((state.failed[0].title.as_str(), state.failed[0].why.as_str()), ("bad", "no such file"));
        assert!(hub.root.join("here/a").is_file() && hub.root.join("here/b").is_file() && !hub.root.join("here/slow").exists());
        let _ = std::fs::remove_dir_all(&hub.root);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_setup_script_waits_for_the_running_job_and_can_be_stopped_meanwhile() {
        let hub = hub("waiting");
        let job = hub.programs.lock().await;
        choose(&hub, &["script"]);
        until(&hub, |s| s.waiting).await;
        hub.downloads.stop();
        until(&hub, |s| !s.running).await;
        assert!(!hub.root.join("here/script").exists());
        choose(&hub, &["script", "a"]);
        until(&hub, |s| s.waiting).await;
        drop(job);
        until(&hub, |s| !s.running && s.done == 2).await;
        let _ = std::fs::remove_dir_all(&hub.root);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn stopping_ends_what_the_script_started_and_it_can_start_again() {
        let hub = hub("stop");
        choose(&hub, &["slow"]);
        until(&hub, |_| std::fs::read_to_string(hub.root.join("here/pid")).is_ok_and(|p| p.ends_with('\n'))).await;
        let pid = std::fs::read_to_string(hub.root.join("here/pid")).unwrap();
        // Added while it is busy.
        choose(&hub, &["slow", "a"]);
        hub.downloads.stop();
        let state = until(&hub, |s| !s.running).await;
        assert!(state.failed.is_empty(), "{state:?}");
        let gone = || std::fs::read_to_string(format!("/proc/{}/stat", pid.trim())).map_or(true, |s| s.contains(") Z"));
        for _ in 0..100 {
            if gone() { break }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(gone(), "the script's own child is still running");
        choose(&hub, &["a"]);
        until(&hub, |s| !s.running && s.done == 1).await;
        let _ = std::fs::remove_dir_all(&hub.root);
    }
}
