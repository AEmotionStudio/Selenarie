//! Stage manifests (`stages/<name>/stage.toml`) and validation of settings.

use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::models::{self, Shelf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Setting {
    pub key: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub choices: Option<Vec<Value>>,
    /// Choices that mean nothing without another setting of the stage: `{ "by hand" = "keys" }`.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub needs: std::collections::BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub help: Option<String>,
    /// The file of the user's this path setting takes: "image", "splat", "video" or "views" (see `Upload` in jobs.rs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    /// Set by the page in its own way, so the settings form leaves it out.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hidden: bool,
}

/// A stage the job can stop at for the user to look at its result.
///
/// With `setting`, the stage stops halfway: the setting is switched to `first`
/// for the part before the pause and to `rest` for the part after it. Without,
/// the job stops once the stage has finished and goes on with the next one.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pause {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setting: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rest: Option<Value>,
    /// Text for the "stop to check" box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// What to tell the user while the job waits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    /// Button that lets the job go on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accept: Option<String>,
    /// Button that runs the stage again with a new seed, when that makes sense.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<String>,
    /// `setting=value`: only with that there is something to look at; otherwise the job goes on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
}

impl Pause {
    /// True when a run of stage `m` with these settings has something to show.
    pub fn applies(&self, m: &Manifest, params: &Map<String, Value>) -> bool {
        self.when.as_deref().and_then(|w| w.split_once('=')).is_none_or(|(key, only)| {
            params.get(key).or_else(|| m.setting(key).and_then(|s| s.default.as_ref())).and_then(Value::as_str) == Some(only)
        })
    }

    /// The forced value for the part before (`true`) or after the pause.
    pub fn force(&self, before: bool) -> Option<(String, Value)> {
        let value = if before { &self.first } else { &self.rest };
        self.setting.clone().zip(value.clone())
    }
}

/// Something a stage needs on disk, such as a model's weights
/// (`[[requires]]` in `stage.toml`). Checked at start-up; see [`present`] for
/// how each entry of `files` is spelled.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Requirement {
    /// Filled in from the model's title when left out.
    #[serde(default)]
    pub name: String,
    /// Id of a model in `stages/models.toml`; its files are needed as well, and it must be chosen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub files: Vec<String>,
    /// How to get it: a setup script, or a note such as "downloaded by the first job".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup: Option<String>,
    /// `setting=value`, or several joined by ` + `: needed only when the stage's settings have those values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub when: Option<String>,
    /// Not needed when this setting (a file of the user's own) is filled in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unless: Option<String>,
    /// Needed only when this setting (text, such as a list of ready-made clips) is filled in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<String>,
}

impl Requirement {
    pub fn conditions(&self) -> impl Iterator<Item = (&str, &str)> {
        self.when.iter().flat_map(|w| w.split(" + ")).filter_map(|c| c.split_once('='))
    }

    /// The value `when` asks of setting `key`, if it names that one.
    pub fn when_value(&self, key: &str) -> Option<&str> {
        self.conditions().find(|(k, _)| *k == key).map(|(_, v)| v)
    }

    /// True when a run of stage `m` with these settings (defaults for the rest) needs this.
    pub fn applies(&self, m: &Manifest, params: &Map<String, Value>) -> bool {
        self.applies_whatever(None, m, params)
    }

    /// The same, but whatever the setting `open` has: that one is still to be chosen.
    pub fn applies_whatever(&self, open: Option<&str>, m: &Manifest, params: &Map<String, Value>) -> bool {
        let value = |key: &str| params.get(key).or_else(|| m.setting(key).and_then(|s| s.default.as_ref()));
        let filled = |key: Option<&str>| key.and_then(value).and_then(Value::as_str).is_some_and(|v| !v.trim().is_empty());
        !filled(self.unless.as_deref())
            && (self.with.is_none() || filled(self.with.as_deref()))
            && self.conditions().filter(|(key, _)| Some(*key) != open).all(|(key, wanted)| {
                value(key).is_some_and(|v| match v {
                    Value::String(text) => text == wanted,
                    other => *other.to_string() == *wanted,
                })
            })
    }
}

/// The result of checking one [`Requirement`].
#[derive(Debug, Clone)]
pub struct Installed {
    pub name: String,
    /// Why it cannot be used: not downloaded, or its licence not accepted.
    pub problem: Option<String>,
    pub setup: Option<String>,
    /// Needed with the stage's default settings (the stage is on by default,
    /// and `when` matches the default). Otherwise it is an option.
    pub by_default: bool,
    /// Needed whenever the stage runs with its default settings, on or off
    /// by default (`when` is unset or matches the default).
    pub when_on: bool,
    pub when: Option<String>,
}

impl Installed {
    pub fn ok(&self) -> bool {
        self.problem.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub name: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub order: i64,
    /// The kinds of job this stage is part of; none named means every kind.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kinds: Vec<String>,
    pub command: Vec<String>,
    /// The setting that switches the stage on; it is off when that is false or "off". Left out: `enabled`, if it has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch: Option<String>,
    /// `stage.setting`: it has no switch of its own and runs when that one, off by default, is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub with: Option<String>,
    /// Memory it may use, in GB, when that is not the usual limit of scripts/capped.sh.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_gb: Option<u32>,
    #[serde(default)]
    pub inputs: Vec<Input>,
    /// The result depends on nothing but the settings and the `inputs`: a rerun from an earlier stage keeps it when those
    /// are the same as before.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reuse: bool,
    #[serde(default)]
    pub outputs: Vec<Value>,
    #[serde(default)]
    pub settings: Vec<Setting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pause: Option<Pause>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<Requirement>,
    /// Folder the manifest was read from. Not part of the file or the API.
    #[serde(skip)]
    pub dir: PathBuf,
}

/// A file a stage reads: an output of an earlier stage, or a setting that names a file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Input {
    #[serde(default)]
    pub from: Option<String>,
    #[serde(default)]
    pub output: Option<String>,
    /// The stage cannot run without it, so a rerun is refused while it has not been made yet.
    #[serde(default)]
    pub required: bool,
    #[serde(flatten)]
    pub rest: Map<String, Value>,
}

/// A named set of setting changes (`stages/presets.toml`), offered in the UI
/// and as `studio run --preset <name>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    pub title: String,
    #[serde(default)]
    pub description: String,
    /// `{stage: {key: value}}`, same shape as a job's settings.
    #[serde(default)]
    pub settings: Map<String, Value>,
}

#[derive(Deserialize)]
struct PresetFile {
    #[serde(default)]
    preset: Vec<Preset>,
}

/// Parse presets and check every value against the stage manifests, so a
/// preset that has fallen out of step with a stage is caught at start-up.
pub fn parse_presets(text: &str, manifests: &[Manifest]) -> Result<Vec<Preset>, String> {
    let file: PresetFile = toml::from_str(text).map_err(|e| e.to_string())?;
    for (i, preset) in file.preset.iter().enumerate() {
        let fail = |why: String| format!("preset {:?}: {why}", preset.name);
        if !is_safe_name(&preset.name) {
            return Err(fail("name must be lowercase letters, digits, - or _".into()));
        }
        if file.preset[..i].iter().any(|p| p.name == preset.name) {
            return Err(fail("defined twice".into()));
        }
        for (stage, settings) in &preset.settings {
            let m = manifests.iter().find(|m| &m.name == stage).ok_or_else(|| fail(format!("unknown stage {stage:?}")))?;
            let settings = settings.as_object().ok_or_else(|| fail(format!("{stage} must be a table")))?;
            if let Some(key) = settings.keys().find(|k| m.setting(k).is_some_and(|s| s.kind == "path")) {
                return Err(fail(format!("{stage}.{key} is a file of one job and cannot be preset")));
            }
            m.validate(settings).map_err(fail)?;
        }
    }
    Ok(file.preset)
}

pub fn load_presets(root: &Path, manifests: &[Manifest]) -> Result<Vec<Preset>, String> {
    let path = root.join("stages").join("presets.toml");
    match std::fs::read_to_string(&path) {
        Ok(text) => parse_presets(&text, manifests).map_err(|e| format!("{}: {e}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// True when `path` is relative and never leaves the folder it is joined to.
pub fn is_safe_relative(path: &Path) -> bool {
    let mut parts = 0;
    for c in path.components() {
        match c {
            Component::Normal(_) => parts += 1,
            Component::CurDir => {}
            _ => return false,
        }
    }
    parts > 0
}

pub fn is_safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 40
        && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

impl Manifest {
    /// True when the stage is part of jobs of this kind.
    pub fn serves(&self, kind: &str) -> bool {
        self.kinds.is_empty() || self.kinds.iter().any(|k| k == kind)
    }

    pub fn parse(text: &str, dir: &Path) -> Result<Manifest, String> {
        let mut m: Manifest = toml::from_str(text).map_err(|e| e.to_string())?;
        if !is_safe_name(&m.name) {
            return Err(format!("stage name {:?} must be lowercase letters, digits, - or _", m.name));
        }
        if dir.file_name().and_then(|n| n.to_str()) != Some(m.name.as_str()) {
            return Err(format!("stage name {:?} does not match its folder", m.name));
        }
        match m.command.first() {
            Some(program) if is_safe_relative(Path::new(program)) => {}
            _ => return Err("command must start with a program path inside the stage folder".into()),
        }
        if let Some(pause) = &m.pause {
            match (&pause.setting, &pause.first, &pause.rest) {
                (None, None, None) => {}
                (Some(key), Some(_), Some(_)) if m.settings.iter().any(|s| &s.key == key) => {}
                (Some(key), Some(_), Some(_)) => return Err(format!("pause refers to an unknown setting {key:?}")),
                _ => return Err("pause needs setting, first and rest together, or none of them".into()),
            }
        }
        if let Some(when) = m.pause.as_ref().and_then(|p| p.when.as_deref())
            && !when.split_once('=').is_some_and(|(key, _)| m.setting(key).is_some()) {
                return Err("pause: when must be setting=value with a known setting".into());
            }
        if m.reuse && m.pause.is_some() {
            return Err("a stage with a pause cannot have reuse: nothing would be left to wait for".into());
        }
        if m.switch.as_ref().is_some_and(|key| m.setting(key).is_none()) {
            return Err("switch must name a setting of the stage".into());
        }
        for s in &m.settings {
            if let Some(other) = s.needs.values().find(|other| m.setting(other).is_none()) {
                return Err(format!("setting {:?} needs an unknown setting {other:?}", s.key));
            }
        }
        for r in &m.requires {
            let what = r.model.as_deref().unwrap_or(&r.name);
            if what.is_empty() {
                return Err("requires needs a name or a model".into());
            }
            let known = |key: &str| m.settings.iter().any(|s| s.key == key);
            if r.when.iter().flat_map(|w| w.split(" + ")).any(|c| !c.split_once('=').is_some_and(|(key, _)| known(key))) {
                return Err(format!("requires {what:?}: when must be setting=value with a known setting"));
            }
            if r.unless.as_deref().is_some_and(|key| !known(key)) {
                return Err(format!("requires {what:?}: unless must name a known setting"));
            }
            if r.with.as_deref().is_some_and(|key| !known(key)) {
                return Err(format!("requires {what:?}: with must name a known setting"));
            }
        }
        m.dir = dir.to_path_buf();
        Ok(m)
    }

    /// True when the stage runs unless switched off.
    pub fn on_by_default(&self) -> bool {
        self.is_on(&Map::new())
    }

    /// True when the stage has something to do in a job with these settings, keyed by stage.
    pub fn is_on(&self, params: &Map<String, Value>) -> bool {
        let key = self.switch.as_deref().unwrap_or("enabled");
        let on = |stage: &str, key: &str, default: Option<&Value>| {
            let value = params.get(stage).and_then(|p| p.get(key)).or(default);
            value.is_none_or(|v| !is_off(v))
        };
        match &self.with {
            Some(with) => with.split(" | ").filter_map(|w| w.split_once('.')).any(|(stage, key)| on(stage, key, Some(&Value::Bool(false)))),
            None => on(&self.name, key, self.setting(key).and_then(|s| s.default.as_ref())),
        }
    }

    /// The program the stage runs, usually its Python environment.
    pub fn program(&self) -> PathBuf {
        self.dir.join(&self.command[0])
    }

    /// Check every `[[requires]]` entry against the disk and the accepted licences.
    pub fn check_installed(&self, shelf: &Shelf) -> Vec<Installed> {
        let on = self.on_by_default();
        // With "auto", the model that would be used is the one needed; without any, the first is.
        let defaults = shelf.resolve_auto(self);
        self.requires
            .iter()
            .map(|r| {
                let matches_default = r.applies(self, &defaults);
                Installed {
                    name: r.name.clone(),
                    problem: shelf.problem(r),
                    setup: if r.model.is_some() { Some("Models in the page".into()) } else { r.setup.clone() },
                    by_default: on && matches_default,
                    when_on: matches_default,
                    when: r.when.clone(),
                }
            })
            .collect()
    }

    /// True when `key` names an output marked `bulky`: large, and rebuilt by
    /// running the stage again. Numbered variants (`key_2`) count as well.
    pub fn is_bulky(&self, key: &str) -> bool {
        self.outputs.iter().any(|o| {
            let name = o.get("key").and_then(Value::as_str).unwrap_or("");
            let numbered = key.strip_prefix(name).and_then(|rest| rest.strip_prefix('_')).is_some_and(|n| n.parse::<u32>().is_ok());
            o.get("bulky").and_then(Value::as_bool) == Some(true) && !name.is_empty() && (key == name || numbered)
        })
    }

    /// The files of the outputs marked `bulky`, as the stage names them.
    pub fn bulky_files(&self) -> impl Iterator<Item = &str> {
        let bulky = self.outputs.iter().filter(|o| o.get("bulky").and_then(Value::as_bool) == Some(true));
        bulky.filter_map(|o| o.get("file").and_then(Value::as_str)).filter(|f| is_safe_relative(Path::new(f)))
    }

    pub fn setting(&self, key: &str) -> Option<&Setting> {
        self.settings.iter().find(|s| s.key == key)
    }

    /// Check settings supplied by a user. Returns them unchanged (nulls dropped);
    /// defaults are filled in by the stage itself.
    pub fn validate(&self, given: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let mut out = Map::new();
        for (key, value) in given {
            let spec = self
                .setting(key)
                .ok_or_else(|| format!("{}: unknown setting {key:?}", self.name))?;
            if value.is_null() {
                continue;
            }
            let bad = |why: &str| format!("{}: setting {key} {why}", self.name);
            match spec.kind.as_str() {
                "int" => {
                    if !(value.is_i64() || value.is_u64()) {
                        return Err(bad("must be a whole number"));
                    }
                }
                "float" => {
                    if !value.is_number() {
                        return Err(bad("must be a number"));
                    }
                }
                "bool" => {
                    if !value.is_boolean() {
                        return Err(bad("must be true or false"));
                    }
                }
                "path" => match value.as_str() {
                    Some(p) if is_safe_relative(Path::new(p)) => {}
                    _ => return Err(bad("must be a path inside the job folder")),
                },
                "colour" => match value.as_str().map(str::trim) {
                    Some(c) if is_colour(c) => {}
                    _ => return Err(bad("must be a colour such as #101014, or the word transparent")),
                },
                _ => {
                    if !value.is_string() {
                        return Err(bad("must be text"));
                    }
                }
            }
            if let Some(n) = value.as_f64()
                && (spec.min.is_some_and(|lo| n < lo) || spec.max.is_some_and(|hi| n > hi)) {
                    return Err(bad(&format!(
                        "must be between {} and {}",
                        spec.min.map_or("-∞".into(), |v| v.to_string()),
                        spec.max.map_or("∞".into(), |v| v.to_string())
                    )));
                }
            if let Some(choices) = &spec.choices {
                let hit = choices.iter().any(|c| match (c.as_f64(), value.as_f64()) {
                    (Some(a), Some(b)) => a == b,
                    _ => c == value,
                });
                if !hit {
                    return Err(bad("is not one of the allowed choices"));
                }
            }
            if let Some(other) = value.as_str().and_then(|v| spec.needs.get(v))
                && given.get(other).and_then(Value::as_str).is_none_or(|v| v.trim().is_empty())
            {
                let label = self.setting(other).and_then(|s| s.label.as_deref()).unwrap_or(other);
                return Err(bad(&format!("cannot be {value} without \"{label}\"")));
            }
            out.insert(key.clone(), value.clone());
        }
        Ok(out)
    }
}

/// The same as `colour` in stages/render/run.py takes.
fn is_colour(text: &str) -> bool {
    let digits = text.strip_prefix('#').unwrap_or(text);
    text.is_empty() || text.eq_ignore_ascii_case("transparent") || matches!(digits.len(), 3 | 6) && digits.bytes().all(|b| b.is_ascii_hexdigit())
}

/// True when one `files` entry of a requirement is on disk. Forms:
///
/// - `models/x.pt`: a file or folder, relative to the project folder; it may
///   start with `${VAR:-default}`, read from the environment.
/// - `comfy:kind/name`: a file named `name` anywhere in one of the folders for
///   that kind of model: the project's own, or one of others listed in
///   `models/folders.txt`. The stages search the same way (stages/modelfiles.py).
/// - `hf:org/name`, `hf:org/name/path/file`: a downloaded Hugging Face
///   repository, or one file of it, in the project's cache (or `HF_HUB_CACHE`).
/// - `a | b + c`: `a`, or both `b` and `c`.
pub fn present(root: &Path, spec: &str) -> bool {
    spec.split(" | ").any(|alternative| alternative.split(" + ").all(|item| present_one(root, item.trim())))
}

fn present_one(root: &Path, item: &str) -> bool {
    if item.starts_with("comfy:") {
        let Some((kind, name)) = shared_file(item) else { return false };
        return model_folders(root, kind).iter().any(|folder| find_file(folder, name, DEPTH));
    }
    if let Some(spec) = item.strip_prefix("hf:") {
        let mut parts = spec.splitn(3, '/');
        let repo = [parts.next().unwrap_or(""), parts.next().unwrap_or("")].join("/");
        let file = parts.next();
        let hub = std::env::var_os("HF_HUB_CACHE").map_or_else(|| root.join("models/hf/hub"), PathBuf::from);
        let snapshots = hub.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
        return std::fs::read_dir(snapshots)
            .is_ok_and(|entries| entries.flatten().any(|e| file.is_none_or(|f| e.path().join(f).exists())));
    }
    let path = expand_env(item);
    let path = Path::new(&path);
    if path.is_absolute() { path.exists() } else { root.join(path).exists() }
}

/// Expand a leading `${VAR:-default}`.
fn expand_env(item: &str) -> String {
    let Some(rest) = item.strip_prefix("${") else { return item.to_string() };
    let Some((inner, after)) = rest.split_once('}') else { return item.to_string() };
    let (var, default) = inner.split_once(":-").unwrap_or((inner, ""));
    let value = std::env::var(var).ok().filter(|v| !v.is_empty()).unwrap_or_else(|| default.to_string());
    format!("{value}{after}")
}

/// The kind and the name of a `comfy:` item.
fn shared_file(item: &str) -> Option<(&str, &str)> {
    item.trim().strip_prefix("comfy:")?.rsplit_once('/')
}

/// Every `comfy:` item of a `files` entry.
pub fn shared_files(spec: &str) -> impl Iterator<Item = (&str, &str)> {
    spec.split(" | ").flat_map(|alternative| alternative.split(" + ")).filter_map(shared_file)
}

/// Where a kind of model is searched for: the project's own folder, then those that folders.rs wrote down.
fn model_folders(root: &Path, kind: &str) -> Vec<PathBuf> {
    let list = std::fs::read_to_string(root.join("models/folders.txt")).unwrap_or_default();
    let others = list.lines().filter_map(|line| line.strip_prefix(kind)?.strip_prefix(": ")).map(PathBuf::from);
    std::iter::once(root.join("models/comfy").join(kind)).chain(others).collect()
}

/// How many folders below the one of its kind a file may be.
pub const DEPTH: u32 = 4;

pub fn find_file(dir: &Path, name: &str, depth: u32) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else { return false };
    entries.flatten().any(|e| {
        let path = e.path();
        if e.file_name().to_str() == Some(name) && path.is_file() {
            return true;
        }
        depth > 0 && path.is_dir() && find_file(&path, name, depth - 1)
    })
}

/// Read every `stages/*/stage.toml`, in running order.
pub fn load_all(root: &Path) -> Result<Vec<Manifest>, String> {
    let stages = root.join("stages");
    let mut found = Vec::new();
    let entries = std::fs::read_dir(&stages).map_err(|e| format!("{}: {e}", stages.display()))?;
    for entry in entries.flatten() {
        let dir = entry.path();
        let file = dir.join("stage.toml");
        if !file.is_file() {
            continue;
        }
        let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        found.push(Manifest::parse(&text, &dir).map_err(|e| format!("{}: {e}", file.display()))?);
    }
    if found.is_empty() {
        return Err(format!("no stages found under {}", stages.display()));
    }
    let models = models::load(root)?;
    for r in found.iter_mut().flat_map(|m| m.requires.iter_mut()) {
        if let Some(id) = &r.model {
            let model = models.iter().find(|m| &m.id == id).ok_or_else(|| format!("a stage asks for model {id:?}, which is not in stages/models.toml"))?;
            if r.name.is_empty() {
                r.name = model.title.clone();
            }
        }
    }
    found.sort_by(|a, b| a.order.cmp(&b.order).then_with(|| a.name.cmp(&b.name)));
    for (i, m) in found.iter().enumerate() {
        let off = |s: &Manifest, key: &str| s.setting(key).and_then(|s| s.default.as_ref()).is_some_and(is_off);
        let leads = |with: &str| with.split_once('.').is_some_and(|(stage, key)| found[..i].iter().any(|s| s.name == stage && off(s, key)));
        if m.with.as_deref().is_some_and(|w| !w.split(" | ").all(leads)) {
            return Err(format!("{}: with must be stage.setting, a setting of an earlier stage that is off by default, or several joined by \" | \"", m.name));
        }
    }
    Ok(found)
}

fn is_off(value: &Value) -> bool {
    *value == Value::Bool(false) || value.as_str() == Some("off")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const SAMPLE: &str = r#"
name = "demo"
order = 2
command = [".venv/bin/python", "run.py"]
[[settings]]
key = "faces"
type = "int"
default = 300000
min = 5000
max = 2000000
[[settings]]
key = "resolution"
type = "int"
choices = [512, 1024]
[[settings]]
key = "mesh"
type = "path"
[[settings]]
key = "on"
type = "bool"
"#;

    fn demo() -> Manifest {
        Manifest::parse(SAMPLE, Path::new("/x/stages/demo")).unwrap()
    }

    #[test]
    fn presets_are_checked_against_the_stages() {
        let stages = [demo()];
        let good = "[[preset]]\nname = \"light\"\ntitle = \"Light\"\n[preset.settings.demo]\nfaces = 20000\non = true\n";
        let presets = parse_presets(good, &stages).unwrap();
        assert_eq!(presets[0].settings["demo"]["faces"], 20000);
        let bad = |body: &str| parse_presets(&format!("[[preset]]\nname = \"p\"\ntitle = \"P\"\n{body}"), &stages).is_err();
        assert!(bad("[preset.settings.demo]\nfaces = 1\n"), "below the minimum");
        assert!(bad("[preset.settings.demo]\nnope = 1\n"), "unknown setting");
        assert!(bad("[preset.settings.other]\nfaces = 20000\n"), "unknown stage");
        assert!(bad("[preset.settings.demo]\nmesh = \"a.glb\"\n"), "paths belong to one job");
        assert!(parse_presets(&format!("{good}{good}"), &stages).is_err(), "same name twice");
        assert!(parse_presets("", &stages).unwrap().is_empty());
    }

    #[test]
    fn pauses_and_bulky_outputs() {
        let with = |extra: &str| Manifest::parse(&format!("{SAMPLE}{extra}"), Path::new("/x/stages/demo"));
        let halfway = with("[pause]\nsetting = \"resolution\"\nfirst = 512\nrest = 1024\n").unwrap();
        assert_eq!(halfway.pause.as_ref().unwrap().force(true), Some(("resolution".into(), json!(512))));
        assert_eq!(halfway.pause.as_ref().unwrap().force(false), Some(("resolution".into(), json!(1024))));
        let after = with("[pause]\nlabel = \"Check\"\n").unwrap();
        assert_eq!(after.pause.unwrap().force(true), None);
        assert!(with("[pause]\nsetting = \"nope\"\nfirst = 1\nrest = 2\n").is_err());
        assert!(with("[pause]\nsetting = \"resolution\"\nfirst = 512\n").is_err(), "half a pause");

        let m = with("[[outputs]]\nkey = \"mesh\"\nbulky = true\n[[outputs]]\nkey = \"small\"\n").unwrap();
        assert!(m.is_bulky("mesh") && m.is_bulky("mesh_2"));
        assert!(!m.is_bulky("small") && !m.is_bulky("mesh_x") && !m.is_bulky("meshes") && !m.is_bulky("other"));
    }

    #[test]
    fn switches() {
        let with = |top: &str, rest: &str| Manifest::parse(&format!("{top}\n{SAMPLE}{rest}"), Path::new("/x/stages/demo"));
        let own = "[[settings]]\nkey = \"source\"\ntype = \"string\"\ndefault = \"off\"\n";
        let drive = with("switch = \"source\"", own).unwrap();
        let on = |m: &Manifest, v: Value| m.is_on(v.as_object().unwrap());
        assert!(!drive.on_by_default() && on(&drive, json!({"demo": {"source": "words"}})) && !on(&drive, json!({"demo": {"source": "off"}})));
        let follower = with("with = \"drive.source\"", "").unwrap();
        assert!(!follower.on_by_default() && on(&follower, json!({"drive": {"source": "video"}})) && !on(&follower, json!({"drive": {"source": "off"}})));
        let either = with("with = \"drive.source | place.moving\"", "").unwrap();
        assert!(!either.on_by_default() && on(&either, json!({"drive": {"source": "video"}})) && on(&either, json!({"drive": {"source": "off"}, "place": {"moving": true}})));
        assert!(!on(&either, json!({"place": {"moving": false}})));
        assert!(demo().on_by_default());
        assert!(with("switch = \"nope\"", "").is_err());
        assert!(with("reuse = true", "[pause]\n").is_err());
    }

    fn check(v: Value) -> Result<Map<String, Value>, String> {
        demo().validate(v.as_object().unwrap())
    }

    #[test]
    fn accepts_good_settings_and_drops_nulls() {
        let out = check(json!({"faces": 100000, "resolution": 1024, "mesh": "input/a.glb", "on": true, "extra": null}));
        assert!(out.is_err(), "unknown key must be refused even when null");
        let out = check(json!({"faces": 100000, "resolution": 1024, "mesh": "input/a.glb", "on": null})).unwrap();
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn refuses_bad_settings() {
        assert!(check(json!({"faces": 10})).is_err());
        assert!(check(json!({"faces": 1.5})).is_err());
        assert!(check(json!({"faces": "many"})).is_err());
        assert!(check(json!({"resolution": 768})).is_err());
        assert!(check(json!({"on": 1})).is_err());
        assert!(check(json!({"mesh": "../other/a.glb"})).is_err());
        assert!(check(json!({"mesh": "/etc/passwd"})).is_err());
        assert!(check(json!({"mesh": ""})).is_err());
    }

    #[test]
    fn colours() {
        for good in ["#101014", "fff", "#ABCdef", "Transparent", ""] {
            assert!(is_colour(good), "{good}");
        }
        for bad in ["purple", "#12", "#1234567", "#ggg", "##fff", "é12"] {
            assert!(!is_colour(bad), "{bad}");
        }
        let toml = SAMPLE.replacen("type = \"bool\"", "type = \"colour\"", 1);
        let m = Manifest::parse(&toml, Path::new("/x/stages/demo")).unwrap();
        let key = &m.settings.iter().find(|s| s.kind == "colour").unwrap().key;
        assert!(m.validate(json!({key: "purple"}).as_object().unwrap()).unwrap_err().contains("must be a colour"));
        assert!(m.validate(json!({key: "#fff"}).as_object().unwrap()).is_ok());
    }

    #[test]
    fn choices_that_need_another_setting() {
        let more = "[[settings]]\nkey = \"move\"\ntype = \"string\"\nchoices = [\"round\", \"by hand\"]\nneeds = { \"by hand\" = \"keys\" }\n[[settings]]\nkey = \"keys\"\ntype = \"string\"\nlabel = \"Saved positions\"\n";
        let m = Manifest::parse(&format!("{SAMPLE}\n{more}"), Path::new("/x/stages/demo")).unwrap();
        let check = |v: Value| m.validate(v.as_object().unwrap());
        assert!(check(json!({"move": "round"})).is_ok() && check(json!({"move": "by hand", "keys": "[1]"})).is_ok());
        for v in [json!({"move": "by hand"}), json!({"move": "by hand", "keys": " "})] {
            assert!(check(v).unwrap_err().contains("Saved positions"));
        }
        assert!(Manifest::parse(&format!("{SAMPLE}\n{}", more.replace("= \"keys\" }", "= \"nope\" }")), Path::new("/x/stages/demo")).is_err());
    }

    #[test]
    fn refuses_bad_manifests() {
        assert!(Manifest::parse(SAMPLE, Path::new("/x/stages/other")).is_err());
        let abs = SAMPLE.replace(".venv/bin/python", "/usr/bin/python");
        assert!(Manifest::parse(&abs, Path::new("/x/stages/demo")).is_err());
        let up = SAMPLE.replace(".venv/bin/python", "../x/python");
        assert!(Manifest::parse(&up, Path::new("/x/stages/demo")).is_err());
    }

    #[test]
    fn requirements() {
        let dir = std::env::temp_dir().join(format!("studio-req-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("models/comfy/loras/sub")).unwrap();
        std::fs::create_dir_all(dir.join("models/hf/hub/models--org--name/snapshots/abc")).unwrap();
        std::fs::write(dir.join("models/comfy/loras/sub/a.safetensors"), b"").unwrap();
        std::fs::write(dir.join("here.txt"), b"").unwrap();
        assert!(present(&dir, "here.txt"));
        assert!(!present(&dir, "gone.txt"));
        assert!(present(&dir, "comfy:loras/a.safetensors"), "found in a subfolder");
        assert!(!present(&dir, "comfy:vae/a.safetensors"));
        std::fs::create_dir_all(dir.join("theirs/unet")).unwrap();
        std::fs::write(dir.join("theirs/unet/b.safetensors"), b"").unwrap();
        assert!(!present(&dir, "comfy:diffusion_models/b.safetensors"));
        std::fs::write(dir.join("models/folders.txt"), format!("# a note\ndiffusion_models: {}/theirs/unet\n", dir.display())).unwrap();
        assert!(present(&dir, "comfy:diffusion_models/b.safetensors"), "in the folder of another ComfyUI");
        assert!(present(&dir, "comfy:loras/a.safetensors") && !present(&dir, "comfy:vae/b.safetensors"));
        std::fs::write(dir.join("models/hf/hub/models--org--name/snapshots/abc/w.bin"), b"").unwrap();
        assert!(present(&dir, "hf:org/name/w.bin") && !present(&dir, "hf:org/name/x/w.bin"));
        assert!(present(&dir, "hf:org/name") && !present(&dir, "hf:org/other"));
        assert!(present(&dir, "gone.txt | here.txt + comfy:loras/a.safetensors"));
        assert!(!present(&dir, "gone.txt | here.txt + gone.txt"));
        assert!(present(&dir, "${STUDIO_TEST_UNSET_VAR:-here}.txt"));

        let m = Manifest::parse(
            &format!("{SAMPLE}[[requires]]\nname = \"A\"\nfiles = [\"here.txt\"]\n[[requires]]\nname = \"B\"\nwhen = \"resolution=512\"\nfiles = [\"gone.txt\"]\n[[requires]]\nname = \"C\"\nwhen = \"faces=300000\"\nfiles = []\n"),
            Path::new("/x/stages/demo"),
        )
        .unwrap();
        let found = m.check_installed(&Shelf::open(&dir, &[]));
        assert!(found[0].ok() && found[0].by_default);
        assert!(!found[1].ok() && !found[1].by_default, "resolution has no default, so 512 is an option");
        assert!(found[2].by_default, "numbers compare by their text");
        let two = Manifest::parse(
            &format!("{SAMPLE}[[requires]]\nname = \"A\"\nwhen = \"faces=300000 + resolution=1024\"\nunless = \"mesh\"\n"),
            Path::new("/x/stages/demo"),
        )
        .unwrap();
        let applies = |v: Value| two.requires[0].applies(&two, v.as_object().unwrap());
        assert!(applies(json!({"resolution": 1024})) && !applies(json!({})) && !applies(json!({"resolution": 1024, "faces": 5000})));
        assert!(!applies(json!({"resolution": 1024, "mesh": "input/a.glb"})));
        let three = Manifest::parse(&format!("{SAMPLE}[[requires]]\nname = \"A\"\nwith = \"mesh\"\n"), Path::new("/x/stages/demo")).unwrap();
        let applies = |v: Value| three.requires[0].applies(&three, v.as_object().unwrap());
        assert!(applies(json!({"mesh": "input/a.glb"})) && !applies(json!({"mesh": " "})) && !applies(json!({})));
        let bad = format!("{SAMPLE}[[requires]]\nname = \"A\"\nwhen = \"nope=1\"\n");
        assert!(Manifest::parse(&bad, Path::new("/x/stages/demo")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn safe_paths() {
        assert!(is_safe_relative(Path::new("a/b.glb")));
        assert!(is_safe_relative(Path::new("./a")));
        assert!(!is_safe_relative(Path::new("a/../../b")));
        assert!(!is_safe_relative(Path::new("/a")));
        assert!(!is_safe_relative(Path::new("")));
        assert!(is_safe_name("geo-1_a"));
        assert!(!is_safe_name("Geo"));
        assert!(!is_safe_name("a/b"));
    }
}
