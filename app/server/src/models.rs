//! The models Selenarie can use (`stages/models.toml`), which of them the user
//! chose, and which non-commercial licences they accepted (both in
//! `models/accepted.json`). Models that may be used commercially are only
//! chosen; a non-commercial one is not downloaded before its licence has been
//! accepted. The page asks through `overview` and `save_choice`, the terminal through `choose`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, IsTerminal, Write};
use std::path::Path;
use std::process::Command;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::manifest::{present, Manifest, Requirement};
use crate::{folders, sysinfo, term};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Terms {
    /// May be used commercially.
    Open,
    /// May be used commercially within limits.
    Conditions,
    /// Not for commercial use.
    NonCommercial,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Model {
    pub id: String,
    pub title: String,
    #[serde(rename = "use")]
    pub purpose: String,
    /// The part of the pipeline it is for.
    #[serde(default)]
    pub step: String,
    /// A job needs at least one model of each group.
    #[serde(default)]
    pub group: Option<String>,
    pub size_gb: f64,
    pub licence: String,
    pub url: String,
    pub terms: Terms,
    /// For a non-commercial model: what does the same job commercially.
    #[serde(default)]
    pub instead: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    #[serde(default)]
    pub sets: Vec<String>,
    #[serde(default)]
    pub needs: Vec<String>,
    #[serde(default)]
    pub files: Vec<String>,
    /// Setup scripts that fetch or install it.
    #[serde(default, skip_serializing)]
    pub run: Vec<String>,
    /// The Python environment only this model needs, and its size in GB.
    #[serde(default, skip_serializing)]
    pub env: Option<String>,
    #[serde(default, skip_serializing)]
    pub env_gb: f64,
    /// Disk space it takes while it is set up, where that is more than `size_gb`.
    #[serde(default)]
    pub peak_gb: Option<f64>,
    /// The newest generation of graphics cards its programs know; none when they know all.
    #[serde(default, skip_serializing)]
    pub newest_card: Option<f32>,
}

impl Model {
    /// Its programs are older than a card of this generation, and stop on it.
    pub fn too_old_for(&self, card: Option<f32>) -> bool {
        self.newest_card.zip(card).is_some_and(|(newest, card)| card.floor() > newest)
    }

    /// Disk space it needs for a while, on top of what it keeps.
    fn passing_gb(&self) -> f64 {
        self.peak_gb.map_or(0.0, |peak| (peak - self.size_gb).max(0.0))
    }

    /// Only non-commercial licences have to be accepted.
    pub fn asks(&self) -> bool {
        self.terms == Terms::NonCommercial
    }

    pub fn installed(&self, root: &Path) -> bool {
        self.files.iter().all(|f| present(root, f)) && self.run.iter().all(|c| setup(root, c) != Setup::Unfinished)
    }

    /// It works, but the script that installed it has changed since.
    fn outdated(&self, root: &Path) -> bool {
        self.installed(root) && self.run.iter().any(|c| setup(root, c) == Setup::Outdated)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Setup {
    /// Never run, or it broke off.
    Unfinished,
    /// Finished, but the script or its list of versions is another one now.
    Outdated,
    Done,
}

/// How far a setup script got on this computer, from the note that scripts/setup/done.sh writes as its last step.
fn setup(root: &Path, command: &str) -> Setup {
    let mut words = command.split_whitespace();
    let script = words.next().unwrap_or_default();
    let name = Path::new(script).file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if Path::new(script).parent() != Some(Path::new("scripts/setup")) {
        return Setup::Done; // a helper that makes a file; the list of files covers it
    }
    let Ok(note) = std::fs::read(root.join("stages/.setup").join(format!("{name}{}", words.collect::<String>()))) else {
        return Setup::Unfinished;
    };
    let mut now = std::fs::read(root.join(script)).unwrap_or_default();
    now.extend(std::fs::read(root.join(format!("scripts/versions/{}.txt", name))).unwrap_or_default());
    if now == note { Setup::Done } else { Setup::Outdated }
}

#[derive(Deserialize)]
struct ModelFile {
    model: Vec<Model>,
}

pub fn parse(text: &str) -> Result<Vec<Model>, String> {
    let models = toml::from_str::<ModelFile>(text).map_err(|e| e.to_string())?.model;
    for (i, m) in models.iter().enumerate() {
        if models[..i].iter().any(|o| o.id == m.id) {
            return Err(format!("model {:?} is listed twice", m.id));
        }
        if let Some(unknown) = m.needs.iter().find(|n| !models.iter().any(|o| &o.id == *n)) {
            return Err(format!("model {:?} needs {unknown:?}, which is not listed", m.id));
        }
    }
    Ok(models)
}

pub fn load(root: &Path) -> Result<Vec<Model>, String> {
    let path = root.join("stages/models.toml");
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&text).map_err(|e| format!("{}: {e}", path.display()))
}

// -- what was accepted -------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Acceptance {
    pub licence: String,
    pub url: String,
    /// Seconds since 1970.
    pub at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Accepted {
    /// The models chosen last. Only these are used.
    #[serde(default)]
    pub using: BTreeSet<String>,
    #[serde(default)]
    pub accepted: BTreeMap<String, Acceptance>,
}

impl Accepted {
    /// `None` when the question has not been answered on this computer yet.
    pub fn read(root: &Path) -> Result<Option<Accepted>, String> {
        let path = root.join("models/accepted.json");
        match std::fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    fn write(&self, root: &Path) -> Result<(), String> {
        let dir = root.join("models");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&dir)
            .and_then(|_| std::fs::write(dir.join("accepted.json.tmp"), text + "\n"))
            .and_then(|_| std::fs::rename(dir.join("accepted.json.tmp"), dir.join("accepted.json")))
            .map_err(|e| format!("could not save your answers in {}: {e}", dir.display()))
    }

    /// True when nothing is left to accept for this model.
    /// A non-commercial model whose licence changed in the list has to be accepted again.
    pub fn has(&self, model: &Model) -> bool {
        !model.asks() || self.accepted.get(&model.id).is_some_and(|a| a.licence == model.licence)
    }

    fn add(&mut self, model: &Model) {
        let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        self.accepted.insert(model.id.clone(), Acceptance { licence: model.licence.clone(), url: model.url.clone(), at });
    }
}

/// Where models are chosen, for messages.
const HOW: &str = "Choose it under Models in the page, or with `scripts/studio.sh models`";

/// Why a model cannot be chosen on this computer.
const TOO_NEW: &str = "does not run on this graphics card, because its programs are older than the card (RTX 50 series)";

// -- what a job may use ------------------------------------------------------

/// The model list with what is accepted and on disk right now.
pub struct Shelf<'a> {
    pub root: &'a Path,
    pub models: &'a [Model],
    pub accepted: Accepted,
    /// The generation of the graphics card.
    pub card: Option<f32>,
}

impl<'a> Shelf<'a> {
    pub fn open(root: &'a Path, models: &'a [Model]) -> Shelf<'a> {
        // An unreadable record counts as nothing accepted.
        Shelf { root, models, accepted: Accepted::read(root).ok().flatten().unwrap_or_default(), card: sysinfo::generation() }
    }

    /// Why a stage cannot use what `r` asks for, or `None` when it can.
    pub fn problem(&self, r: &Requirement) -> Option<String> {
        if let Some(model) = r.model.as_ref().and_then(|id| self.models.iter().find(|m| &m.id == id)) {
            let family = std::iter::once(model).chain(model.needs.iter().filter_map(|n| self.models.iter().find(|m| &m.id == n)));
            for m in family {
                if m.too_old_for(self.card) {
                    return Some(format!("{} {TOO_NEW}", m.title));
                }
                if !self.accepted.has(m) {
                    return Some(format!("the licence of {} has not been accepted", m.title));
                }
                if !self.accepted.using.contains(&m.id) {
                    return Some(format!("{} is not among the models you chose", m.title));
                }
                if !m.installed(self.root) {
                    return Some(format!("{} has not been downloaded", m.title));
                }
            }
        }
        r.files.iter().any(|f| !present(self.root, f)).then(|| format!("{} is not set up", r.name))
    }

    /// The first choice of `key` (in the order of the stage's `requires`) that can be used.
    fn automatic(&self, m: &Manifest, key: &str) -> Result<String, String> {
        let mut tried: Vec<(String, Option<String>)> = Vec::new();
        for r in &m.requires {
            let Some(value) = r.when_value(key) else { continue };
            let problem = self.problem(r);
            match tried.iter_mut().find(|(v, _)| v == value) {
                Some((_, p)) => *p = p.take().or(problem),
                None => tried.push((value.to_string(), problem)),
            }
        }
        match tried.iter().find(|(_, p)| p.is_none()) {
            Some((value, _)) => Ok(value.clone()),
            None => Err(format!(
                "no model is set up for it ({})",
                tried.into_iter().filter_map(|(_, p)| p).collect::<Vec<_>>().join("; ")
            )),
        }
    }

    /// The stage's settings with every "auto" replaced by the model it stands
    /// for, or a message when the stage needs a model it may not use.
    pub fn resolve(&self, m: &Manifest, given: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let mut params = given.clone();
        for s in &m.settings {
            let value = params.get(&s.key).or(s.default.as_ref()).and_then(Value::as_str);
            // Not when nothing would use it: a video of the user's own needs no model that makes one.
            if value == Some("auto") && m.requires.iter().any(|r| r.when_value(&s.key).is_some() && r.applies_whatever(Some(&s.key), m, &params)) {
                let picked = self.automatic(m, &s.key).map_err(|e| format!("{}: {e}. {HOW}", m.title))?;
                params.insert(s.key.clone(), Value::String(picked));
            }
        }
        for r in m.requires.iter().filter(|r| r.applies(m, &params)) {
            if let Some(problem) = self.problem(r) {
                if problem.ends_with(TOO_NEW) {
                    return Err(format!("{}: {problem}. Choose another way under its settings", m.title));
                }
                let how = if r.model.is_some() { HOW.to_string() } else { format!("Run {}", r.setup.as_deref().unwrap_or("its setup script")) };
                return Err(format!("{}: {problem}. {how}", m.title));
            }
        }
        Ok(params)
    }

    /// The stage's default settings with each "auto" replaced where a model for it can be used.
    pub fn resolve_auto(&self, m: &Manifest) -> Map<String, Value> {
        let autos = m.settings.iter().filter(|s| s.default.as_ref().and_then(Value::as_str) == Some("auto"));
        autos
            .filter_map(|s| {
                let first = m.requires.iter().find_map(|r| r.when_value(&s.key))?;
                let value = self.automatic(m, &s.key).unwrap_or_else(|_| first.to_string());
                Some((s.key.clone(), Value::String(value)))
            })
            .collect()
    }

    /// For the page: `setting=value` choices that cannot be used (or several of them together, joined by ` + `), and why.
    pub fn unavailable(&self, m: &Manifest) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for r in &m.requires {
            let Some(problem) = self.problem(r) else { continue };
            match &r.when {
                Some(when) => out.entry(when.clone()).or_insert(problem),
                None => out.entry("enabled=true".into()).or_insert(problem),
            };
        }
        for s in m.settings.iter().filter(|s| s.default.as_ref().and_then(Value::as_str) == Some("auto")) {
            if let Some(r) = m.requires.iter().find(|r| r.when_value(&s.key).is_some())
                && let Err(problem) = self.automatic(m, &s.key) {
                    // The choice that needs one of these models, or else the whole stage.
                    let other = r.conditions().filter(|(key, _)| *key != s.key).map(|(key, value)| format!("{key}={value}")).collect::<Vec<_>>().join(" + ");
                    out.entry(if other.is_empty() { "enabled=true".into() } else { other }).or_insert(problem);
                }
        }
        out
    }
}

// -- choosing ----------------------------------------------------------------

/// `ids` and everything they need, in the order of the list.
pub fn with_needs(models: &[Model], ids: &BTreeSet<String>) -> Vec<Model> {
    let mut all = ids.clone();
    loop {
        let more: Vec<String> = models.iter().filter(|m| all.contains(&m.id)).flat_map(|m| m.needs.clone()).filter(|n| !all.contains(n)).collect();
        if more.is_empty() {
            return models.iter().filter(|m| all.contains(&m.id)).cloned().collect();
        }
        all.extend(more);
    }
}

/// A model that made a stage's result, as a job notes it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UsedModel {
    pub id: String,
    pub title: String,
    pub terms: Terms,
    pub licence: String,
    pub url: String,
    #[serde(default)]
    pub note: Option<String>,
}

/// The models a finished stage used: those its result names (`used_models`, or the one `model`), otherwise all its settings ask for.
pub fn used(models: &[Model], m: &Manifest, params: &Value, result: &Value) -> Vec<UsedModel> {
    let known = |id: &str| models.iter().any(|x| x.id == id);
    let named = result.pointer("/metrics/used_models").and_then(Value::as_array);
    let one = result.pointer("/metrics/model").and_then(Value::as_str).filter(|id| known(id));
    let ids: BTreeSet<String> = match (named, one) {
        (Some(list), _) => list.iter().filter_map(Value::as_str).map(String::from).collect(),
        (None, Some(id)) => BTreeSet::from([id.to_string()]),
        (None, None) => {
            let params = params.as_object().cloned().unwrap_or_default();
            m.requires.iter().filter(|r| r.applies(m, &params)).filter_map(|r| r.model.clone()).collect()
        }
    };
    with_needs(models, &ids)
        .into_iter()
        .map(|x| UsedModel { id: x.id, title: x.title, terms: x.terms, licence: x.licence, url: x.url, note: x.note })
        .collect()
}

/// Whether what these models made may be used commercially, in one line; `None` when every licence allows it.
pub fn commercial_note<'a>(used: impl Iterator<Item = &'a UsedModel> + Clone) -> Option<String> {
    let titles = |t: Terms| used.clone().filter(|m| m.terms == t).map(|m| m.title.as_str()).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join(", ");
    let (not, conditions) = (titles(Terms::NonCommercial), titles(Terms::Conditions));
    if !not.is_empty() {
        Some(format!("Made with models for non-commercial use only: {not}"))
    } else if !conditions.is_empty() {
        Some(format!("Made with models that allow commercial use with conditions: {conditions}"))
    } else {
        None
    }
}

/// Groups a job cannot do without that none of `picked` belongs to.
pub fn missing_groups(models: &[Model], picked: &[Model]) -> Vec<String> {
    let groups: Vec<&String> = models.iter().filter_map(|m| m.group.as_ref()).collect();
    let mut out: Vec<String> = Vec::new();
    for g in groups {
        if !picked.iter().any(|m| m.group.as_ref() == Some(g)) && !out.contains(g) {
            out.push(g.clone());
        }
    }
    out
}

/// What the page's Models window shows: every model with its state on this computer. Looks for the user's ComfyUI again.
pub fn overview(root: &Path, models: &[Model]) -> Result<Value, String> {
    let theirs = folders::refresh(root).unwrap_or_else(|why| folders::Theirs { problem: Some(why), ..folders::theirs(root) });
    let record = Accepted::read(root)?;
    let answered = record.is_some();
    let accepted = record.unwrap_or_default();
    let card = sysinfo::generation();
    let list: Vec<Value> = models
        .iter()
        .map(|m| {
            let mut v = serde_json::json!(m);
            v["installed"] = m.installed(root).into();
            v["outdated"] = m.outdated(root).into();
            v["using"] = accepted.using.contains(&m.id).into();
            v["asks"] = m.asks().into();
            v["accepted"] = accepted.accepted.get(&m.id).filter(|_| m.asks() && accepted.has(m)).map(|a| a.at).into();
            v["unfit"] = unfit(models, m, card).map(|why| why + ".").into();
            // Python programs that would come with it; several models can share one folder.
            v["programs"] = serde_json::json!(own_environment(root, m).map(|(folder, gb)| serde_json::json!({ "folder": folder, "gb": gb })));
            v
        })
        .collect();
    let scripts = unfinished(root);
    Ok(serde_json::json!({
        "answered": answered,
        "models": list,
        "programs_waiting": !scripts.is_empty(),
        "programs_gb": programs_gb(root, &[], &scripts),
        "free_gb": free_gb(root),
        "comfyui": { "place": theirs.place, "chosen": theirs.chosen, "fixed": theirs.fixed, "problem": theirs.problem, "files": folders::found(&theirs, models) },
        "computer": too_small(&sysinfo::gpus(), sysinfo::memory().map(|m| m.total)),
    }))
}

/// Why `m`, or a model it needs, cannot run on a card of this generation.
fn unfit(models: &[Model], m: &Model, card: Option<f32>) -> Option<String> {
    let family = with_needs(models, &BTreeSet::from([m.id.clone()]));
    family.iter().find(|x| x.too_old_for(card)).map(|x| format!("{} {TOO_NEW}", if x.id == m.id { "It" } else { &x.title }))
}

/// Keep a choice made in the page: `ids` and what they need are used from now on. `accept` names the non-commercial
/// models whose licence was accepted just now; a choice with one that never was is refused as a whole.
pub fn save_choice(root: &Path, models: &[Model], ids: &BTreeSet<String>, accept: &BTreeSet<String>) -> Result<(), String> {
    if let Some(unknown) = ids.iter().chain(accept).find(|id| !models.iter().any(|m| &m.id == *id)) {
        return Err(format!("there is no model {unknown:?}"));
    }
    let picked = with_needs(models, ids);
    if let Some(m) = picked.iter().find(|m| m.too_old_for(sysinfo::generation())) {
        return Err(format!("{} {TOO_NEW}.", m.title));
    }
    let mut accepted = Accepted::read(root)?.unwrap_or_default();
    for m in picked.iter().filter(|m| m.asks() && accept.contains(&m.id)) {
        if !accepted.has(m) {
            accepted.add(m);
        }
    }
    let open: Vec<&str> = picked.iter().filter(|m| !accepted.has(m)).map(|m| m.title.as_str()).collect();
    if !open.is_empty() {
        return Err(format!("The licence of {} has to be accepted first.", open.join(", ")));
    }
    accepted.using = picked.into_iter().map(|m| m.id).collect();
    accepted.write(root)
}

/// The models chosen on this computer.
pub fn chosen(root: &Path, models: &[Model]) -> Vec<Model> {
    let using = Accepted::read(root).ok().flatten().unwrap_or_default().using;
    models.iter().filter(|m| using.contains(&m.id)).cloned().collect()
}

fn to_download(root: &Path, picked: &[Model]) -> f64 {
    picked.iter().filter(|m| !m.installed(root)).map(|m| m.size_gb).sum()
}

/// Space needed for a while on top of what the downloads keep. They are set up one after the other.
fn passing_gb<'a>(wanted: impl Iterator<Item = &'a Model>) -> f64 {
    wanted.map(Model::passing_gb).fold(0.0, f64::max)
}

fn terms_label(t: Terms) -> String {
    match t {
        Terms::Open => term::green("commercial use allowed"),
        Terms::Conditions => term::yellow("commercial use with conditions"),
        Terms::NonCommercial => term::red("NON-COMMERCIAL ONLY"),
    }
}

fn model_lines(root: &Path, accepted: &Accepted, m: &Model, lead: &str) -> Vec<String> {
    let state = match (m.files.is_empty(), m.installed(root)) {
        (true, _) => term::dim("part of other downloads"),
        (_, true) => term::green("on this computer"),
        _ => format!("{:.1} GB", m.size_gb),
    };
    let tick = if accepted.using.contains(&m.id) && accepted.has(m) {
        term::green(" · in use")
    } else if m.asks() && accepted.has(m) {
        term::dim(" · licence accepted before")
    } else {
        String::new()
    };
    let pad = " ".repeat(term::visible_len(lead));
    let mut out = vec![
        format!("{lead}{} {}  {state}{tick}", term::bold(&m.title), term::dim(&format!("({})", m.id))),
        format!("{pad}{}{}", if m.step.is_empty() { String::new() } else { format!("{}: ", m.step) }, m.purpose),
        format!("{pad}{} · {}", m.licence, terms_label(m.terms)),
    ];
    if m.too_old_for(sysinfo::generation()) {
        out.push(format!("{pad}{}", term::red(&format!("It {TOO_NEW}."))));
    }
    if let Some(note) = &m.note {
        out.push(format!("{pad}{}", term::yellow(note)));
    }
    if let Some(instead) = &m.instead {
        out.push(format!("{pad}Commercial instead: {instead}"));
    }
    out.push(format!("{pad}{}", term::dim(&m.url)));
    out
}

/// Those that may be used commercially, then those that may not, each with a heading.
fn by_side<'a>(models: impl Iterator<Item = &'a Model>) -> [(String, Vec<&'a Model>); 2] {
    let (not, commercial) = models.partition(|m| m.asks());
    [(term::green("For commercial use: nothing to accept"), commercial), (term::red("Non-commercial or research only: each licence has to be accepted"), not)]
}

pub fn print_list(root: &Path, models: &[Model]) -> Result<(), String> {
    let accepted = Accepted::read(root)?.unwrap_or_default();
    for (heading, side) in by_side(models.iter()) {
        term::print(&format!("{heading}\n"));
        for m in side {
            term::print(&format!("{}\n", model_lines(root, &accepted, m, "  ").join("\n")));
        }
    }
    Ok(())
}

/// Ask a question and read one line; `None` at the end of the input.
fn ask(question: &str) -> Option<String> {
    print!("{question} ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    match std::io::stdin().lock().read_line(&mut line) {
        Ok(n) if n > 0 => Some(line.trim().to_string()),
        _ => None,
    }
}

fn yes(question: &str) -> bool {
    loop {
        match ask(&format!("{question} {}", term::dim("[yes/no]"))).map(|a| a.to_lowercase()).as_deref() {
            Some("yes" | "y") => return true,
            Some("no" | "n") | None => return false,
            _ => println!("  Please type yes or no."),
        }
    }
}

/// Ask about each non-commercial licence that was not accepted yet, and record the choice.
/// Returns the models that may be used; declining one leaves out what needs it.
/// They become the models in use, next to the earlier ones when `adding`.
fn accept(root: &Path, picked: Vec<Model>, adding: bool) -> Result<Vec<Model>, String> {
    let mut accepted = Accepted::read(root)?.unwrap_or_default();
    println!("\n  These models are made by others and are not part of Selenarie. Their publishers' terms apply to you;");
    println!("  `scripts/studio.sh models list` shows each licence, its limits and a link.");
    let open: Vec<&Model> = picked.iter().filter(|m| !accepted.has(m)).collect();
    if !open.is_empty() {
        println!("\n{}", term::accent("Non-commercial licences"));
        println!("  The lines below are short summaries, not legal advice: read the licences at the links.");
    }
    let mut declined: BTreeSet<String> = BTreeSet::new();
    for m in open {
        println!("\n{}", model_lines(root, &accepted, m, "  ").join("\n"));
        if yes(&format!("\n  Do you accept the {} for {}?", m.licence, m.title)) {
            accepted.add(m);
        } else {
            declined.insert(m.id.clone());
        }
    }
    let allowed = |m: &Model| !declined.contains(&m.id) && with_needs(&picked, &BTreeSet::from([m.id.clone()])).iter().all(|n| !declined.contains(&n.id));
    let (keep, left_out): (Vec<Model>, Vec<Model>) = picked.iter().cloned().partition(allowed);
    if !adding {
        accepted.using.clear();
    }
    accepted.using.extend(keep.iter().map(|m| m.id.clone()));
    // Saved even when nothing was accepted, so the question is not asked at every start.
    accepted.write(root)?;
    if !left_out.is_empty() {
        println!("\n  Left out: {}.", left_out.iter().map(|m| m.title.as_str()).collect::<Vec<_>>().join(", "));
    }
    Ok(keep)
}

/// Programs that have to be there before models can be fetched and used.
/// Each with the space it takes in GB. What only some models need is named by the model itself (`env`).
/// The small one comes first, so that a missing tool is known before the large download.
const ENVIRONMENTS: [(&str, &str, f64); 2] = [
    ("stages/tools/node_modules/.bin/splat-transform", "scripts/setup/tools.sh", 0.3),
    ("stages/core/.venv/bin/python", "scripts/setup/core.sh", 6.0),
];

/// The environment still to be made for this model, with its size in GB.
fn own_environment<'a>(root: &Path, m: &'a Model) -> Option<(&'a str, f64)> {
    m.env.as_deref().filter(|folder| !root.join(folder).exists()).map(|folder| (folder, m.env_gb))
}

/// Free space where the models go, in GB. That folder may be a link to another disk.
fn free_gb(root: &Path) -> Option<f64> {
    let models = root.join("models");
    sysinfo::free_space(if models.exists() { &models } else { root }).map(|b| b as f64 / 1e9)
}

/// Space for the Python environments that are still to be made, in GB.
fn programs_gb(root: &Path, wanted: &[&Model], scripts: &[&str]) -> f64 {
    let basic: f64 = ENVIRONMENTS.iter().filter(|(_, script, _)| scripts.contains(script)).map(|(_, _, gb)| gb).sum();
    let own: BTreeMap<&str, f64> = wanted.iter().filter_map(|m| own_environment(root, m)).collect();
    basic + own.values().sum::<f64>()
}

/// What this computer is too small for, said before anything is downloaded.
fn too_small(gpus: &[sysinfo::Gpu], memory: Option<u64>) -> Vec<String> {
    let mut out = Vec::new();
    match gpus.first() {
        None => out.push("No NVIDIA graphics card was found (nvidia-smi did not answer). Every model needs one.".into()),
        // A splat asks for 5000 MiB free, a picture drawn by FLUX.2 klein for 6500, by MOSS-Image for 6850, by Qwen-Image for 8500 (the stages' own checks).
        Some(g) if g.total_mib < 11_000 => out.push(format!(
            "The {} has {:.0} GB of graphics memory; Selenarie was only tried with 12 GB. {}{}",
            g.name,
            g.total_mib as f64 / 1024.0,
            if g.total_mib < 6_500 { "On this card most jobs will stop." } else { "Splats from photos need about 5 GB free, and drawing with FLUX.2 klein 4B about 6.5 GB, with MOSS-Image about 7 GB and with Qwen-Image 2.1 about 8.5 GB." },
            if (6_500..8_500).contains(&g.total_mib) { " Qwen-Image 2.1 will stop." } else { "" }
        )),
        _ => {}
    }
    if let Some(g) = gpus.first() {
        if g.generation.is_some_and(|n| n < 7.5) {
            out.push(format!("The {} is too old: PyTorch no longer supports it. The oldest cards that work are the GTX 16 and RTX 20 series.", g.name));
        }
        if g.driver.split('.').next().and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n < 580) {
            out.push(format!("The NVIDIA driver is version {}. Version 580 or newer is needed; no model runs before it is updated.", g.driver));
        }
    }
    if let Some(bytes) = memory.filter(|b| *b < 24_000_000_000) {
        out.push(format!("This computer has {:.0} GB of memory. Some models need about 16 GB for themselves, so 32 GB is advised.", bytes as f64 / 1e9));
    }
    out
}

fn unfinished(root: &Path) -> Vec<&'static str> {
    ENVIRONMENTS.iter().filter(|(file, script, _)| !root.join(file).exists() || setup(root, script) != Setup::Done).map(|(_, script, _)| *script).collect()
}

/// What to tell the user at the start when a setup broke off, or when an update brought newer programs.
pub fn setup_notice(root: &Path, models: &[Model]) -> Option<String> {
    let Some(Accepted { using, .. }) = Accepted::read(root).ok()? else {
        return Some("no models chosen yet; the page asks for them, or run `scripts/studio.sh models`".into());
    };
    let old = models.iter().filter(|m| using.contains(&m.id) && m.outdated(root)).count();
    if old == 0 && unfinished(root).is_empty() {
        return None;
    }
    Some("some programs are not fully set up, or there are newer ones; press Update under Models in the page, or run `scripts/studio.sh models` and keep your choice".into())
}

/// One program to run on the way to a complete set-up.
#[derive(Debug, Clone)]
pub struct Step {
    pub title: String,
    pub program: &'static str,
    pub args: Vec<String>,
    /// The model it fetches; none for the programs that every model needs.
    pub model: Option<String>,
    /// It changes programs that a job may be using.
    pub changes_programs: bool,
}

/// What is left to do before all of `picked` can be used.
pub fn steps(root: &Path, picked: &[Model]) -> Vec<Step> {
    if picked.is_empty() {
        return Vec::new();
    }
    let basic = unfinished(root).into_iter().map(|script| Step { title: format!("Programs ({script})"), program: script, args: Vec::new(), model: None, changes_programs: true });
    let models = picked.iter().filter(|m| !m.installed(root) || m.outdated(root)).map(|m| Step {
        title: m.title.clone(),
        program: "stages/core/.venv/bin/python",
        args: vec!["scripts/get-model.py".into(), m.id.clone()],
        model: Some(m.id.clone()),
        changes_programs: !m.run.is_empty(),
    });
    basic.chain(models).collect()
}

fn run_script(root: &Path, program: &str, args: &[String]) -> Result<(), String> {
    let status = Command::new(root.join(program)).args(args).current_dir(root).status().map_err(|e| format!("could not start {program}: {e}"))?;
    if status.success() { Ok(()) } else { Err(format!("{program} {} did not finish", args.join(" "))) }
}

fn download(root: &Path, picked: &[Model]) -> Result<(), String> {
    let wanted: Vec<&Model> = picked.iter().filter(|m| !m.installed(root)).collect();
    let scripts = unfinished(root);
    let updates: Vec<&Model> = picked.iter().filter(|m| m.outdated(root)).collect();
    if wanted.is_empty() && scripts.is_empty() && updates.is_empty() {
        println!("\n  {} Everything you chose is on this computer.", term::green("✓"));
        return Ok(());
    }
    let total = to_download(root, picked);
    let programs = programs_gb(root, &wanted, &scripts);
    println!("\n{}", term::accent("Download"));
    for m in &wanted {
        println!("  {} {:>6.1} GB", term::pad(&term::bold(&m.title), 34), m.size_gb);
    }
    if !updates.is_empty() {
        println!("  {}", term::dim(&format!("and newer programs for {}", updates.iter().map(|m| m.title.as_str()).collect::<Vec<_>>().join(", "))));
    }
    if !scripts.is_empty() {
        println!("  {}", term::dim(&format!("and the programs that run them: up to {programs:.0} GB of Python environments")));
    }
    let free = free_gb(root);
    println!("  {} {total:>6.1} GB{}", term::pad("Together", 34), free.map(|f| term::dim(&format!("   ({f:.0} GB free on this disk)"))).unwrap_or_default());
    let passing = passing_gb(wanted.iter().copied());
    if passing > 0.0 {
        println!("  {}", term::dim(&format!("and for a while {passing:.0} GB more, until the files are converted")));
    }
    if free.is_some_and(|f| f < total + programs + passing + 5.0) {
        println!("  {}", term::red("That does not fit on this disk with room to work. Free some space, or choose fewer models."));
    }
    if !yes("\n  Download now?") {
        println!("  Nothing downloaded. Run `scripts/studio.sh models` when you are ready.");
        return Ok(());
    }
    for step in steps(root, picked) {
        println!("\n{}", term::accent(&format!("━━ {}", step.title)));
        run_script(root, step.program, &step.args)?;
        if picked.iter().any(|m| Some(&m.id) == step.model.as_ref() && !m.installed(root)) {
            return Err(format!("{} was downloaded, but not every file is where it should be", step.title));
        }
    }
    println!("\n  {} All done.", term::green("✓"));
    Ok(())
}

fn pick_own(root: &Path, models: &[Model]) -> Option<BTreeSet<String>> {
    let accepted = Accepted::read(root).ok().flatten().unwrap_or_default();
    // Models that only come along with others are not offered by themselves.
    let mut offered: Vec<&Model> = Vec::new();
    for (heading, side) in by_side(models.iter().filter(|m| !m.files.is_empty() && unfit(models, m, sysinfo::generation()).is_none())) {
        println!("\n{heading}\n");
        for m in side {
            offered.push(m);
            println!("{}\n", model_lines(root, &accepted, m, &format!("  {:>2}  ", offered.len())).join("\n"));
        }
    }
    println!("  A job needs at least one model each for the cut-out and the splat.");
    println!("  Models that a choice depends on are added for you.");
    loop {
        let answer = ask("\n  Numbers of the models you want, for example 1 2 5:")?;
        let numbers: Option<Vec<usize>> =
            answer.split([' ', ',']).filter(|s| !s.is_empty()).map(|s| s.parse().ok().filter(|n| (1..=offered.len()).contains(n))).collect();
        match numbers {
            Some(n) if !n.is_empty() => {
                let ids: BTreeSet<String> = n.iter().map(|i| offered[i - 1].id.clone()).collect();
                let missing = missing_groups(models, &with_needs(models, &ids));
                if missing.is_empty() || yes(&format!("  No model for: {}. Jobs will not run without one. Go on anyway?", missing.join(", "))) {
                    return Some(ids);
                }
            }
            _ => println!("  Please type numbers between 1 and {}.", offered.len()),
        }
    }
}

/// Ask which models to use, have their licences accepted and download them.
/// Leaves everything as it is when the user decides later.
pub fn choose(root: &Path, models: &[Model]) -> Result<(), String> {
    let set = |name: &str| with_needs(models, &models.iter().filter(|m| m.sets.iter().any(|s| s == name) && unfit(models, m, sysinfo::generation()).is_none()).map(|m| m.id.clone()).collect());
    let (small, commercial, best) = (set("small"), set("commercial"), set("best"));
    let size = |picked: &[Model]| {
        let (all, left) = (picked.iter().map(|m| m.size_gb).sum::<f64>(), to_download(root, picked));
        if left < 0.05 { format!("{all:.0} GB, all on this computer") } else if all - left < 0.05 { format!("{all:.0} GB to download") } else { format!("{all:.0} GB, {left:.0} GB still to download") }
    };
    for why in too_small(&sysinfo::gpus(), sysinfo::memory().map(|m| m.total)) {
        println!("\n  {}", term::yellow(&why));
    }
    println!("\n{}", term::accent("Which models should Selenarie use?"));
    println!("  Selenarie comes without models. Choose the ones you want; you can change your mind later here or");
    println!("  under Models in the page. Only non-commercial models ask you to accept their licence first.");
    println!("  Jobs use only what you choose here. Models left out later stay on the disk, unused.");
    println!("\n  {}  {} {}", term::bold("1"), term::bold("Small start"), term::dim(&format!("· {}", size(&small))));
    println!("     Enough to make a splat from a photo. The rest can come later; nothing to accept.");
    println!("\n  {}  {} {}", term::bold("2"), term::bold("Commercial set"), term::dim(&format!("· {}", size(&commercial))));
    println!("     Only models whose licences allow commercial use, some within limits; nothing to accept.");
    println!("\n  {}  {} {}", term::bold("3"), term::bold("Best quality"), term::dim(&format!("· {}", size(&best))));
    println!("     {}", term::yellow("Adds non-commercial models, whose licences you are asked to accept."));
    println!("\n  {}  {}", term::bold("4"), term::bold("Pick your own"));
    println!("\n  {}  {}", term::bold("5"), term::bold("Decide later"));
    println!("     Selenarie starts, but cannot run jobs yet.");
    let picked = loop {
        match ask("\n  Your choice [1-5]:").as_deref() {
            Some("1") => break small,
            Some("2") => break commercial,
            Some("3") => break best,
            Some("4") => match pick_own(root, models) {
                Some(ids) => break with_needs(models, &ids),
                None => return Ok(()),
            },
            Some("5") | None => return Ok(()),
            _ => println!("  Please type a number from 1 to 5."),
        }
    };
    let keep = accept(root, picked, false)?;
    let missing = missing_groups(models, &keep);
    if !missing.is_empty() {
        println!("\n  {}", term::yellow(&format!("Jobs cannot run yet: there is no model for {}.", missing.join(", "))));
    }
    download(root, &keep)
}

/// `studio models add <id>…`
pub fn add(root: &Path, models: &[Model], ids: &[String]) -> Result<(), String> {
    if let Some(unknown) = ids.iter().find(|id| !models.iter().any(|m| &m.id == *id)) {
        return Err(format!("no model {unknown:?}; see `studio models list`"));
    }
    let wanted = with_needs(models, &ids.iter().cloned().collect());
    if let Some(m) = wanted.iter().find(|m| m.too_old_for(sysinfo::generation())) {
        return Err(format!("{} {TOO_NEW}", m.title));
    }
    let keep = accept(root, wanted, true)?;
    download(root, &keep)
}

/// True when someone is there to answer.
pub fn can_ask() -> bool {
    std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_computer_is_told_before_the_download() {
        let card = |total_mib| sysinfo::Gpu { name: "Card".into(), total_mib, used_mib: 0, driver: "620.85.02".into(), utilization: None, temperature: None, generation: Some(8.9) };
        assert!(too_small(&[card(12_282)], Some(33_000_000_000)).is_empty());
        assert_eq!(too_small(&[card(8_188)], Some(16_000_000_000)).len(), 2);
        assert!(too_small(&[card(6_144)], None)[0].contains("most jobs will stop") && too_small(&[card(8_188)], None)[0].contains("klein"));
        assert!(too_small(&[card(8_188)], None)[0].contains("2.1 will stop") && !too_small(&[card(10_240)], None)[0].contains("will stop"));
        assert_eq!(too_small(&[], None).len(), 1);
        let old = sysinfo::Gpu { driver: "570.1".into(), generation: Some(6.1), ..card(12_282) };
        assert_eq!(too_small(&[old], None).len(), 2);
    }

    #[test]
    fn a_model_older_than_the_card_is_not_used() {
        let mut models = parse(LIST).unwrap();
        models[1].newest_card = Some(9.0);
        assert!(unfit(&models, &models[2], Some(8.9)).is_none() && unfit(&models, &models[2], None).is_none());
        assert!(unfit(&models, &models[2], Some(12.0)).unwrap().starts_with("Base"));
        assert!(unfit(&models, &models[1], Some(12.0)).unwrap().starts_with("It"));
        assert!(unfit(&models, &models[0], Some(12.0)).is_none());
        let stage = Manifest::parse(STAGE, Path::new("/x/texture")).unwrap();
        let root = folder("card", &["open", "base", "sharp"]);
        let mut accepted = Accepted { using: models.iter().map(|m| m.id.clone()).collect(), ..Default::default() };
        accepted.add(&models[2]);
        let shelf = |card| Shelf { root: &root, models: &models, accepted: accepted.clone(), card };
        let painter = |card| shelf(card).resolve(&stage, &Map::new()).unwrap()["painter"].as_str().unwrap().to_string();
        assert_eq!((painter(Some(8.6)), painter(Some(12.0))), ("sharp".into(), "open".into()));
        let error = shelf(Some(12.0)).resolve(&stage, serde_json::json!({"painter": "sharp"}).as_object().unwrap()).unwrap_err();
        assert!(error.contains("older than the card") && !error.contains("Choose it"), "{error}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn space_for_converting_is_counted_once() {
        let mut models = parse(LIST).unwrap();
        (models[0].peak_gb, models[1].peak_gb) = (Some(4.0), Some(12.0));
        assert_eq!(passing_gb(models.iter()), 10.0);
        assert_eq!(passing_gb(models[2..].iter()), 0.0);
    }

    #[test]
    fn a_setup_that_broke_off_or_changed_is_noticed() {
        let root = folder("setup", &[]);
        std::fs::create_dir_all(root.join("scripts/setup")).unwrap();
        std::fs::create_dir_all(root.join("scripts/versions")).unwrap();
        std::fs::create_dir_all(root.join("stages/.setup")).unwrap();
        std::fs::write(root.join("scripts/setup/a.sh"), "one").unwrap();
        std::fs::write(root.join("scripts/versions/a.txt"), "two").unwrap();
        assert_eq!(setup(&root, "scripts/setup/a.sh"), Setup::Unfinished);
        std::fs::write(root.join("stages/.setup/a"), "onetwo").unwrap();
        assert_eq!(setup(&root, "scripts/setup/a.sh"), Setup::Done);
        assert_eq!(setup(&root, "scripts/setup/a.sh --more"), Setup::Unfinished);
        assert_eq!(setup(&root, "some/python scripts/convert.py"), Setup::Done);
        std::fs::write(root.join("scripts/versions/a.txt"), "three").unwrap();
        assert_eq!(setup(&root, "scripts/setup/a.sh"), Setup::Outdated);
        let _ = std::fs::remove_dir_all(root);
    }

    const LIST: &str = r#"
        [[model]]
        id = "open"
        title = "Open"
        use = "u"
        group = "texture"
        size_gb = 1
        licence = "MIT"
        url = "https://example.org"
        terms = "open"
        files = ["here/open"]
        [[model]]
        id = "base"
        title = "Base"
        use = "u"
        group = "shape"
        size_gb = 2
        licence = "L"
        url = "https://example.org"
        terms = "conditions"
        files = ["here/base"]
        [[model]]
        id = "sharp"
        title = "Sharp"
        use = "u"
        group = "texture"
        size_gb = 3
        licence = "NC"
        url = "https://example.org"
        terms = "noncommercial"
        needs = ["base"]
        files = ["here/sharp"]
    "#;
    #[test]
    fn a_result_names_the_models_that_made_it() {
        let models = parse(LIST).unwrap();
        let m: Manifest = toml::from_str(STAGE).unwrap();
        let ids = |params: Value, metrics: Value| {
            used(&models, &m, &params, &serde_json::json!({ "metrics": metrics })).into_iter().map(|u| u.id).collect::<Vec<_>>()
        };
        let sharp = serde_json::json!({ "painter": "sharp" });
        assert_eq!(ids(sharp.clone(), serde_json::json!({})), ["base", "sharp"]);
        assert_eq!(ids(sharp.clone(), serde_json::json!({ "model": "open" })), ["open"]);
        assert_eq!(ids(sharp.clone(), serde_json::json!({ "used_models": [] })), [""; 0]);
        let all = used(&models, &m, &sharp, &Value::Null);
        assert_eq!(commercial_note(all.iter()).unwrap(), "Made with models for non-commercial use only: Sharp");
        assert_eq!(commercial_note(all[..1].iter()).unwrap(), "Made with models that allow commercial use with conditions: Base");
        assert_eq!(commercial_note([].iter()), None);
    }

    const STAGE: &str = r#"
        name = "texture"
        title = "Texture"
        command = ["run"]
        [[settings]]
        key = "painter"
        type = "string"
        default = "auto"
        choices = ["auto", "sharp", "open"]
        [[requires]]
        model = "sharp"
        when = "painter=sharp"
        [[requires]]
        model = "open"
        when = "painter=open"
    "#;

    fn folder(name: &str, files: &[&str]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!("selenarie-models-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("here")).unwrap();
        for f in files {
            std::fs::write(root.join("here").join(f), "x").unwrap();
        }
        root
    }

    #[test]
    fn auto_takes_the_first_model_that_is_accepted_and_there() {
        let models = parse(LIST).unwrap();
        let stage = Manifest::parse(STAGE, Path::new("/x/texture")).unwrap();
        let root = folder("auto", &["open", "base", "sharp"]);
        let painter = |root: &Path| Shelf::open(root, &models).resolve(&stage, &Map::new()).map(|p| p["painter"].as_str().unwrap().to_string());
        // On disk is not enough: "sharp" is not accepted, "open" not chosen.
        let error = painter(&root).unwrap_err();
        assert!(error.contains("Sharp has not been accepted") && error.contains("Open is not among"), "{error}");
        let mut accepted = Accepted { using: models.iter().map(|m| m.id.clone()).collect(), ..Default::default() };
        accepted.write(&root).unwrap();
        // Chosen, but its non-commercial licence was not accepted. The two others need no answer.
        assert_eq!(painter(&root).unwrap(), "open");
        accepted.add(&models[2]);
        accepted.write(&root).unwrap();
        assert_eq!(painter(&root).unwrap(), "sharp");
        // Accepted once, but left out of the latest choice.
        accepted.using.remove("sharp");
        accepted.write(&root).unwrap();
        assert_eq!(painter(&root).unwrap(), "open");
        accepted.using.insert("sharp".into());
        accepted.write(&root).unwrap();
        std::fs::remove_file(root.join("here/sharp")).unwrap();
        assert_eq!(painter(&root).unwrap(), "open");
        let asked = serde_json::json!({"painter": "sharp"});
        let error = Shelf::open(&root, &models).resolve(&stage, asked.as_object().unwrap()).unwrap_err();
        assert!(error.contains("has not been downloaded"), "{error}");
        assert!(Shelf::open(&root, &models).unavailable(&stage).contains_key("painter=sharp"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_model_is_only_asked_for_where_it_is_used() {
        let models = parse(LIST).unwrap();
        let text = STAGE.replace("name = \"texture\"", "name = \"texture\"\nswitch = \"source\"").replace("when = \"painter=sharp\"", "when = \"painter=sharp + source=words\"").replace("when = \"painter=open\"", "when = \"painter=open + source=words\"");
        let stage = Manifest::parse(&format!("{text}\n[[settings]]\nkey = \"source\"\ntype = \"string\"\ndefault = \"off\"\n"), Path::new("/x/texture")).unwrap();
        let root = folder("where", &[]);
        let ask = |source: &str| Shelf::open(&root, &models).resolve(&stage, serde_json::json!({ "source": source }).as_object().unwrap());
        assert!(ask("video").is_ok() && ask("words").is_err());
        assert_eq!(Shelf::open(&root, &models).unavailable(&stage).keys().collect::<Vec<_>>(), ["painter=open + source=words", "painter=sharp + source=words", "source=words"]);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn a_changed_licence_is_asked_again() {
        let mut models = parse(LIST).unwrap();
        let mut accepted = Accepted::default();
        assert!(!accepted.has(&models[2]));
        accepted.add(&models[2]);
        assert!(accepted.has(&models[2]));
        models[2].licence = "Another".into();
        assert!(!accepted.has(&models[2]));
        // Models that may be used commercially are never asked about.
        assert!(accepted.has(&models[0]) && accepted.has(&models[1]));
    }

    #[test]
    fn the_page_cannot_choose_a_non_commercial_model_without_accepting_it() {
        let models = parse(LIST).unwrap();
        let root = folder("choice", &[]);
        let ids = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<BTreeSet<_>>();
        assert!(save_choice(&root, &models, &ids(&["open", "sharp"]), &ids(&[])).unwrap_err().contains("Sharp"));
        assert!(Accepted::read(&root).unwrap().is_none(), "a refused choice leaves no trace");
        assert!(save_choice(&root, &models, &ids(&["nothing"]), &ids(&[])).is_err());
        save_choice(&root, &models, &ids(&["open"]), &ids(&["sharp"])).unwrap();
        assert!(Accepted::read(&root).unwrap().unwrap().accepted.is_empty(), "only a chosen model is accepted");
        save_choice(&root, &models, &ids(&["sharp"]), &ids(&["sharp"])).unwrap();
        assert_eq!(chosen(&root, &models).iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), ["base", "sharp"]);
        // Accepted once, it can be left out and come back.
        save_choice(&root, &models, &ids(&["open"]), &ids(&[])).unwrap();
        save_choice(&root, &models, &ids(&["sharp"]), &ids(&[])).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn needs_come_along_and_gaps_are_found() {
        let models = parse(LIST).unwrap();
        let picked = with_needs(&models, &BTreeSet::from(["sharp".to_string()]));
        assert_eq!(picked.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), ["base", "sharp"]);
        assert!(missing_groups(&models, &picked).is_empty());
        assert_eq!(missing_groups(&models, &models[..1]), ["shape"]);
    }

    #[test]
    fn the_real_list_holds_together() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let models = load(&root).unwrap();
        for m in crate::manifest::load_all(&root).unwrap() {
            for r in &m.requires {
                assert!(r.model.as_ref().is_none_or(|id| models.iter().any(|m| &m.id == id)), "{}: unknown model {:?}", m.name, r.model);
            }
        }
        for m in &models {
            assert!(!m.step.is_empty(), "{} has no step", m.id);
            for script in m.run.iter().filter_map(|c| c.split_whitespace().next()).filter(|s| s.starts_with("scripts/setup/")) {
                // Without its note in stages/.setup a model never counts as installed.
                let text = std::fs::read_to_string(root.join(script)).unwrap();
                let ways_out = text.lines().filter(|l| l.trim() == "exit 0").count() + 1;
                assert!(text.contains("stages/.setup") || text.matches("setup/done.sh\" \"$0\"").count() == ways_out, "{script} can end without leaving its note");
            }
            assert_eq!(m.instead.is_some(), m.asks(), "{}: `instead` is for non-commercial models", m.id);
            let family = with_needs(&models, &BTreeSet::from([m.id.clone()]));
            assert!(m.asks() || !family.iter().any(Model::asks), "{} is listed as commercial but needs a non-commercial model", m.id);
        }
        for set in ["small", "commercial", "best"] {
            let picked = with_needs(&models, &models.iter().filter(|m| m.sets.iter().any(|s| s == set)).map(|m| m.id.clone()).collect());
            assert!(missing_groups(&models, &picked).is_empty(), "{set} cannot run a job");
            assert!(set == "best" || picked.iter().all(|m| m.terms != Terms::NonCommercial));
        }
    }
}
