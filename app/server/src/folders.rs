//! Where the model files are. Selenarie keeps its own in `models/comfy`, in a folder for each kind, the way ComfyUI does,
//! and also uses those of a ComfyUI on this computer, which are only read. This writes the folders of others down in
//! `models/folders.txt`, one `kind: /folder` a line; the steps (stages/modelfiles.py) and `present` in manifest.rs search them.
//!
//! The ComfyUI is the one named by `MAIN_COMFY_MODELS`, or by the user (kept in `models/comfyui.txt`), or one in a usual place.

use std::collections::{BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::{Mutex, PoisonError};

use serde::Serialize;
use yaml_rust2::parser::{Event, EventReceiver, Parser};

use crate::manifest;
use crate::models::Model;
use crate::term;

/// The kinds of model that are searched for, and every folder ComfyUI has had for them.
const KINDS: [(&str, &[&str]); 7] = [
    ("diffusion_models", &["diffusion_models", "unet"]),
    ("text_encoders", &["text_encoders", "clip"]),
    ("vae", &["vae"]),
    ("loras", &["loras"]),
    ("clip_vision", &["clip_vision"]),
    ("background_removal", &["background_removal"]),
    ("sharp", &["sharp"]), // not one of ComfyUI's own; scripts/setup-sharp.sh
];
/// Where ComfyUI usually is, in the home folder. The second is where its own command, comfy-cli, puts it.
const USUAL: [&str; 3] = ["ComfyUI", "comfy/ComfyUI", "Documents/ComfyUI"];
const LIST: &str = "models/folders.txt";
const CHOICE: &str = "models/comfyui.txt";
const VARIABLE: &str = "MAIN_COMFY_MODELS";

/// One at a time: two requests would write the same files.
static WRITING: Mutex<()> = Mutex::new(());

type Folder = (&'static str, PathBuf);

/// The user's ComfyUI, as the page shows it.
#[derive(Debug, Default, Serialize)]
pub struct Theirs {
    /// The place in use, or the one that was named and has a problem.
    pub place: Option<PathBuf>,
    /// Named by the user, not found in a usual place.
    pub chosen: bool,
    /// Named by `MAIN_COMFY_MODELS`, which goes before a choice in the page.
    pub fixed: bool,
    pub problem: Option<String>,
    #[serde(skip)]
    pub folders: Vec<Folder>,
}

/// What the computer says about it, so that tests can say something else.
struct Computer {
    home: Option<PathBuf>,
    named: Option<String>,
    /// Anazurie, a sister project with models of the same kind, when it is next to this one.
    anazurie: PathBuf,
}

impl Computer {
    fn new(root: &Path) -> Computer {
        let variable = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        Computer {
            home: std::env::home_dir(),
            named: variable(VARIABLE),
            anazurie: variable("ANAZURIE_MODELS").map_or_else(|| root.join("../3DStudio/models/comfy"), PathBuf::from),
        }
    }
}

/// The user's ComfyUI as it is right now.
pub fn theirs(root: &Path) -> Theirs {
    look(root, &Computer::new(root))
}

/// Write the list of folders again: a ComfyUI may be new, or a disk connected. Gives back the user's ComfyUI.
pub fn refresh(root: &Path) -> Result<Theirs, String> {
    let _one = WRITING.lock().unwrap_or_else(PoisonError::into_inner);
    refresh_on(root, &Computer::new(root))
}

/// Use the ComfyUI at `place` from now on; with an empty one, look in the usual places again.
pub fn choose(root: &Path, place: &str) -> Result<Theirs, String> {
    let _one = WRITING.lock().unwrap_or_else(PoisonError::into_inner);
    choose_on(root, place, &Computer::new(root))
}

fn look(root: &Path, computer: &Computer) -> Theirs {
    let chosen = std::fs::read_to_string(root.join(CHOICE)).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty());
    let fixed = computer.named.is_some();
    if let Some(named) = computer.named.clone().or(chosen) {
        let found = absolute(&named, computer).and_then(|place| search(&place, computer));
        return match found {
            Ok((folders, problem)) => Theirs { place: Some(named.into()), chosen: true, fixed, problem, folders },
            Err(problem) => Theirs { place: Some(named.into()), chosen: true, fixed, problem: Some(problem), folders: Vec::new() },
        };
    }
    let usual = computer.home.iter().flat_map(|home| USUAL.iter().map(|name| home.join(name)));
    usual
        .filter_map(|place| search(&place, computer).ok().map(|(folders, problem)| Theirs { place: Some(place), problem, folders, ..Theirs::default() }))
        .next()
        .unwrap_or_default()
}

fn disk_is_there(root: &Path) -> Result<(), String> {
    let models = root.join("models");
    if models.is_symlink() && !models.exists() {
        let to = std::fs::read_link(&models).unwrap_or_default();
        return Err(format!("the folder of the models, {}, is not there. Is its disk connected?", to.display()));
    }
    Ok(())
}

fn refresh_on(root: &Path, computer: &Computer) -> Result<Theirs, String> {
    disk_is_there(root)?;
    let theirs = look(root, computer);
    let mut text = String::from("# Written by Selenarie at every start: where else it looks for model files. It only reads there.\n");
    let mut seen: BTreeSet<Folder> = in_models(&root.join("models/comfy")).into_iter().map(real).collect();
    for folder in in_models(&computer.anazurie).into_iter().map(real).chain(theirs.folders.iter().cloned()) {
        // One folder can be reached in several ways, and a line can hold only one.
        if seen.insert(real(folder.clone())) && !folder.1.to_string_lossy().contains(['\n', '\r']) {
            text += &format!("{}: {}\n", folder.0, folder.1.display());
        }
    }
    replace(&root.join(LIST), &text)?;
    Ok(theirs)
}

fn choose_on(root: &Path, place: &str, computer: &Computer) -> Result<Theirs, String> {
    if let Some(named) = &computer.named {
        return Err(format!("Selenarie was started with {VARIABLE}={named}, which goes first. Start it without that to choose here."));
    }
    disk_is_there(root)?;
    // As copied from a terminal or a file manager.
    let place = place.trim();
    let place = ['"', '\''].iter().find_map(|q| place.strip_prefix(*q)?.strip_suffix(*q)).unwrap_or(place).trim();
    let file = root.join(CHOICE);
    if place.is_empty() {
        if let Err(e) = std::fs::remove_file(&file)
            && e.kind() != std::io::ErrorKind::NotFound {
                return Err(format!("{}: {e}", file.display()));
            }
    } else {
        if place.contains(['\n', '\r']) {
            return Err("Give one folder.".into());
        }
        let place = absolute(place, computer)?;
        search(&place, computer)?;
        replace(&file, &format!("{}\n", place.display()))?;
    }
    refresh_on(root, computer)
}

/// Write a file in one go, and only when it changes: a running step may be reading it.
fn replace(file: &Path, text: &str) -> Result<(), String> {
    if std::fs::read_to_string(file).is_ok_and(|now| now == text) {
        return Ok(());
    }
    let part = file.with_extension(format!("{}.part", std::process::id()));
    std::fs::create_dir_all(file.parent().unwrap_or(file))
        .and_then(|_| std::fs::write(&part, text))
        .and_then(|_| std::fs::rename(&part, file))
        .map_err(|e| format!("could not write {}: {e}", file.display()))
}

fn absolute(place: &str, computer: &Computer) -> Result<PathBuf, String> {
    let place = from_home(place, computer);
    if place.is_absolute() { Ok(place) } else { Err(format!("Give the whole path of the folder, beginning with / or ~/, not {:?}.", place.display().to_string())) }
}

fn from_home(place: &str, computer: &Computer) -> PathBuf {
    match (place.strip_prefix('~'), &computer.home) {
        (Some(""), Some(home)) => home.clone(),
        (Some(rest), Some(home)) if rest.starts_with('/') => home.join(rest.trim_start_matches('/')),
        _ => place.into(),
    }
}

fn real((kind, folder): Folder) -> Folder {
    (kind, folder.canonicalize().unwrap_or(folder))
}

/// The folders for each kind of model in a `models` folder.
fn in_models(models: &Path) -> Vec<Folder> {
    let all = KINDS.iter().flat_map(|(kind, names)| names.iter().map(move |name| (*kind, models.join(name))));
    all.filter(|(_, folder)| folder.is_dir()).collect()
}

/// The model folders of the ComfyUI at `place`: its own folder, its `models` folder, or a file that lists more folders,
/// such as its `extra_model_paths.yaml`. That file is also read when it is where ComfyUI looks for it.
/// With what is wrong with the file, when the rest can be used all the same.
fn search(place: &Path, computer: &Computer) -> Result<(Vec<Folder>, Option<String>), String> {
    if place.is_file() {
        if !place.extension().is_some_and(|e| e == "yaml" || e == "yml") {
            return Err(format!("{} is a file. Give the folder of your ComfyUI.", place.display()));
        }
        let folders = listed(place, computer)?;
        return if folders.is_empty() { Err(format!("{} names no folder with models that Selenarie could use.", place.display())) } else { Ok((folders, None)) };
    }
    if !place.is_dir() {
        return Err(format!("{} is not there. If it is on another disk, is that connected?", place.display()));
    }
    let mut folders = in_models(place);
    let comfy = if folders.is_empty() {
        folders = in_models(&place.join("models"));
        Some(place)
    } else {
        place.parent()
    };
    let mut problem = None;
    if let Some(file) = comfy.map(|c| c.join("extra_model_paths.yaml")).filter(|f| f.is_file()) {
        match listed(&file, computer) {
            Ok(more) => folders.extend(more),
            Err(why) => problem = Some(why),
        }
    }
    if folders.is_empty() {
        return Err(problem.unwrap_or_else(|| {
            format!("{} does not look like a ComfyUI: there is no folder such as models/diffusion_models or models/vae in it.", place.display())
        }));
    }
    Ok((folders, problem))
}

/// The folders named in one of ComfyUI's `extra_model_paths.yaml`, read as ComfyUI reads it (utils/extra_config.py).
fn listed(file: &Path, computer: &Computer) -> Result<Vec<Folder>, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{} could not be read: {e}", file.display()))?;
    let mut tree = Tree::default();
    Parser::new_from_str(text.trim_start_matches('\u{feff}')).load(&mut tree, false).map_err(|e| format!("{} could not be read: {e}", file.display()))?;
    let here = file.parent().unwrap_or(Path::new("/"));
    let mut out = Vec::new();
    for section in tree.sections() {
        let text = |key: &str| section.get(key).and_then(|v| if let Node::Text(text) = &*v { Some(text.clone()) } else { None });
        let base = text("base_path").map_or_else(|| here.to_path_buf(), |base| here.join(from_home(&with_variables(&base), computer)));
        for (kind, names) in KINDS {
            for name in names {
                let lines = text(name).unwrap_or_default();
                let lines = lines.lines().map(str::trim).filter(|l| !l.is_empty());
                out.extend(lines.map(|line| (kind, tidy(&base.join(line)))).filter(|(_, folder)| folder.is_dir()));
            }
        }
    }
    Ok(out)
}

/// Without `.` and `..`, also after a folder that is not there; Python's `normpath`.
fn tidy(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::ParentDir => drop(out.pop()),
            Component::CurDir => {}
            part => out.push(part),
        }
    }
    out
}

/// YAML as ComfyUI's reader understands it: of two entries with one name the last counts, and `<<` brings in the entries
/// of another section. The ready-made reader of yaml-rust2 refuses the first and leaves out the second.
#[derive(Debug)]
enum Node {
    Text(String),
    List(Vec<Rc<Node>>),
    Map(Vec<(Rc<Node>, Rc<Node>)>),
}

impl Node {
    fn is(&self, name: &str) -> bool {
        matches!(self, Node::Text(text) if text == name)
    }

    fn get(&self, name: &str) -> Option<Rc<Node>> {
        let Node::Map(entries) = self else { return None };
        let own = |name: &str| entries.iter().rev().find(|(key, _)| key.is(name)).map(|(_, value)| value.clone());
        own(name).or_else(|| match &*own("<<")? {
            Node::List(all) => all.iter().find_map(|n| n.get(name)),
            one => one.get(name),
        })
    }
}

#[derive(Default)]
struct Tree {
    /// What is being read: the anchor, whether it is a map, and what is in it so far.
    open: Vec<(usize, bool, Vec<Rc<Node>>)>,
    named: HashMap<usize, Rc<Node>>,
    whole: Option<Rc<Node>>,
}

impl Tree {
    fn add(&mut self, anchor: usize, node: Rc<Node>) {
        if anchor > 0 {
            self.named.insert(anchor, node.clone());
        }
        match self.open.last_mut() {
            Some((_, _, inside)) => inside.push(node),
            None => self.whole = Some(node),
        }
    }

    fn sections(&self) -> Vec<Rc<Node>> {
        let Some(Node::Map(entries)) = self.whole.as_deref() else { return Vec::new() };
        let last = entries.iter().enumerate().filter(|(i, (key, _))| !matches!(&**key, Node::Text(name) if entries[i + 1..].iter().any(|(k, _)| k.is(name))));
        last.map(|(_, (_, section))| section.clone()).collect()
    }
}

impl EventReceiver for Tree {
    fn on_event(&mut self, event: Event) {
        match event {
            Event::Scalar(text, _, anchor, _) => self.add(anchor, Rc::new(Node::Text(text))),
            Event::Alias(anchor) => {
                let node = self.named.get(&anchor).cloned().unwrap_or_else(|| Rc::new(Node::List(Vec::new())));
                self.add(0, node);
            }
            Event::SequenceStart(anchor, _) => self.open.push((anchor, false, Vec::new())),
            Event::MappingStart(anchor, _) => self.open.push((anchor, true, Vec::new())),
            Event::SequenceEnd | Event::MappingEnd => {
                if let Some((anchor, map, inside)) = self.open.pop() {
                    let node = if map { Node::Map(inside.as_chunks().0.iter().map(|[key, value]| (key.clone(), value.clone())).collect()) } else { Node::List(inside) };
                    self.add(anchor, Rc::new(node));
                }
            }
            _ => {}
        }
    }
}

/// `$NAME` and `${NAME}` replaced by what they stand for, as Python's `expandvars` does; unknown ones stay.
fn with_variables(text: &str) -> String {
    let (mut out, mut rest) = (String::new(), text);
    while let Some(at) = rest.find('$') {
        out += &rest[..at];
        let after = &rest[at + 1..];
        let (name, length) = match after.strip_prefix('{').and_then(|inner| inner.split_once('}')) {
            Some((name, _)) => (name, name.len() + 2),
            None => {
                let end = after.find(|c: char| !c.is_ascii_alphanumeric() && c != '_').unwrap_or(after.len());
                (&after[..end], end)
            }
        };
        match std::env::var(name).ok().filter(|_| !name.is_empty()) {
            Some(value) => out += &value,
            None => out += &rest[at..at + 1 + length],
        }
        rest = &after[length..];
    }
    out + rest
}

/// The names of the model files Selenarie could use that are in the user's ComfyUI.
pub fn found(theirs: &Theirs, models: &[Model]) -> BTreeSet<String> {
    let items = models.iter().flat_map(|m| &m.files).flat_map(|spec| manifest::shared_files(spec));
    items
        .filter(|(kind, name)| theirs.folders.iter().any(|(k, folder)| k == kind && manifest::find_file(folder, name, manifest::DEPTH)))
        .map(|(_, name)| name.to_string())
        .collect()
}

/// `studio models folder`: choose a place when one is given, then say how things stand.
pub fn show(root: &Path, models: &[Model], place: Option<&str>) -> Result<(), String> {
    let theirs = match place {
        Some(place) => choose(root, if place == "auto" { "" } else { place })?,
        None => theirs(root),
    };
    match &theirs.place {
        Some(place) => term::print(&format!("{} {}", term::bold(&place.display().to_string()), term::dim(if theirs.chosen { "(chosen)" } else { "(found by itself)" }))),
        None => term::print("No ComfyUI was found in the usual places. `scripts/studio.sh models folder <its folder>` names one."),
    }
    if let Some(problem) = &theirs.problem {
        term::print(&format!("  {}", term::yellow(problem)));
    }
    let files = found(&theirs, models);
    if theirs.place.is_some() {
        term::print(&format!("  {}", if files.is_empty() { "None of the model files Selenarie uses are in it.".into() } else { format!("Used from there when Selenarie has no copy of its own: {}", files.into_iter().collect::<Vec<_>>().join(", ")) }));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Place(PathBuf);

    impl Place {
        fn new(name: &str) -> Place {
            let dir = std::env::temp_dir().join(format!("studio-folders-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(dir.join("studio/models/comfy/vae")).unwrap();
            std::fs::create_dir_all(dir.join("home")).unwrap();
            Place(dir.canonicalize().unwrap())
        }
        fn root(&self) -> PathBuf {
            self.0.join("studio")
        }
        fn computer(&self) -> Computer {
            Computer { home: Some(self.0.join("home")), named: None, anazurie: self.0.join("3DStudio/models/comfy") }
        }
        fn folder(&self, path: &str) -> PathBuf {
            let dir = self.0.join(path);
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }
        fn file(&self, path: &str, text: &str) {
            let file = self.0.join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, text).unwrap();
        }
        /// The list as `kind: folder`, with the folder of the test left out.
        fn list(&self) -> Vec<String> {
            let text = std::fs::read_to_string(self.root().join(LIST)).unwrap();
            text.lines().skip(1).map(|l| l.replace(&format!("{}/", self.0.display()), "")).collect()
        }
    }

    impl Drop for Place {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_comfyui_in_a_usual_place_is_found() {
        let p = Place::new("usual");
        assert_eq!(refresh_on(&p.root(), &p.computer()).unwrap().place, None);
        assert!(p.list().is_empty());
        p.folder("home/comfy/ComfyUI/models/unet");
        p.folder("3DStudio/models/comfy/vae");
        let theirs = refresh_on(&p.root(), &p.computer()).unwrap();
        assert_eq!(theirs.place, Some(p.0.join("home/comfy/ComfyUI")));
        assert!(!theirs.chosen && theirs.problem.is_none());
        assert_eq!(p.list(), ["vae: 3DStudio/models/comfy/vae", "diffusion_models: home/comfy/ComfyUI/models/unet"]);
    }

    #[test]
    fn a_choice_can_be_the_comfyui_or_its_models_and_can_be_taken_back() {
        let p = Place::new("choice");
        p.folder("home/ComfyUI/models/vae");
        p.folder("home/other disk/ComfyUI/models/clip");
        for given in ["~/other disk/ComfyUI", " '~/other disk/ComfyUI/' ", "~/other disk/ComfyUI/models"] {
            let theirs = choose_on(&p.root(), given, &p.computer()).unwrap();
            assert!(theirs.chosen, "{given}");
            assert_eq!(p.list(), ["text_encoders: home/other disk/ComfyUI/models/clip"], "{given}");
        }
        assert!(look(&p.root(), &p.computer()).chosen, "it is kept");
        assert!(!choose_on(&p.root(), "  ", &p.computer()).unwrap().chosen);
        assert_eq!(p.list(), ["vae: home/ComfyUI/models/vae"]);
        assert!(choose_on(&p.root(), "", &p.computer()).is_ok(), "nothing to take back is no problem");
    }

    #[test]
    fn what_is_no_comfyui_is_refused_and_changes_nothing() {
        let p = Place::new("refused");
        p.folder("home/ComfyUI/models/vae");
        p.folder("home/pictures");
        p.file("home/a.txt", "x");
        choose_on(&p.root(), "~/ComfyUI", &p.computer()).unwrap();
        for (given, why) in [("~/pictures", "does not look like"), ("~/gone", "is not there"), ("ComfyUI", "whole path"), ("~/a.txt", "is a file"), ("/a\n/b", "one folder")] {
            let said = choose_on(&p.root(), given, &p.computer()).unwrap_err();
            assert!(said.contains(why), "{given}: {said}");
        }
        assert_eq!(p.list(), ["vae: home/ComfyUI/models/vae"]);
    }

    #[test]
    fn a_choice_that_is_gone_is_said_and_kept() {
        let p = Place::new("gone");
        let disk = p.folder("disk/ComfyUI/models/vae");
        p.folder("home/ComfyUI/models/vae");
        choose_on(&p.root(), &p.0.join("disk/ComfyUI").display().to_string(), &p.computer()).unwrap();
        std::fs::remove_dir_all(p.0.join("disk")).unwrap();
        let theirs = refresh_on(&p.root(), &p.computer()).unwrap();
        assert!(theirs.problem.unwrap().contains("is that connected"));
        assert!(p.list().is_empty(), "another ComfyUI is not used in its place");
        std::fs::create_dir_all(disk).unwrap();
        assert!(refresh_on(&p.root(), &p.computer()).unwrap().problem.is_none());
        assert_eq!(p.list(), ["vae: disk/ComfyUI/models/vae"]);
    }

    #[test]
    fn the_variable_goes_first() {
        let p = Place::new("variable");
        p.folder("home/ComfyUI/models/vae");
        p.folder("named/loras");
        let computer = Computer { named: Some(p.0.join("named").display().to_string()), ..p.computer() };
        assert!(refresh_on(&p.root(), &computer).unwrap().fixed);
        assert_eq!(p.list(), ["loras: named/loras"]);
        assert!(choose_on(&p.root(), "~/ComfyUI", &computer).unwrap_err().contains(VARIABLE));
    }

    #[test]
    fn the_extra_folders_of_comfyui_count_too() {
        let p = Place::new("extra");
        for dir in ["home/ComfyUI/models/vae", "big/models/vae", "big/models/a", "big/models/b", "big/abs", "home/sd/VAE", "home/ComfyUI/near/clip"] {
            p.folder(dir);
        }
        let root = p.0.display();
        p.file(
            "home/ComfyUI/extra_model_paths.yaml",
            &format!(
                "# a note\ncomfyui:\n    base_path: {root}/big/models/\n    is_default: true\n    checkpoints: a\n    vae: vae/\n    custom_nodes: b\n    \
                 unet: |\n        a\n        b\n        gone\n\n    loras: {root}/big/abs\nempty:\na1111:\n    base_path: ~/sd\n    vae: VAE\n\
                 near:\n    clip: near/clip\nodd:\n    base_path: near\n    text_encoders: clip\n    vae: [1, 2]\n"
            ),
        );
        let theirs = refresh_on(&p.root(), &p.computer()).unwrap();
        assert_eq!(theirs.problem, None);
        assert_eq!(
            p.list(),
            [
                "vae: home/ComfyUI/models/vae",
                "diffusion_models: big/models/a",
                "diffusion_models: big/models/b",
                "vae: big/models/vae",
                "loras: big/abs",
                "vae: home/sd/VAE",
                "text_encoders: home/ComfyUI/near/clip",
            ]
        );
        // The file by itself, for those who start ComfyUI with one that is somewhere else.
        let file = p.0.join("home/ComfyUI/extra_model_paths.yaml").display().to_string();
        choose_on(&p.root(), &file, &p.computer()).unwrap();
        assert_eq!(p.list().len(), 6);
    }

    #[test]
    fn extra_folders_are_read_as_comfyui_reads_them() {
        let p = Place::new("yaml");
        for dir in ["home/ComfyUI/models/vae", "big/vae", "big/loras", "big/old", "big/clip"] {
            p.folder(dir);
        }
        let root = p.0.display();
        for (text, more) in [
            (format!("a:\n  base_path: {root}/big\n  loras: old\n  loras: loras\n"), vec!["loras: big/loras"]),
            (format!("a:\n  loras: {root}/big/old\na:\n  vae: {root}/big/vae\n"), vec!["vae: big/vae"]),
            (format!("a: &a\n  base_path: {root}/big\n  vae: vae\nb:\n  <<: *a\n  loras: loras\n"), vec!["vae: big/vae", "loras: big/loras"]),
            (format!("a: &a {{base_path: {root}/big}}\nb:\n  <<: [*a]\n  clip: clip\n"), vec!["text_encoders: big/clip"]),
            (format!("a:\n  base_path: {root}/big/gone/..\n  vae: gone/../vae\n"), vec!["vae: big/vae"]),
        ] {
            p.file("home/ComfyUI/extra_model_paths.yaml", &text);
            assert_eq!(refresh_on(&p.root(), &p.computer()).unwrap().problem, None, "{text}");
            assert_eq!(p.list()[1..], more, "{text}");
        }
    }

    #[test]
    fn a_broken_list_of_extra_folders_is_said_and_the_rest_is_used() {
        let p = Place::new("broken");
        p.folder("home/ComfyUI/models/vae");
        for text in ["a: [", "a:\n  b: 1\n c: 2\n"] {
            p.file("home/ComfyUI/extra_model_paths.yaml", text);
            let theirs = refresh_on(&p.root(), &p.computer()).unwrap();
            assert!(theirs.problem.unwrap().contains("extra_model_paths.yaml could not be read"));
            assert_eq!(p.list(), ["vae: home/ComfyUI/models/vae"]);
        }
        for text in ["", "# all of it a note\n", "just words\n"] {
            p.file("home/ComfyUI/extra_model_paths.yaml", text);
            assert_eq!(refresh_on(&p.root(), &p.computer()).unwrap().problem, None);
        }
    }

    #[test]
    fn our_own_folder_and_doubles_are_left_out() {
        let p = Place::new("doubles");
        p.folder("home/ComfyUI");
        std::os::unix::fs::symlink(p.root().join("models/comfy"), p.0.join("home/ComfyUI/models")).unwrap();
        refresh_on(&p.root(), &p.computer()).unwrap();
        assert!(p.list().is_empty());
        std::fs::remove_file(p.0.join("home/ComfyUI/models")).unwrap();
        p.folder("home/ComfyUI/models/text_encoders");
        std::os::unix::fs::symlink("text_encoders", p.0.join("home/ComfyUI/models/clip")).unwrap();
        refresh_on(&p.root(), &p.computer()).unwrap();
        assert_eq!(p.list(), ["text_encoders: home/ComfyUI/models/text_encoders"]);
    }

    #[test]
    fn a_models_folder_whose_disk_is_missing_is_said() {
        let p = Place::new("dangling");
        std::fs::remove_dir_all(p.root().join("models")).unwrap();
        std::os::unix::fs::symlink("/gone/models", p.root().join("models")).unwrap();
        assert!(refresh_on(&p.root(), &p.computer()).unwrap_err().contains("/gone/models"));
        p.folder("home/ComfyUI/models/vae");
        assert!(choose_on(&p.root(), "~/ComfyUI", &p.computer()).unwrap_err().contains("/gone/models"));
    }

    #[test]
    fn every_kind_in_the_list_of_models_is_searched() {
        let models = crate::models::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap();
        let kinds: BTreeSet<&str> = models.iter().flat_map(|m| &m.files).flat_map(|f| manifest::shared_files(f)).map(|(kind, _)| kind).collect();
        assert!(kinds.len() > 3 && kinds.iter().all(|k| KINDS.iter().any(|(kind, _)| kind == k)), "{kinds:?}");
    }

    #[test]
    fn variables_are_replaced_as_python_does() {
        let home = std::env::var("PATH").unwrap();
        assert_eq!(with_variables("a/$PATH/b"), format!("a/{home}/b"));
        assert_eq!(with_variables("${PATH}é"), format!("{home}é"));
        for same in ["$", "a$", "$/x", "${", "${}", "$NOT_SET_HERE/x", "${NOT_SET_HERE}/x", "plain"] {
            assert_eq!(with_variables(same), same);
        }
    }
}
