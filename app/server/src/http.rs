//! Local HTTP API and static UI. Bound to 127.0.0.1 only.
//!
//! Every request must (1) name this server in its Host header, which blocks
//! DNS-rebinding, (2) come from this server's own pages if it carries an
//! Origin, and (3) present the session token, as a cookie or a Bearer header.

use std::collections::BTreeSet;
use std::convert::Infallible;
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::multipart::Field;
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncReadExt, AsyncSeekExt, AsyncWriteExt};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::{Stream, StreamExt};
use tokio_util::io::ReaderStream;

use crate::jobs::{self, Hub, Job, Upload};
use crate::manifest::is_safe_relative;
use crate::models::{self, Shelf};
use crate::{downloads, folders};

pub struct App {
    pub hub: Arc<Hub>,
    pub token: String,
    pub port: u16,
}

type ApiError = (StatusCode, String);
type Shared = State<Arc<App>>;

// Its own name: cookies are shared between ports, and Anazurie may be running as well.
const COOKIE: &str = "selenarie_token";
const CSP: &str = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; media-src 'self' blob:; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; \
                   connect-src 'self' blob: data:; worker-src 'self' blob:; object-src 'none'; \
                   base-uri 'none'; frame-ancestors 'none'; form-action 'self'";

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/api/stages", get(stages))
        .route("/api/presets", get(presets))
        .route("/api/models", get(list_models).post(choose_models))
        .route("/api/models/folder", post(choose_folder))
        .route("/api/models/progress", get(download_progress))
        .route("/api/models/stop", post(stop_download))
        .route("/api/events", get(events))
        .route("/api/jobs", get(list_jobs).post(create_job).layer(DefaultBodyLimit::max(4200 * 1024 * 1024)))
        .route("/api/disk", get(disk))
        .route("/api/slim", post(slim_all))
        .route("/api/jobs/{id}", get(get_job).delete(delete_job).patch(rename_job))
        .route("/api/jobs/{id}/slim", post(slim_job))
        .route("/api/jobs/{id}/cancel", post(cancel_job))
        .route("/api/jobs/{id}/run", post(rerun_job))
        .route("/api/jobs/{id}/video", post(add_video).layer(DefaultBodyLimit::max(1100 * 1024 * 1024)))
        .route("/api/jobs/{id}/continue", post(continue_job))
        .route("/api/jobs/{id}/previous", post(swap_job))
        .route("/api/jobs/{id}/files/{*path}", get(job_file))
        .fallback(get(static_file))
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app)
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn cookie_value<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|pair| pair.trim().split_once('='))
        .find(|(k, _)| *k == name)
        .map(|(_, v)| v)
}

/// Why a request is refused, or None when it may proceed.
pub fn refusal(headers: &HeaderMap, port: u16, token: &str) -> Option<(StatusCode, &'static str)> {
    let hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    let host = headers.get(header::HOST).and_then(|v| v.to_str().ok()).unwrap_or("");
    if !hosts.iter().any(|h| h == host) {
        return Some((StatusCode::FORBIDDEN, "This server only answers to its own local address."));
    }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let origin = origin.to_str().unwrap_or("");
        if !hosts.iter().any(|h| origin.strip_prefix("http://") == Some(h.as_str())) {
            return Some((StatusCode::FORBIDDEN, "Requests from other sites are not accepted."));
        }
    }
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let presented = bearer.or_else(|| cookie_value(headers, COOKIE)).unwrap_or("");
    if !constant_time_eq(presented.as_bytes(), token.as_bytes()) {
        return Some((StatusCode::UNAUTHORIZED, "Open the link printed in the terminal where Selenarie was started."));
    }
    None
}

async fn guard(State(app): Shared, request: Request, next: Next) -> Response {
    // First visit: the printed link carries the token; move it into a cookie
    // so it does not stay in the address bar or in links.
    if request.method() == Method::GET && request.uri().path() == "/" {
        let given = request.uri().query().and_then(|q| q.split('&').find_map(|p| p.strip_prefix("token=")));
        if let Some(given) = given {
            let mut probe = request.headers().clone();
            probe.remove(header::AUTHORIZATION);
            probe.remove(header::COOKIE);
            if let Ok(v) = HeaderValue::from_str(&format!("Bearer {given}")) {
                probe.insert(header::AUTHORIZATION, v);
            }
            if refusal(&probe, app.port, &app.token).is_none() {
                let cookie = format!("{COOKIE}={}; HttpOnly; SameSite=Strict; Path=/", app.token);
                return (StatusCode::SEE_OTHER, [(header::SET_COOKIE, cookie), (header::LOCATION, "/".to_string())]).into_response();
            }
        }
    }
    if let Some((status, why)) = refusal(request.headers(), app.port, &app.token) {
        return (status, why).into_response();
    }
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert("x-content-type-options", HeaderValue::from_static("nosniff"));
    headers.insert("referrer-policy", HeaderValue::from_static("no-referrer"));
    headers.insert("content-security-policy", HeaderValue::from_static(CSP));
    headers.entry(header::CACHE_CONTROL).or_insert(HeaderValue::from_static("no-store"));
    response
}

fn bad(why: impl Into<String>) -> ApiError {
    (StatusCode::BAD_REQUEST, why.into())
}

fn not_found() -> ApiError {
    (StatusCode::NOT_FOUND, "Not found.".into())
}

async fn stages(State(app): Shared) -> Json<Value> {
    // With each stage, the choices that cannot be used on this computer right now, and why.
    let shelf = Shelf::open(&app.hub.root, &app.hub.models);
    Json(app.hub.manifests.iter().map(|m| {
        let mut v = json!(m);
        v["unavailable"] = json!(shelf.unavailable(m));
        v
    }).collect())
}

/// Every model, with what is chosen, accepted and on this computer.
async fn list_models(State(app): Shared) -> Result<Json<Value>, ApiError> {
    let hub = app.hub.clone();
    let list = tokio::task::spawn_blocking(move || models::overview(&hub.root, &hub.models)).await.map_err(|e| bad(e.to_string()))?;
    list.map(Json).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
}

#[derive(Deserialize)]
struct Choice {
    /// Ids of the models to use from now on.
    using: BTreeSet<String>,
    /// Ids of the non-commercial models whose licence the user accepted just now.
    #[serde(default)]
    accept: BTreeSet<String>,
}

/// Keep the choice, and fetch what is missing of it.
async fn choose_models(State(app): Shared, Json(body): Json<Choice>) -> Result<Json<Value>, ApiError> {
    if app.hub.downloads.stopping() {
        return Err((StatusCode::CONFLICT, "The download is just being stopped. Try again in a moment.".into()));
    }
    models::save_choice(&app.hub.root, &app.hub.models, &body.using, &body.accept).map_err(bad)?;
    downloads::start(&app.hub);
    Ok(Json(json!(app.hub.downloads.state())))
}

#[derive(Deserialize)]
struct Folder {
    /// Empty to look for a ComfyUI in the usual places.
    folder: String,
}

/// Look for model files in this ComfyUI from now on. Answers with the list of models, more of which may now be there.
async fn choose_folder(State(app): Shared, Json(body): Json<Folder>) -> Result<Json<Value>, ApiError> {
    let hub = app.hub.clone();
    let list = tokio::task::spawn_blocking(move || {
        folders::choose(&hub.root, &body.folder)?;
        models::overview(&hub.root, &hub.models)
    });
    list.await.map_err(|e| bad(e.to_string()))?.map(Json).map_err(bad)
}

async fn download_progress(State(app): Shared) -> Json<Value> {
    Json(json!(app.hub.downloads.state()))
}

async fn stop_download(State(app): Shared) -> StatusCode {
    app.hub.downloads.stop();
    StatusCode::NO_CONTENT
}

async fn presets(State(app): Shared) -> Json<Value> {
    Json(json!(app.hub.presets))
}

async fn list_jobs(State(app): Shared) -> Json<Vec<Job>> {
    Json(app.hub.list())
}

async fn get_job(State(app): Shared, Path(id): Path<String>) -> Result<Json<Job>, ApiError> {
    app.hub.get(&id).map(Json).ok_or_else(not_found)
}

async fn cancel_job(State(app): Shared, Path(id): Path<String>) -> Result<StatusCode, ApiError> {
    app.hub.cancel(&id).map(|_| StatusCode::NO_CONTENT).map_err(|e| (StatusCode::CONFLICT, e))
}

async fn delete_job(State(app): Shared, Path(id): Path<String>) -> Result<StatusCode, ApiError> {
    app.hub.delete(&id).map(|_| StatusCode::NO_CONTENT).map_err(|e| (StatusCode::CONFLICT, e))
}

#[derive(Deserialize, Default)]
struct Continue {
    /// Optional choices made while looking at the result, keyed by stage.
    #[serde(default)]
    params: Option<Map<String, Value>>,
}

async fn continue_job(State(app): Shared, Path(id): Path<String>, body: Option<Json<Continue>>) -> Result<Json<Job>, ApiError> {
    let job = app.hub.get(&id).ok_or_else(not_found)?;
    if job.status != crate::jobs::Status::Review {
        return Err((StatusCode::CONFLICT, "the job is not waiting for review".into()));
    }
    let mut whole = Map::new();
    for (stage, changes) in body.and_then(|b| b.0.params).iter().flatten() {
        let changes = changes.as_object().ok_or_else(|| bad(format!("{stage}: settings must be an object")))?;
        // Laid over what the job already has, so one choice does not reset the rest.
        let mut settings = job.params.get(stage).and_then(Value::as_object).cloned().unwrap_or_default();
        settings.extend(changes.clone());
        whole.insert(stage.clone(), Value::Object(settings));
    }
    app.hub.change_params(&id, &whole).map_err(bad)?;
    app.hub.resume(&id).map_err(|e| (StatusCode::CONFLICT, e))?;
    app.hub.get(&id).map(Json).ok_or_else(not_found)
}

#[derive(Deserialize)]
struct Rename {
    name: String,
}

async fn rename_job(State(app): Shared, Path(id): Path<String>, Json(body): Json<Rename>) -> Result<Json<Job>, ApiError> {
    if app.hub.get(&id).is_none() {
        return Err(not_found());
    }
    app.hub.rename(&id, &body.name).map_err(bad)?;
    app.hub.get(&id).map(Json).ok_or_else(not_found)
}

async fn slim_job(State(app): Shared, Path(id): Path<String>) -> Result<Json<Value>, ApiError> {
    if app.hub.get(&id).is_none() {
        return Err(not_found());
    }
    let freed = app.hub.slim(&id).map_err(|e| (StatusCode::CONFLICT, e))?;
    Ok(Json(json!({ "freed": freed })))
}

/// Free space on every job that is not in progress.
async fn slim_all(State(app): Shared) -> Json<Value> {
    let hub = app.hub.clone();
    let freed = tokio::task::spawn_blocking(move || hub.list().iter().filter_map(|j| hub.slim(&j.id).ok()).sum::<u64>()).await.unwrap_or(0);
    Json(json!({ "freed": freed }))
}

async fn disk(State(app): Shared) -> Json<Value> {
    let hub = app.hub.clone();
    let (jobs, free) = tokio::task::spawn_blocking(move || hub.disk()).await.unwrap_or_default();
    Json(json!({ "jobs": jobs, "total": jobs.values().sum::<u64>(), "free": free }))
}

#[derive(Deserialize)]
struct Rerun {
    /// First stage to run again; later stages follow.
    from: String,
    /// Optional new settings, keyed by stage.
    #[serde(default)]
    params: Option<Map<String, Value>>,
}

async fn rerun_job(State(app): Shared, Path(id): Path<String>, Json(body): Json<Rerun>) -> Result<Json<Job>, ApiError> {
    if app.hub.get(&id).is_none() {
        return Err(not_found());
    }
    app.hub.rerun(&id, &body.from, &body.params.unwrap_or_default()).map_err(|e| (StatusCode::CONFLICT, e))?;
    app.hub.get(&id).map(Json).ok_or_else(not_found)
}

/// Exchange the job's results with the version from before its last rerun.
async fn swap_job(State(app): Shared, Path(id): Path<String>) -> Result<Json<Job>, ApiError> {
    if app.hub.get(&id).is_none() {
        return Err(not_found());
    }
    app.hub.swap_previous(&id).map_err(|e| (StatusCode::CONFLICT, e))?;
    app.hub.get(&id).map(Json).ok_or_else(not_found)
}

async fn events(State(app): Shared) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let stream = BroadcastStream::new(app.hub.subscribe())
        .filter_map(|message| message.ok().map(|json| Ok(Event::default().event("job").data(json))));
    Sse::new(stream).keep_alive(KeepAlive::default())
}

/// Stream one uploaded file to its place in the job folder.
async fn save_upload(mut field: Field<'_>, kind: Upload, dir: &FsPath) -> Result<String, ApiError> {
    let given_name = field.file_name().unwrap_or("").to_string();
    let mut head: Vec<u8> = Vec::new();
    let mut file: Option<(tokio::fs::File, String)> = None;
    let mut total: u64 = 0;
    while let Some(chunk) = field.chunk().await.map_err(|e| bad(format!("upload failed: {e}")))? {
        total += chunk.len() as u64;
        if total > kind.max_bytes() {
            return Err((StatusCode::PAYLOAD_TOO_LARGE, "That file is larger than allowed.".into()));
        }
        match &mut file {
            Some((f, _)) => f.write_all(&chunk).await.map_err(|e| bad(e.to_string()))?,
            None => {
                head.extend_from_slice(&chunk);
                if head.len() >= 16 {
                    file = Some(open_target(kind, &given_name, &head, dir).await?);
                }
            }
        }
    }
    if file.is_none() && !head.is_empty() {
        file = Some(open_target(kind, &given_name, &head, dir).await?);
    }
    let (mut f, rel) = file.ok_or_else(|| bad("An uploaded file was empty."))?;
    f.flush().await.map_err(|e| bad(e.to_string()))?;
    Ok(rel)
}

async fn open_target(kind: Upload, name: &str, head: &[u8], dir: &FsPath) -> Result<(tokio::fs::File, String), ApiError> {
    let rel = kind.target(name, head).ok_or_else(|| {
        let wanted = kind.wanted();
        (StatusCode::UNSUPPORTED_MEDIA_TYPE, format!("That file is not {wanted}."))
    })?;
    let target = dir.join(&rel);
    tokio::fs::create_dir_all(target.parent().unwrap_or(dir)).await.map_err(|e| bad(e.to_string()))?;
    let mut f = tokio::fs::File::create(target).await.map_err(|e| bad(e.to_string()))?;
    f.write_all(head).await.map_err(|e| bad(e.to_string()))?;
    Ok((f, rel))
}

/// Keep a video or a recording for a job that is there already. Answers with its path, for the setting of a rerun; nothing runs yet.
async fn add_video(State(app): Shared, Path(id): Path<String>, mut form: Multipart) -> Result<Json<Value>, ApiError> {
    if app.hub.get(&id).is_none() {
        return Err(not_found());
    }
    let failed = |e: String| (StatusCode::INTERNAL_SERVER_ERROR, e);
    let field = form.next_field().await.map_err(|e| bad(format!("upload failed: {e}")))?.ok_or_else(|| bad("A video or a recording is required."))?;
    let kind = field.name().and_then(Upload::from_field).filter(|k| matches!(k, Upload::Video | Upload::Voice)).ok_or_else(|| bad("A video or a recording is required."))?;
    if !app.hub.takes(kind) {
        return Err(bad("The stage that reads such files is missing."));
    }
    // In a folder of its own until it is complete.
    let (name, part) = app.hub.new_part(&id, kind).map_err(failed)?;
    let saved = save_upload(field, kind, &part).await;
    let kept = saved.and_then(|rel| app.hub.keep_added(&id, &name, &part.join(rel)).map_err(failed));
    let _ = tokio::fs::remove_dir_all(&part).await;
    Ok(Json(json!({ "path": kept? })))
}

/// What a new job was sent with.
struct Received {
    name: String,
    params: Map<String, Value>,
    uploads: Vec<(Upload, String)>,
    prompt: Option<String>,
    review: bool,
}

async fn receive(app: &App, dir: &FsPath, form: &mut Multipart) -> Result<Received, ApiError> {
    let mut name = String::new();
    let mut review = false;
    let mut prompt: Option<String> = None;
    let mut params = Map::new();
    let mut uploads: Vec<(Upload, String)> = Vec::new();
    while let Some(field) = form.next_field().await.map_err(|e| bad(format!("upload failed: {e}")))? {
        let field_name = field.name().unwrap_or("").to_string();
        if let Some(mut kind) = Upload::from_field(&field_name) {
            if let Upload::View(n) = &mut kind {
                if !app.hub.takes_views() {
                    return Err(bad("Several photos of one object or person cannot be used here: the stage that reads them is missing."));
                }
                let before = uploads.iter().filter(|(k, _)| matches!(k, Upload::View(_))).count();
                if before == jobs::MOST_VIEWS {
                    return Err(bad(format!("At most {} photos of one object or person can be used.", jobs::MOST_VIEWS + 1)));
                }
                *n += before as u8;
            }
            if matches!(kind, Upload::Photo(_) | Upload::Walk) && !app.hub.takes_places() {
                return Err(bad("Places cannot be made here: the stage that makes them is missing."));
            }
            if let Upload::Photo(n) = &mut kind {
                let before = uploads.iter().filter(|(k, _)| matches!(k, Upload::Photo(_))).count();
                if before == jobs::MOST_PHOTOS {
                    return Err(bad(format!("At most {} photos of a place can be used.", jobs::MOST_PHOTOS)));
                }
                *n += before as u16;
            }
            if kind == Upload::Video && !app.hub.takes_videos() {
                return Err(bad("Videos cannot be used here: the stage that reads them is missing."));
            }
            if uploads.iter().any(|(k, _)| *k == kind) {
                return Err(bad(format!("{field_name} was sent twice")));
            }
            let rel = save_upload(field, kind, dir).await?;
            uploads.push((kind, rel));
        } else if field_name == "name" {
            let text = field.text().await.map_err(|e| bad(e.to_string()))?;
            name = text.trim().chars().filter(|c| !c.is_control()).take(80).collect();
        } else if field_name == "prompt" {
            if prompt.is_some() {
                return Err(bad("prompt was sent twice"));
            }
            if !app.hub.takes_prompts() {
                return Err(bad("Jobs cannot be started from a description here: the concept stage is missing."));
            }
            let text = field.text().await.map_err(|e| bad(e.to_string()))?;
            prompt = Some(jobs::clean_prompt(&text).map_err(bad)?);
        } else if field_name == "review" {
            let text = field.text().await.map_err(|e| bad(e.to_string()))?;
            review = matches!(text.trim(), "1" | "true" | "on");
        } else if field_name == "params" {
            let text = field.text().await.map_err(|e| bad(e.to_string()))?;
            let value: Value = serde_json::from_str(&text).map_err(|e| bad(format!("settings are not valid JSON: {e}")))?;
            params = app.hub.validate_params(&value).map_err(bad)?;
        } else {
            return Err(bad(format!("unexpected form field {field_name:?}")));
        }
    }
    jobs::check_start(&uploads.iter().map(|(kind, _)| *kind).collect::<Vec<_>>(), prompt.is_some()).map_err(bad)?;
    Ok(Received { name, params, uploads, prompt, review })
}

async fn create_job(State(app): Shared, mut form: Multipart) -> Result<Json<Job>, ApiError> {
    let (id, dir) = app.hub.new_job_dir().map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    match receive(&app, &dir, &mut form).await {
        Ok(Received { name, params, uploads, prompt, review }) => {
            let name = match (&prompt, name.is_empty()) {
                (_, false) => name,
                (Some(text), true) => jobs::name_from_prompt(text),
                (None, true) => "Untitled".to_string(),
            };
            app.hub.register(&id, &name, params, &uploads, prompt.as_deref(), review);
            if let Err(why) = app.hub.enqueue(&id, None, false) {
                let _ = app.hub.delete(&id); // it never started, so nothing is lost and no dead card stays behind
                return Err((StatusCode::CONFLICT, why));
            }
            app.hub.get(&id).map(Json).ok_or_else(not_found)
        }
        Err(e) => {
            let _ = tokio::fs::remove_dir_all(&dir).await;
            Err(e)
        }
    }
}

fn content_type(path: &FsPath) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") => "application/json",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("glb") => "model/gltf-binary",
        Some("wasm") => "application/wasm",
        Some("woff2") => "font/woff2",
        Some("log" | "txt") => "text/plain; charset=utf-8",
        Some("zip") => "application/zip",
        Some("mp4") => "video/mp4",
        Some("webm") => "video/webm",
        Some("mov") => "video/quicktime",
        Some("m4a") => "audio/mp4",
        Some("mp3") => "audio/mpeg",
        Some("wav") => "audio/wav",
        Some("ogg") => "audio/ogg",
        Some("flac") => "audio/flac",
        _ => "application/octet-stream",
    }
}

/// The first and last byte a Range header asks for. None: not understood (several parts, other units), so the whole file is
/// sent. An error: it lies outside the file.
fn byte_range(value: &str, size: u64) -> Option<Result<(u64, u64), ()>> {
    let (first, last) = value.strip_prefix("bytes=")?.split_once('-')?;
    let (first, last) = (first.trim(), last.trim());
    if first.is_empty() {
        let count: u64 = last.parse().ok()?;
        return Some(if count == 0 || size == 0 { Err(()) } else { Ok((size.saturating_sub(count), size - 1)) });
    }
    let first: u64 = first.parse().ok()?;
    let last = if last.is_empty() { u64::MAX } else { last.parse().ok()? };
    if last < first {
        return None;
    }
    Some(if first >= size { Err(()) } else { Ok((first, last.min(size - 1))) })
}

/// Send a file that must lie inside `base`. Symlinks that lead outside are refused.
async fn send_file(base: &FsPath, relative: &str, download: bool, asked: &HeaderMap) -> Result<Response, ApiError> {
    let relative = PathBuf::from(relative);
    if !is_safe_relative(&relative) {
        return Err(not_found());
    }
    let base = tokio::fs::canonicalize(base).await.map_err(|_| not_found())?;
    let full = tokio::fs::canonicalize(base.join(&relative)).await.map_err(|_| not_found())?;
    if !full.starts_with(&base) {
        return Err(not_found());
    }
    let mut file = tokio::fs::File::open(&full).await.map_err(|_| not_found())?;
    let meta = file.metadata().await.map_err(|_| not_found())?;
    if !meta.is_file() {
        return Err(not_found());
    }
    // The browser may keep a copy, but asks each time whether it is still the same.
    let changed = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
    let tag = format!("\"{:x}-{changed:x}\"", meta.len());
    if asked.get(header::IF_NONE_MATCH).is_some_and(|k| k.as_bytes() == tag.as_bytes()) {
        return Ok((StatusCode::NOT_MODIFIED, [(header::ETAG, tag), (header::CACHE_CONTROL, "private, no-cache".into())]).into_response());
    }
    // A part of the file, as a video player asks for when the user moves along the video. If-Range: only of this version.
    let same = asked.get(header::IF_RANGE).is_none_or(|k| k.as_bytes() == tag.as_bytes());
    let part = asked.get(header::RANGE).filter(|_| same).and_then(|v| v.to_str().ok()).and_then(|v| byte_range(v, meta.len()));
    let (status, start, length) = match part {
        Some(Ok((start, end))) => (StatusCode::PARTIAL_CONTENT, start, end - start + 1),
        Some(Err(())) => return Ok((StatusCode::RANGE_NOT_SATISFIABLE, [(header::CONTENT_RANGE, format!("bytes */{}", meta.len()))]).into_response()),
        None => (StatusCode::OK, 0, meta.len()),
    };
    file.seek(std::io::SeekFrom::Start(start)).await.map_err(|_| not_found())?;
    let mut response = Response::builder()
        .status(status)
        .header(header::ACCEPT_RANGES, "bytes")
        .header(header::ETAG, tag)
        .header(header::CACHE_CONTROL, "private, no-cache")
        .header(header::CONTENT_TYPE, content_type(&full))
        .header(header::CONTENT_LENGTH, length);
    if status == StatusCode::PARTIAL_CONTENT {
        response = response.header(header::CONTENT_RANGE, format!("bytes {start}-{}/{}", start + length - 1, meta.len()));
    }
    if download {
        let name: String = full
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("file")
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
            .collect();
        response = response.header(header::CONTENT_DISPOSITION, format!("attachment; filename=\"{name}\""));
    }
    response
        .body(Body::from_stream(ReaderStream::with_capacity(file.take(length), 1 << 20)))
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

#[derive(Deserialize)]
struct FileQuery {
    #[serde(default)]
    download: Option<String>,
}

async fn job_file(State(app): Shared, Path((id, path)): Path<(String, String)>, Query(q): Query<FileQuery>, headers: HeaderMap) -> Result<Response, ApiError> {
    let dir = app.hub.job_dir(&id).ok_or_else(not_found)?;
    send_file(&dir, &path, q.download.is_some(), &headers).await
}

async fn static_file(State(app): Shared, request: Request) -> Response {
    let dist = app.hub.root.join("app").join("ui").join("dist");
    let path = request.uri().path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    match send_file(&dist, path, false, request.headers()).await {
        Ok(response) => response,
        Err(_) if path == "index.html" => (
            StatusCode::OK,
            "Selenarie server is running, but the UI has not been built yet (app/ui/dist is missing).",
        )
            .into_response(),
        Err(e) => e.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(), HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn accepts_own_pages_with_token() {
        assert!(refusal(&headers(&[("host", "127.0.0.1:7861"), ("cookie", "a=b; selenarie_token=secret")]), 7861, "secret").is_none());
        assert!(refusal(&headers(&[("host", "localhost:7861"), ("authorization", "Bearer secret")]), 7861, "secret").is_none());
        assert!(refusal(&headers(&[("host", "127.0.0.1:7861"), ("origin", "http://127.0.0.1:7861"), ("cookie", "selenarie_token=secret")]), 7861, "secret").is_none());
    }

    #[test]
    fn refuses_wrong_host_origin_or_token() {
        let code = |h: &[(&str, &str)]| refusal(&headers(h), 7861, "secret").map(|(s, _)| s);
        assert_eq!(code(&[("host", "evil.example:7861"), ("cookie", "selenarie_token=secret")]), Some(StatusCode::FORBIDDEN));
        assert_eq!(code(&[("host", "127.0.0.1:9999"), ("cookie", "selenarie_token=secret")]), Some(StatusCode::FORBIDDEN));
        assert_eq!(code(&[("cookie", "selenarie_token=secret")]), Some(StatusCode::FORBIDDEN));
        assert_eq!(code(&[("host", "127.0.0.1:7861"), ("origin", "http://evil.example"), ("cookie", "selenarie_token=secret")]), Some(StatusCode::FORBIDDEN));
        assert_eq!(code(&[("host", "127.0.0.1:7861"), ("origin", "https://127.0.0.1:7861"), ("cookie", "selenarie_token=secret")]), Some(StatusCode::FORBIDDEN));
        assert_eq!(code(&[("host", "127.0.0.1:7861"), ("origin", "null"), ("cookie", "selenarie_token=secret")]), Some(StatusCode::FORBIDDEN));
        assert_eq!(code(&[("host", "127.0.0.1:7861")]), Some(StatusCode::UNAUTHORIZED));
        assert_eq!(code(&[("host", "127.0.0.1:7861"), ("cookie", "selenarie_token=wrong!")]), Some(StatusCode::UNAUTHORIZED));
        assert_eq!(code(&[("host", "127.0.0.1:7861"), ("cookie", "selenarie_token=")]), Some(StatusCode::UNAUTHORIZED));
    }

    #[test]
    fn ranges() {
        assert_eq!(byte_range("bytes=0-", 10), Some(Ok((0, 9))));
        assert_eq!(byte_range("bytes=2-4", 10), Some(Ok((2, 4))));
        assert_eq!(byte_range("bytes=2-400", 10), Some(Ok((2, 9))));
        assert_eq!(byte_range("bytes=-3", 10), Some(Ok((7, 9))));
        assert_eq!(byte_range("bytes=-30", 10), Some(Ok((0, 9))));
        assert_eq!(byte_range("bytes=10-", 10), Some(Err(())));
        assert_eq!(byte_range("bytes=0-", 0), Some(Err(())));
        assert_eq!(byte_range("bytes=5-2", 10), None);
        assert_eq!(byte_range("bytes=0-1,3-4", 10), None);
        assert_eq!(byte_range("lines=1-2", 10), None);
    }

    #[tokio::test]
    async fn files_cannot_escape_their_folder() {
        let base = std::env::temp_dir().join(format!("selenarie-test-{}", std::process::id()));
        let inside = base.join("job");
        std::fs::create_dir_all(&inside).unwrap();
        std::fs::write(inside.join("ok.txt"), "ok").unwrap();
        std::fs::write(base.join("secret.txt"), "secret").unwrap();
        std::os::unix::fs::symlink(base.join("secret.txt"), inside.join("link.txt")).unwrap();
        let first = send_file(&inside, "ok.txt", false, &HeaderMap::new()).await.unwrap();
        let tag = first.headers()[header::ETAG].to_str().unwrap().to_string();
        let known = headers(&[("if-none-match", &tag)]);
        let part = send_file(&inside, "ok.txt", false, &headers(&[("range", "bytes=1-")])).await.unwrap();
        assert_eq!((part.status(), part.headers()[header::CONTENT_RANGE].to_str().unwrap()), (StatusCode::PARTIAL_CONTENT, "bytes 1-1/2"));
        assert_eq!(axum::body::to_bytes(part.into_body(), 99).await.unwrap(), "k");
        let old = send_file(&inside, "ok.txt", false, &headers(&[("range", "bytes=1-"), ("if-range", "\"old\"")])).await.unwrap();
        assert_eq!(old.status(), StatusCode::OK);
        assert_eq!(send_file(&inside, "ok.txt", false, &known).await.unwrap().status(), StatusCode::NOT_MODIFIED);
        std::fs::write(inside.join("ok.txt"), "another text").unwrap();
        assert_eq!(send_file(&inside, "ok.txt", false, &known).await.unwrap().status(), StatusCode::OK);
        assert!(send_file(&inside, "../secret.txt", false, &HeaderMap::new()).await.is_err());
        assert!(send_file(&inside, "/etc/passwd", false, &HeaderMap::new()).await.is_err());
        assert!(send_file(&inside, "link.txt", false, &HeaderMap::new()).await.is_err());
        assert!(send_file(&inside, "missing.txt", false, &HeaderMap::new()).await.is_err());
        assert!(send_file(&inside, ".", false, &HeaderMap::new()).await.is_err());
        std::fs::remove_dir_all(&base).unwrap();
    }
}
