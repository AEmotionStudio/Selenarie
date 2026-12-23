//! Terminal output: colours, a status area pinned under scrolling log lines,
//! and small formatting helpers.
//!
//! Colour is on only when standard output is a terminal, `NO_COLOR` is unset
//! and `--color` does not say otherwise. The status area is drawn only on a
//! terminal; piped output gets plain lines.

use std::io::{IsTerminal, Write};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

static COLOR: AtomicBool = AtomicBool::new(false);
static LIVE: AtomicBool = AtomicBool::new(false);
/// Seconds east of UTC, for timestamps (read once from `date +%z`).
static UTC_OFFSET: AtomicI64 = AtomicI64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ColorChoice {
    Auto,
    Always,
    Never,
}

/// Decide on colour and the status area. Call once, before any output.
pub fn init(choice: ColorChoice) {
    let tty = std::io::stdout().is_terminal();
    let no_color = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
    let dumb = std::env::var("TERM").is_ok_and(|t| t == "dumb");
    let color = match choice {
        ColorChoice::Always => true,
        ColorChoice::Never => false,
        ColorChoice::Auto => tty && !no_color && !dumb,
    };
    COLOR.store(color, Ordering::Relaxed);
    LIVE.store(tty && !dumb, Ordering::Relaxed);
    UTC_OFFSET.store(local_offset().unwrap_or(0), Ordering::Relaxed);
}

pub fn color_on() -> bool {
    COLOR.load(Ordering::Relaxed)
}

fn local_offset() -> Option<i64> {
    let out = std::process::Command::new("date").arg("+%z").stderr(std::process::Stdio::null()).output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let text = text.trim();
    if text.len() != 5 {
        return None;
    }
    let sign = if text.starts_with('-') { -1 } else { 1 };
    let hours: i64 = text[1..3].parse().ok()?;
    let minutes: i64 = text[3..5].parse().ok()?;
    Some(sign * (hours * 3600 + minutes * 60))
}

/// Local wall-clock time as `HH:MM:SS`.
pub fn clock() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64) + UTC_OFFSET.load(Ordering::Relaxed);
    let day = secs.rem_euclid(86_400);
    format!("{:02}:{:02}:{:02}", day / 3600, day / 60 % 60, day % 60)
}

fn paint(code: &str, text: &str) -> String {
    if color_on() { format!("\x1b[{code}m{text}\x1b[0m") } else { text.to_string() }
}

pub fn bold(t: &str) -> String {
    paint("1", t)
}
pub fn dim(t: &str) -> String {
    paint("2", t)
}
pub fn red(t: &str) -> String {
    paint("1;31", t)
}
pub fn green(t: &str) -> String {
    paint("32", t)
}
pub fn yellow(t: &str) -> String {
    paint("33", t)
}
/// The brand colour: headings, the wordmark, the bar.
pub fn accent(t: &str) -> String {
    paint("1;36", t)
}
pub fn cyan(t: &str) -> String {
    paint("36", t)
}
pub fn magenta(t: &str) -> String {
    paint("35", t)
}
pub fn underline(t: &str) -> String {
    paint("4", t)
}

/// Width of the terminal in columns (80 when it cannot be told).
pub fn width() -> usize {
    if let Some((terminal_size::Width(w), _)) = terminal_size::terminal_size() {
        return w as usize;
    }
    std::env::var("COLUMNS").ok().and_then(|c| c.parse().ok()).filter(|&w| w > 0).unwrap_or(80)
}

/// Printed length of `text`: characters, not counting colour codes.
pub fn visible_len(text: &str) -> usize {
    let mut n = 0;
    let mut in_escape = false;
    for c in text.chars() {
        match (in_escape, c) {
            (false, '\x1b') => in_escape = true,
            (true, 'm') => in_escape = false,
            (true, _) => {}
            (false, _) => n += 1,
        }
    }
    n
}

/// Cut `text` (which may hold colour codes) to `max` printed characters.
pub fn fit(text: &str, max: usize) -> String {
    if visible_len(text) <= max {
        return text.to_string();
    }
    let mut out = String::new();
    let mut n = 0;
    let mut in_escape = false;
    for c in text.chars() {
        if in_escape {
            out.push(c);
            in_escape = c != 'm';
            continue;
        }
        if c == '\x1b' {
            in_escape = true;
            out.push(c);
            continue;
        }
        if n + 1 >= max {
            out.push('…');
            break;
        }
        out.push(c);
        n += 1;
    }
    if color_on() {
        out.push_str("\x1b[0m");
    }
    out
}

/// Pad `text` with spaces to `cols` printed characters.
pub fn pad(text: &str, cols: usize) -> String {
    let n = visible_len(text);
    if n >= cols { text.to_string() } else { format!("{text}{}", " ".repeat(cols - n)) }
}

/// A progress bar `cols` characters wide, with eighth-block precision.
pub fn bar(fraction: f64, cols: usize) -> String {
    const PARTS: [char; 8] = [' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'];
    let eighths = (fraction.clamp(0.0, 1.0) * (cols * 8) as f64).round() as usize;
    let full = eighths / 8;
    let mut filled = "█".repeat(full);
    let mut rest = cols - full;
    if full < cols && !eighths.is_multiple_of(8) {
        filled.push(PARTS[eighths % 8]);
        rest -= 1;
    }
    format!("{}{}", accent(&filled), dim(&"░".repeat(rest)))
}

/// A size in binary units (1 GB = 2³⁰ bytes), as `free -h` and nvidia-smi count.
pub fn bytes(n: u64) -> String {
    const K: f64 = 1024.0;
    let n = n as f64;
    if n >= K.powi(4) {
        format!("{:.1} TB", n / K.powi(4))
    } else if n >= K.powi(3) {
        format!("{:.1} GB", n / K.powi(3))
    } else if n >= K.powi(2) {
        format!("{:.0} MB", n / K.powi(2))
    } else {
        format!("{:.0} kB", n / K)
    }
}

pub fn duration(seconds: f64) -> String {
    let s = seconds.max(0.0).round() as u64;
    match s {
        0..60 => format!("{s} s"),
        60..3600 => format!("{} m {:02} s", s / 60, s % 60),
        _ => format!("{} h {:02} m", s / 3600, s / 60 % 60),
    }
}

/// Everything written to the terminal while the server or a job runs goes
/// through here, so log lines never tear the status area.
struct ConsoleState {
    status: Vec<String>,
    /// Lines of status now on screen.
    drawn: usize,
}

static CONSOLE: Mutex<ConsoleState> = Mutex::new(ConsoleState { status: Vec::new(), drawn: 0 });

fn console() -> std::sync::MutexGuard<'static, ConsoleState> {
    CONSOLE.lock().unwrap_or_else(|e| e.into_inner())
}

fn erase(state: &mut ConsoleState, out: &mut impl Write) {
    if state.drawn > 0 {
        // Up to the first status line, then clear to the end of the screen.
        let _ = write!(out, "\x1b[{}F\x1b[J", state.drawn);
        state.drawn = 0;
    }
}

fn draw(state: &mut ConsoleState, out: &mut impl Write) {
    if !LIVE.load(Ordering::Relaxed) {
        return;
    }
    let cols = width().saturating_sub(1).max(10);
    for line in &state.status {
        let _ = writeln!(out, "{}", fit(line, cols));
    }
    state.drawn = state.status.len();
}

/// Print lines above the status area (or plainly, when not on a terminal).
pub fn print(text: &str) {
    let mut state = console();
    let mut out = std::io::stdout().lock();
    erase(&mut state, &mut out);
    let _ = writeln!(out, "{text}");
    draw(&mut state, &mut out);
    let _ = out.flush();
}

/// A timestamped event line.
pub fn log(text: &str) {
    print(&format!("{} {text}", dim(&clock())));
}

/// An error, on standard error, keeping the status area intact.
pub fn error(text: &str) {
    let mut state = console();
    let mut out = std::io::stdout().lock();
    erase(&mut state, &mut out);
    let _ = out.flush();
    eprintln!("{} {text}", red("error:"));
    draw(&mut state, &mut out);
    let _ = out.flush();
}

/// Replace the status area. Does nothing when not on a terminal.
pub fn status(lines: Vec<String>) {
    if !LIVE.load(Ordering::Relaxed) {
        return;
    }
    let mut state = console();
    if state.status == lines && state.drawn == lines.len() {
        return;
    }
    let mut out = std::io::stdout().lock();
    erase(&mut state, &mut out);
    state.status = lines;
    draw(&mut state, &mut out);
    let _ = out.flush();
}

/// Take the status area away for good (before exiting).
pub fn clear_status() {
    let mut state = console();
    let mut out = std::io::stdout().lock();
    erase(&mut state, &mut out);
    state.status.clear();
    let _ = out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bars_are_the_asked_width() {
        COLOR.store(false, Ordering::Relaxed);
        for f in [0.0, 0.01, 0.5, 0.999, 1.0, 2.0, -1.0] {
            assert_eq!(visible_len(&bar(f, 20)), 20, "fraction {f}");
        }
        assert_eq!(bar(0.5, 4), "██░░");
        assert_eq!(bar(1.0, 3), "███");
        assert_eq!(bar(0.0, 3), "░░░");
    }

    #[test]
    fn widths_ignore_colour_codes() {
        assert_eq!(visible_len("\x1b[1;36mab\x1b[0mc"), 3);
        assert_eq!(visible_len("█▀▄ é"), 5);
        let cut = fit("\x1b[1mabcdef\x1b[0m", 4);
        assert_eq!(visible_len(&cut), 4);
        assert!(cut.contains('…'));
        assert_eq!(fit("abc", 4), "abc");
        assert_eq!(visible_len(&pad("\x1b[2mab\x1b[0m", 5)), 5);
    }

    #[test]
    fn units() {
        assert_eq!(bytes(12 * (1 << 30) + (3 << 30) / 10), "12.3 GB");
        assert_eq!(bytes(5 << 20), "5 MB");
        assert_eq!(duration(42.4), "42 s");
        assert_eq!(duration(372.0), "6 m 12 s");
        assert_eq!(duration(7300.0), "2 h 01 m");
    }
}
