//! The pipeline book: every title pipeline a run created, written down
//! whole (its shader containers and graphics state) so that a later
//! process can make it again without the title (`macbox precompile`, run
//! by `tools/macos/run.sh` before the title when the caches are cold), and
//! which of them a run drew or dispatched with.
//!
//! The early list (`super::library`) names pipelines by key only, which
//! starts them early once the title creates them again; the book holds what
//! it takes to make them, so after a rebuild that changes the translator or
//! the Metal bridge (every cache cold) all of them are translated, converted
//! and compiled into the shader cache, the IR cache and the Metal binary
//! archives before the title starts, on every core: those a run used
//! first (in the order runs first used them), then those the title only
//! created (in the order it created them).
//!
//! Files, beside the early list in the cache's `pipelines` folder:
//! - `pipeline-book.txt`, appended to, a line each:
//!   - `s2 <state id> <state words in hex>`: a graphics state
//!     (`GraphicsState::encode`), named by the start of its words' BLAKE3;
//!     written once, before the first pipeline that names it. Thousands of
//!     pipelines share a few hundred states.
//!   - `p2 <key> <stage>:<blake3>[,...] <state id, or - for compute>`: a
//!     pipeline the title created (at its creation, once per key).
//!   - `u2 <key> <runs>`: a pipeline drawn or dispatched with, in that many
//!     runs (one line per run at its first use; the pass that compacts the
//!     book adds them up). The order of a key's first `u2` line is the order
//!     it was first used in.
//!   - `v1 <key> <shaders> <state words, or ->`: the first book's line (a
//!     pipeline used once), still read.
//!
//!   A line that does not read back, names a state not written before it,
//!   or whose key the replay does not get again from what it lists, is
//!   skipped.
//! - `pipeline-book/<xx>/<blake3>.bin`: the containers, by content, written
//!   when a container is translated or, for a pipeline only created, by the
//!   book's own thread at a low priority.
//!
//! Only what the run's own settings translate is written down: the BVH
//! builder's forms and the forms counted in threads (translated with
//! options of their own) are left to the run. Containers are the title's
//! data and stay in the cache folder, outside the repository.
//!
//! `MACBOX_PIPELINE_BOOK=0` writes nothing.

use std::collections::{HashMap, HashSet};

/// Pipelines kept at most; the oldest definitions go when the book is
/// compacted. A title creates some 60,000.
const MAX_ENTRIES: usize = if cfg!(test) { 1000 } else { 1 << 20 };
pub(super) const BOOK_FILE: &str = "pipeline-book.txt";
pub(super) const CONTAINER_DIR: &str = "pipeline-book";

/// The stages a pipeline's shaders are named by.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "mesh", "amplification"];

/// A stage name as the pipeline code spells it.
pub(super) fn stage(name: &str) -> Option<&'static str> {
    STAGES.iter().copied().find(|s| *s == name)
}

/// One pipeline as the book holds it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Entry {
    pub(super) key: String,
    pub(super) shaders: Vec<(&'static str, [u8; 32])>,
    /// The graphics state's words (`GraphicsState::encode`); none for compute.
    pub(super) state: Option<Vec<u32>>,
    /// Runs that drew or dispatched with it (0: only created).
    pub(super) runs: u32,
    /// Its place among the pipelines in the order they were first used.
    pub(super) first_use: Option<usize>,
}

impl Entry {
    pub(super) fn used(&self) -> bool {
        self.runs > 0
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(bytes.len() * 2), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

fn unhex32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(text.get(i * 2..i * 2 + 2)?, 16).ok()?;
    }
    Some(out)
}

fn words_hex(words: &[u32]) -> String {
    words.iter().map(|w| format!("{w:08x}")).collect()
}

fn unhex_words(text: &str) -> Option<Vec<u32>> {
    if !text.len().is_multiple_of(8) || !text.is_ascii() {
        return None;
    }
    (0..text.len() / 8).map(|i| u32::from_str_radix(&text[i * 8..i * 8 + 8], 16).ok()).collect()
}

fn valid_key(key: &str) -> bool {
    key.len() == 32 && key.bytes().all(|b| b.is_ascii_hexdigit())
}

fn shaders_text(shaders: &[(&'static str, [u8; 32])]) -> String {
    shaders.iter().map(|(s, h)| format!("{s}:{}", hex(h))).collect::<Vec<_>>().join(",")
}

fn parse_shaders(text: &str) -> Option<Vec<(&'static str, [u8; 32])>> {
    let shaders = text
        .split(',')
        .map(|s| {
            let (name, hash) = s.split_once(':')?;
            Some((stage(name)?, unhex32(hash)?))
        })
        .collect::<Option<Vec<_>>>()?;
    (!shaders.is_empty()).then_some(shaders)
}

/// What names a graphics state in the book: the start of its words' BLAKE3.
pub(super) fn state_id(words: &[u32]) -> String {
    let mut h = blake3::Hasher::new();
    for w in words {
        h.update(&w.to_le_bytes());
    }
    h.finalize().to_hex()[..16].to_owned()
}

/// The `s2` line for a state (no newline).
pub(super) fn state_line(words: &[u32]) -> String {
    format!("s2 {} {}", state_id(words), words_hex(words))
}

/// The `p2` line for a pipeline (no newline); its state's line must be in
/// the book before it.
pub(super) fn pipeline_line(key: &str, shaders: &[(&'static str, [u8; 32])], state: Option<&[u32]>) -> String {
    let state = state.map_or_else(|| "-".to_owned(), state_id);
    format!("p2 {key} {} {state}", shaders_text(shaders))
}

/// The `u2` line for a pipeline used in `runs` runs (no newline).
pub(super) fn used_line(key: &str, runs: u32) -> String {
    format!("u2 {key} {runs}")
}

/// A line of the book.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Line {
    State(String, Vec<u32>),
    Pipeline { key: String, shaders: Vec<(&'static str, [u8; 32])>, state: Option<String> },
    Used(String, u32),
    /// The first book's line: a pipeline used once, its state inline.
    Old(Entry),
}

/// The line `text` holds, `None` for one of another version or damaged.
pub(super) fn parse(text: &str) -> Option<Line> {
    let parts: Vec<&str> = text.split(' ').collect();
    match parts.as_slice() {
        ["s2", id, words] if id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit()) => {
            let words = unhex_words(words)?;
            (state_id(&words) == *id).then(|| Line::State((*id).to_owned(), words))
        }
        ["p2", key, shaders, state] if valid_key(key) => {
            let state = match *state {
                "-" => None,
                id if id.len() == 16 && id.bytes().all(|b| b.is_ascii_hexdigit()) => Some(id.to_owned()),
                _ => return None,
            };
            Some(Line::Pipeline { key: (*key).to_owned(), shaders: parse_shaders(shaders)?, state })
        }
        ["u2", key, runs] if valid_key(key) => Some(Line::Used((*key).to_owned(), runs.parse().ok().filter(|&r| r > 0)?)),
        ["v1", key, shaders, state] if valid_key(key) => {
            let state = match *state {
                "-" => None,
                words => Some(unhex_words(words)?),
            };
            Some(Line::Old(Entry { key: (*key).to_owned(), shaders: parse_shaders(shaders)?, state, runs: 1, first_use: None }))
        }
        _ => None,
    }
}

/// A book as read.
#[derive(Debug, Default)]
pub(super) struct Book {
    /// One per key (the last definition written for it), in the order keys
    /// were first defined.
    pub(super) entries: Vec<Entry>,
    /// Lines dropped: damaged, duplicate definitions, pipelines naming a
    /// state not in the book, uses of pipelines never defined, or the
    /// oldest pipelines past [`MAX_ENTRIES`].
    pub(super) dropped: usize,
    /// Lines a compacted book would not have (repeated uses, states no
    /// pipeline names), besides `dropped`.
    pub(super) redundant: usize,
}

impl Book {
    /// Pipelines used in some run, and pipelines only created.
    pub(super) fn counts(&self) -> (usize, usize) {
        let used = self.entries.iter().filter(|e| e.used()).count();
        (used, self.entries.len() - used)
    }
}

/// The book in `text`.
pub(super) fn read(text: &str) -> Book {
    let mut states: HashMap<String, Vec<u32>> = HashMap::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    let mut entries: Vec<Entry> = Vec::new();
    // Uses by key: runs, and place in the order of first use.
    let mut uses: HashMap<String, (u32, usize)> = HashMap::new();
    let mut use_lines = 0usize;
    let mut book = Book::default();
    let mut define = |e: Entry, book: &mut Book, entries: &mut Vec<Entry>| match at.get(&e.key) {
        Some(&i) => {
            entries[i] = Entry { runs: entries[i].runs, first_use: entries[i].first_use, ..e };
            book.dropped += 1;
        }
        None => {
            at.insert(e.key.clone(), entries.len());
            entries.push(e);
        }
    };
    for l in text.lines().map(str::trim_end).filter(|l| !l.is_empty()) {
        match parse(l) {
            None => book.dropped += 1,
            Some(Line::State(id, words)) => {
                if states.insert(id, words).is_some() {
                    book.redundant += 1;
                }
            }
            Some(Line::Pipeline { key, shaders, state }) => {
                let words = match &state {
                    None => None,
                    Some(id) => match states.get(id) {
                        Some(w) => Some(w.clone()),
                        None => {
                            book.dropped += 1;
                            continue;
                        }
                    },
                };
                define(Entry { key, shaders, state: words, runs: 0, first_use: None }, &mut book, &mut entries);
            }
            Some(Line::Used(key, runs)) => {
                use_lines += 1;
                let n = uses.len();
                let u = uses.entry(key).or_insert((0, n));
                u.0 = u.0.saturating_add(runs);
            }
            Some(Line::Old(e)) => {
                use_lines += 1;
                let n = uses.len();
                let u = uses.entry(e.key.clone()).or_insert((0, n));
                u.0 = u.0.saturating_add(1);
                define(Entry { runs: 0, ..e }, &mut book, &mut entries);
            }
        }
    }
    book.redundant += use_lines.saturating_sub(uses.len());
    let named: HashSet<String> = entries.iter().filter_map(|e| e.state.as_deref().map(state_id)).collect();
    book.redundant += states.len().saturating_sub(named.len());
    for e in &mut entries {
        if let Some(&(runs, first)) = uses.get(&e.key) {
            e.runs = runs;
            e.first_use = Some(first);
        }
    }
    book.dropped += uses.keys().filter(|k| !at.contains_key(*k)).count();
    if entries.len() > MAX_ENTRIES {
        book.dropped += entries.len() - MAX_ENTRIES;
        entries.drain(..entries.len() - MAX_ENTRIES);
    }
    book.entries = entries;
    book
}

/// The book's text without dropped or redundant lines: each state once,
/// each pipeline once (in the order they were defined), and one `u2` line
/// per used pipeline with its runs added up (in the order of first use).
pub(super) fn compact(book: &Book) -> String {
    let mut out = String::new();
    let mut written = HashSet::new();
    for e in &book.entries {
        if let Some(words) = &e.state
            && written.insert(state_id(words))
        {
            out.push_str(&state_line(words));
            out.push('\n');
        }
        out.push_str(&pipeline_line(&e.key, &e.shaders, e.state.as_deref()));
        out.push('\n');
    }
    let mut used: Vec<&Entry> = book.entries.iter().filter(|e| e.used()).collect();
    used.sort_by_key(|e| e.first_use);
    for e in used {
        out.push_str(&used_line(&e.key, e.runs));
        out.push('\n');
    }
    out
}

/// The order a pass makes the book's pipelines in: those used in some run
/// first, in the order they were first used (boot and menus first), then
/// those only created, in the order the title created them. Indices into
/// `entries`.
pub(super) fn order(entries: &[Entry]) -> Vec<usize> {
    let mut used: Vec<usize> = (0..entries.len()).filter(|&i| entries[i].used()).collect();
    used.sort_by_key(|&i| (entries[i].first_use.unwrap_or(usize::MAX), i));
    used.extend((0..entries.len()).filter(|&i| !entries[i].used()));
    used
}

/// Whether the pass makes the pipelines the title only created
/// (`MACBOX_PRECOMPILE_CREATED`, on unless `0`).
pub(super) fn created_too(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0" | "off" | "false" | "no"))
}

/// The keys an earlier pass made for the caches `identity` names (the done
/// list's first line), none if it was for others.
pub(super) fn done_keys(text: &str, identity: &str) -> HashSet<String> {
    let mut lines = text.lines();
    if lines.next() != Some(&format!("identity {identity}")) {
        return HashSet::new();
    }
    lines.filter(|l| l.len() == 32).map(str::to_owned).collect()
}

/// The pipelines a pass makes: `order` without those done, and without the
/// ones only created unless `created`; and how many of them are used ones.
pub(super) fn plan(entries: &[Entry], done: &HashSet<String>, created: bool) -> (Vec<usize>, usize) {
    let todo: Vec<usize> =
        order(entries).into_iter().filter(|&i| !done.contains(&entries[i].key) && (created || entries[i].used())).collect();
    let used = todo.iter().take_while(|&&i| entries[i].used()).count();
    (todo, used)
}

/// The file a container with BLAKE3 `full` is kept in under `dir`.
pub(super) fn container_path(dir: &std::path::Path, full: &[u8; 32]) -> std::path::PathBuf {
    let h = hex(full);
    dir.join(CONTAINER_DIR).join(&h[..2]).join(format!("{h}.bin"))
}

/// The keys a book defines, and the states it holds, from its text:
/// read at a run's start, without decoding the rest.
pub(super) fn defined(text: &str) -> (HashSet<String>, HashSet<String>) {
    let mut keys = HashSet::new();
    let mut states = HashSet::new();
    for l in text.lines() {
        let mut parts = l.split(' ');
        match (parts.next(), parts.next()) {
            (Some("p2" | "v1"), Some(key)) if valid_key(key) => {
                keys.insert(key.to_owned());
            }
            (Some("s2"), Some(id)) if id.len() == 16 => {
                states.insert(id.to_owned());
            }
            _ => {}
        }
    }
    (keys, states)
}

#[cfg(windows)]
pub(super) use record::{created_counts, keep_container, known, note, note_created, use_dir};

/// Writing the book during a run: definitions and uses go to a thread of
/// its own (at the lowest priority) that writes the lines and the
/// containers of pipelines only created, so the title's creation of tens
/// of thousands of pipelines waits for no file.
#[cfg(windows)]
mod record {
    use std::collections::HashSet;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::mpsc::{Receiver, Sender};
    use std::sync::{Arc, Mutex, OnceLock};

    use super::super::Shader;
    use super::super::host::GraphicsState;
    use super::{BOOK_FILE, CONTAINER_DIR, container_path, defined, pipeline_line, state_id, state_line, used_line};

    static DIR: OnceLock<PathBuf> = OnceLock::new();

    struct Keys {
        /// Pipelines the book defines (read at start, and added since).
        defined: HashSet<String>,
        /// Pipelines this run used.
        used: HashSet<String>,
    }

    static KEYS: Mutex<Option<Keys>> = Mutex::new(None);
    /// Pipelines the book defined when the run started.
    static AT_START: OnceLock<HashSet<String>> = OnceLock::new();
    static WRITER: OnceLock<Mutex<Sender<Job>>> = OnceLock::new();
    /// Containers on disk (listed by the book's thread, and written since).
    static KEPT: Mutex<Option<HashSet<[u8; 32]>>> = Mutex::new(None);
    /// Pipelines the title created in this run (every creation), and new to
    /// the book.
    static CREATED: AtomicU64 = AtomicU64::new(0);
    static NEW: AtomicU64 = AtomicU64::new(0);

    enum Job {
        Define { key: String, shaders: Vec<Arc<Shader>>, state: Option<Vec<u32>> },
        Used(String),
    }

    fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| !std::env::var("MACBOX_PIPELINE_BOOK").is_ok_and(|v| v.trim() == "0"))
    }

    /// Title pipelines created in this run, and those new to the book.
    pub(crate) fn created_counts() -> (u64, u64) {
        (CREATED.load(Ordering::Relaxed), NEW.load(Ordering::Relaxed))
    }

    /// Keeps the book in `dir` (the `pipelines` folder) from now on, and
    /// reads which pipelines it holds already (at start, not at a draw).
    pub(crate) fn use_dir(dir: PathBuf) {
        if !on() || DIR.set(dir.clone()).is_err() {
            return;
        }
        let text = crate::read_file(&dir.join(BOOK_FILE)).unwrap_or_default();
        let whole = text.last().is_none_or(|&b| b == b'\n');
        let text = String::from_utf8_lossy(&text);
        let (keys, states) = defined(&text);
        let n = keys.len();
        let _ = AT_START.set(keys.clone());
        *KEYS.lock().unwrap_or_else(|e| e.into_inner()) = Some(Keys { defined: keys, used: HashSet::new() });
        let (tx, rx) = std::sync::mpsc::channel();
        if std::thread::Builder::new()
            .name("gdk-pipeline-book".into())
            .spawn(move || write(&dir, rx, states, whole))
            .is_ok()
        {
            let _ = WRITER.set(Mutex::new(tx));
        }
        tracing::info!(pipelines = n, dir = %DIR.get().map(|d| d.display().to_string()).unwrap_or_default(), "pipeline book");
    }

    /// Whether the book held pipeline `key` when the run started (a pass
    /// before the run could have made it).
    pub(crate) fn known(key: &str) -> bool {
        AT_START.get().is_some_and(|k| k.contains(key))
    }

    fn send(job: Job) {
        if let Some(w) = WRITER.get() {
            let _ = w.lock().unwrap_or_else(|e| e.into_inner()).send(job);
        }
    }

    fn recordable(shaders: &[Arc<Shader>]) -> bool {
        !shaders.is_empty() && shaders.iter().all(|s| s.options.is_none())
    }

    /// Writes down a pipeline the title created, once per key.
    pub(crate) fn note_created(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
        if DIR.get().is_none() {
            return;
        }
        CREATED.fetch_add(1, Ordering::Relaxed);
        if !recordable(shaders) {
            return;
        }
        let new = {
            let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
            keys.as_mut().is_some_and(|k| k.defined.insert(key.to_owned()))
        };
        if new {
            NEW.fetch_add(1, Ordering::Relaxed);
            send(Job::Define { key: key.to_owned(), shaders: shaders.to_vec(), state: graphics.map(GraphicsState::encode) });
        }
    }

    /// Writes down a pipeline's first use in this run (and the pipeline,
    /// if the book does not hold it yet).
    pub(crate) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
        if DIR.get().is_none() || !recordable(shaders) {
            return;
        }
        let (new, first_use) = {
            let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
            let Some(k) = keys.as_mut() else { return };
            (k.defined.insert(key.to_owned()), k.used.insert(key.to_owned()))
        };
        if new {
            NEW.fetch_add(1, Ordering::Relaxed);
            send(Job::Define { key: key.to_owned(), shaders: shaders.to_vec(), state: graphics.map(GraphicsState::encode) });
        }
        if first_use {
            send(Job::Used(key.to_owned()));
        }
    }

    /// The book's thread: lines appended in batches (one write each, so a
    /// crash leaves whole lines and at most one cut one, which the next
    /// run ends with a newline and the reader drops), containers of
    /// pipelines not translated yet written beside it.
    fn write(dir: &std::path::Path, jobs: Receiver<Job>, mut states: HashSet<String>, whole: bool) {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        }
        list_kept(dir);
        let mut file = None::<std::fs::File>;
        let mut cut = !whole;
        let mut since_log = 0usize;
        while let Ok(first) = jobs.recv() {
            let mut out = String::new();
            if std::mem::take(&mut cut) {
                out.push('\n');
            }
            let mut next = Some(first);
            let mut batch = 0usize;
            while let Some(job) = next.take() {
                batch += 1;
                match job {
                    Job::Define { key, shaders, state } => {
                        for s in &shaders {
                            keep_from(dir, s);
                        }
                        if let Some(words) = &state
                            && states.insert(state_id(words))
                        {
                            out.push_str(&state_line(words));
                            out.push('\n');
                        }
                        let named: Vec<(&'static str, [u8; 32])> = shaders.iter().map(|s| (s.stage, s.full_hash)).collect();
                        out.push_str(&pipeline_line(&key, &named, state.as_deref()));
                        out.push('\n');
                    }
                    Job::Used(key) => {
                        out.push_str(&used_line(&key, 1));
                        out.push('\n');
                    }
                }
                if batch < 512 {
                    next = jobs.try_recv().ok();
                }
            }
            if file.is_none() {
                file = std::fs::OpenOptions::new().create(true).append(true).open(dir.join(BOOK_FILE)).ok();
            }
            if !file.as_mut().is_some_and(|f| f.write_all(out.as_bytes()).is_ok()) {
                file = None;
            }
            since_log += batch;
            if since_log >= 1000 {
                since_log = 0;
                let (created, new) = created_counts();
                tracing::info!(created, new, "pipeline book: pipelines the title created written down");
            }
        }
    }

    /// The containers already on disk: the book's folders listed once
    /// (names only: no metadata calls under Wine, see `crate::read_file`).
    fn list_kept(dir: &std::path::Path) {
        let mut found = HashSet::new();
        if let Ok(shards) = std::fs::read_dir(dir.join(CONTAINER_DIR)) {
            for shard in shards.flatten() {
                let Ok(files) = std::fs::read_dir(shard.path()) else { continue };
                for f in files.flatten() {
                    let name = f.file_name();
                    let Some(name) = name.to_str().and_then(|n| n.strip_suffix(".bin")) else { continue };
                    if let Some(full) = super::unhex32(name) {
                        found.insert(full);
                    }
                }
            }
        }
        KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).extend(found);
    }

    /// Keeps `s`'s container if it is not on disk yet, from memory or from
    /// where it was spilled to (a translated one was kept at its
    /// translation, [`keep_container`]).
    fn keep_from(dir: &std::path::Path, s: &Shader) {
        if KEPT.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|k| k.contains(&s.full_hash)) {
            return;
        }
        let bytes = {
            let container = s.container.lock().unwrap_or_else(|e| e.into_inner());
            if container.is_empty() {
                let mut copy = Vec::new();
                s.reload_container(&mut copy);
                copy
            } else {
                container.clone()
            }
        };
        if !bytes.is_empty() {
            keep_container_in(dir, &s.full_hash, &bytes, "b");
        }
    }

    /// Keeps a container the book may name (at its translation, when its
    /// bytes are at hand): written once, under a temporary name and moved.
    pub(crate) fn keep_container(full: &[u8; 32], bytes: &[u8]) {
        if let Some(dir) = DIR.get() {
            keep_container_in(dir, full, bytes, "t");
        }
    }

    fn keep_container_in(dir: &std::path::Path, full: &[u8; 32], bytes: &[u8], who: &str) {
        if bytes.is_empty()
            || !KEPT.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).insert(*full)
        {
            return;
        }
        let path = container_path(dir, full);
        // No metadata calls under Wine (`crate::read_file`): open to see.
        if std::fs::File::open(&path).is_ok() {
            return;
        }
        let Some(shard) = path.parent() else { return };
        let tmp = path.with_extension(format!("{}{who}.tmp", std::process::id()));
        let ok = crate::make_dir(shard).is_ok() && std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, &path).is_ok();
        if !ok {
            let _ = std::fs::remove_file(&tmp);
            // Another try at a later mention.
            if let Some(k) = KEPT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                k.remove(full);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(c: char) -> String {
        std::iter::repeat_n(c, 32).collect()
    }

    const SHADERS: [(&str, [u8; 32]); 2] = [("vertex", [1; 32]), ("pixel", [0xab; 32])];

    #[test]
    fn lines_round_trip() {
        let words = vec![0, 1, u32::MAX, 0x1234_5678];
        assert_eq!(parse(&state_line(&words)), Some(Line::State(state_id(&words), words.clone())));
        let p = pipeline_line(&key('a'), &SHADERS, Some(&words));
        assert_eq!(
            parse(&p),
            Some(Line::Pipeline { key: key('a'), shaders: SHADERS.to_vec(), state: Some(state_id(&words)) })
        );
        let c = pipeline_line(&key('b'), &[("compute", [7; 32])], None);
        assert_eq!(parse(&c), Some(Line::Pipeline { key: key('b'), shaders: vec![("compute", [7; 32])], state: None }));
        assert_eq!(parse(&used_line(&key('c'), 3)), Some(Line::Used(key('c'), 3)));
    }

    #[test]
    fn damaged_or_foreign_lines_are_refused() {
        let words = vec![5u32, 6];
        let s = state_line(&words);
        assert!(parse(&s).is_some());
        assert!(parse(&s[..s.len() - 3]).is_none(), "cut state words");
        // Words that are not the state the id names.
        assert!(parse(&s.replace("00000005", "00000007")).is_none());
        let p = pipeline_line(&key('c'), &SHADERS, Some(&words));
        assert!(parse(&p.replacen("p2", "p0", 1)).is_none());
        assert!(parse(&p.replace("vertex", "tessellator")).is_none());
        assert!(parse(&format!("{p} extra")).is_none());
        assert!(parse(&p[..p.len() - 2]).is_none(), "cut state id");
        assert!(parse(&used_line(&key('d'), 1).replace(" 1", " 0")).is_none());
        assert!(parse("u2 short 1").is_none());
        assert!(parse("").is_none());
    }

    /// The first book's lines are still read: each a pipeline used once.
    #[test]
    fn first_book_lines_are_read() {
        let old = format!("v1 {} {} {}", key('e'), shaders_text(&SHADERS), words_hex(&[1, 2]));
        let b = read(&format!("{old}\n"));
        assert_eq!(b.entries.len(), 1);
        let e = &b.entries[0];
        assert_eq!((e.runs, e.first_use, e.state.as_deref()), (1, Some(0), Some(&[1u32, 2][..])));
        assert!(parse(&old[..old.len() - 3]).is_none());
    }

    #[test]
    fn reading_keeps_one_entry_per_key_and_adds_up_uses() {
        let w1 = vec![1u32];
        let w2 = vec![2u32];
        let text = [
            state_line(&w1),
            pipeline_line(&key('a'), &SHADERS, Some(&w1)),
            pipeline_line(&key('b'), &[("compute", [3; 32])], None),
            used_line(&key('b'), 1),
            "garbage".into(),
            String::new(),
            state_line(&w2),
            // Redefined: the last definition, at the first one's place.
            pipeline_line(&key('a'), &SHADERS, Some(&w2)),
            used_line(&key('a'), 2),
            used_line(&key('b'), 1),
            // A use of a pipeline never defined, a pipeline naming a state
            // the book does not hold.
            used_line(&key('z'), 1),
            pipeline_line(&key('y'), &SHADERS, Some(&[9])),
        ]
        .join("\n");
        let b = read(&text);
        let keys: Vec<&str> = b.entries.iter().map(|e| e.key.as_str()).collect();
        assert_eq!(keys, [key('a'), key('b')]);
        assert_eq!(b.entries[0].state, Some(w2));
        assert_eq!((b.entries[0].runs, b.entries[0].first_use), (2, Some(1)));
        assert_eq!((b.entries[1].runs, b.entries[1].first_use), (2, Some(0)));
        // Garbage, the redefinition, the unknown use and the unknown state.
        assert_eq!(b.dropped, 4);
        assert_eq!(b.counts(), (2, 0));
        // The second use of `b` and the state no pipeline names any more.
        assert_eq!(b.redundant, 2);
    }

    #[test]
    fn compacting_keeps_definitions_states_and_use_order() {
        let w = vec![4u32, 5];
        let text = [
            state_line(&w),
            pipeline_line(&key('a'), &SHADERS, Some(&w)),
            pipeline_line(&key('b'), &SHADERS, Some(&w)),
            pipeline_line(&key('c'), &[("compute", [3; 32])], None),
            used_line(&key('c'), 1),
            used_line(&key('a'), 1),
            used_line(&key('c'), 1),
        ]
        .join("\n");
        let b = read(&text);
        let compacted = compact(&b);
        assert_eq!(compacted.lines().filter(|l| l.starts_with("s2 ")).count(), 1);
        assert!(compacted.contains(&used_line(&key('c'), 2)));
        let again = read(&compacted);
        assert_eq!(again.entries, b.entries);
        assert_eq!((again.dropped, again.redundant), (0, 0));
    }

    #[test]
    fn used_pipelines_come_first_in_order_of_first_use_then_the_created_ones() {
        let e = |c: char, runs: u32, first_use: Option<usize>| Entry {
            key: key(c),
            shaders: vec![("compute", [0; 32])],
            state: None,
            runs,
            first_use,
        };
        let entries = [e('a', 0, None), e('b', 3, Some(1)), e('c', 0, None), e('d', 1, Some(0))];
        assert_eq!(order(&entries), [3, 1, 0, 2]);
    }

    #[test]
    fn the_keys_and_states_a_book_defines_are_read_fast() {
        let w = vec![8u32];
        let text = [state_line(&w), pipeline_line(&key('a'), &SHADERS, Some(&w)), used_line(&key('b'), 1)].join("\n");
        let (keys, states) = defined(&text);
        assert!(keys.contains(&key('a')) && !keys.contains(&key('b')));
        assert!(states.contains(&state_id(&w)));
    }

    #[test]
    fn a_full_book_keeps_the_newest() {
        let mut text = String::new();
        for i in 0..MAX_ENTRIES + 3 {
            text.push_str(&pipeline_line(&format!("{i:032x}"), &[("compute", [0; 32])], None));
            text.push('\n');
        }
        let b = read(&text);
        assert_eq!(b.entries.len(), MAX_ENTRIES);
        assert_eq!(b.dropped, 3);
        assert_eq!(b.entries[0].key, format!("{:032x}", 3));
    }

    #[test]
    fn containers_are_sharded_by_content() {
        let p = container_path(std::path::Path::new("/cache/pipelines"), &[0xcd; 32]);
        let s = p.to_string_lossy().replace('\\', "/");
        assert!(s.starts_with("/cache/pipelines/pipeline-book/cd/cdcd"), "{s}");
        assert!(s.ends_with(".bin"));
        assert_eq!(stage("mesh"), Some("mesh"));
        assert_eq!(stage("nope"), None);
    }

    fn plan_entry(c: char, runs: u32, first_use: Option<usize>) -> Entry {
        Entry { key: std::iter::repeat_n(c, 32).collect(), shaders: vec![("compute", [0; 32])], state: None, runs, first_use }
    }

    #[test]
    fn the_plan_is_used_first_without_what_an_earlier_pass_made() {
        let entries = [plan_entry('a', 0, None), plan_entry('b', 2, Some(1)), plan_entry('c', 0, None), plan_entry('d', 1, Some(0))];
        let none = HashSet::new();
        assert_eq!(plan(&entries, &none, true), (vec![3, 1, 0, 2], 2));
        assert_eq!(plan(&entries, &none, false), (vec![3, 1], 2));
        let done: HashSet<String> = [entries[3].key.clone(), entries[0].key.clone()].into();
        assert_eq!(plan(&entries, &done, true), (vec![1, 2], 1));
    }

    #[test]
    fn a_done_list_holds_only_for_its_caches() {
        let key = "0123456789abcdef0123456789abcdef";
        let text = format!("identity 42\n{key}\nshort\n");
        assert_eq!(done_keys(&text, "42"), HashSet::from([key.to_owned()]));
        assert!(done_keys(&text, "43").is_empty());
        assert!(done_keys("", "42").is_empty());
    }

    #[test]
    fn created_pipelines_are_made_too_unless_turned_off() {
        assert!(created_too(None));
        assert!(created_too(Some("1")));
        assert!(!created_too(Some(" 0 ")));
        assert!(!created_too(Some("off")));
    }
}
