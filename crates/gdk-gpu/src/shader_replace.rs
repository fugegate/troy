//! mac, title-specific and off by default (`MACBOX_SHADER_REPLACE=<folder>`):
//! compiled shaders of our own in place of the translator's output, chosen
//! by the title program's hash (the 16 hex digits of "shader translated").
//! The design, and the replacements this was made for, are larp's
//! (`shaders/replace` there, GPL-3.0-or-later). None ship with this repository.
//!
//! The folder holds `<hash>.<stage>.dxil` (`vertex`, `pixel`, `compute` or
//! `mesh`) and, beside each, `<hash>.<stage>.meta`. Only the code is
//! replaced: the translation still runs (or comes from the shader cache,
//! which therefore never holds a replacement) and its [`HostShader`] is
//! kept as it is; a Metal pipeline made of the program takes the file's
//! bytes in place of its `dxil` ([`code`]). So the root signature, the user
//! data and every view are bound as for the translation, and a replacement
//! may bind any part of that interface and nothing else. That is checked
//! for each program when it is translated ([`apply`]), from the container's
//! `PSV0`, its signatures and the `.meta` file:
//!
//! * `user_dwords <n>`: the dwords of user data (`b0, space0`) the
//!   replacement declares; no more than the translation's.
//! * `threads <x> <y> <z>` (compute, optional): only said in the log.
//! * `translation <bytes> <digest>` (optional): the replacement was derived
//!   from the translation of this size whose container digest (bytes 4 to
//!   20, 32 hex digits) this is (written by whatever tool derived it);
//!   with any other translation (the translator changed) it is refused.
//! * `check <word> <sites>` (optional): a check build of a derived
//!   replacement. It runs the translation's own operations beside the ones
//!   it replaces and counts, per site, the runs, the runs where the two
//!   differ and a third count the site's pass chooses (its `.sites` file
//!   says which), in three dwords a site from dword `word` of the check area
//!   ([`CHECK_BYTE`]); with `MACBOX_SHADER_REPLACE` naming such a folder the
//!   counts are logged ([`check_area`]).
//! * a vertex, mesh or pixel replacement reads no input the translation
//!   does not read and writes the translation's outputs, element for
//!   element (`ISG1`, `OSG1`).
//!
//! Anything that fails a check leaves the translation in place, with one
//! line saying why, so the switch falls back per program; so does a
//! pipeline Metal will not make with a replacement in it ([`withdraw`]: it
//! is made again from the translations). A folder that is not there
//! replaces nothing.
//!
//! `MACBOX_SHADER_SAVE=<folder>` writes every translation as
//! `<hash>.<stage>.dxil` with its interface as text beside it
//! (`<hash>.<stage>.txt`): what a replacement for that program may bind.
//!
//! Files are opened by name on demand: no folder is listed and no metadata
//! is asked for (`crate::read_file` says why, under Wine).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use gdk_shader::emit::{HostShader, MEMORY_SPACE, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use gdk_shader::{Container, DxilProgram, FourCC, ShaderKind};

/// Programs replaced and files refused since the start.
static REPLACED: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

/// (replaced, refused) since the start.
pub fn counts() -> (u64, u64) {
    (REPLACED.load(Relaxed), REFUSED.load(Relaxed))
}

/// A program's usable replacement and the translation it was checked
/// against (its BLAKE3: the same program linked with another stage is
/// another translation, with an interface of its own).
struct Replacement {
    code: Arc<Vec<u8>>,
    translation: blake3::Hash,
}

/// The usable replacements, by `<hash>.<stage>`.
static CODE: Mutex<Option<HashMap<String, Replacement>>> = Mutex::new(None);

/// The folder a switch names: unset, empty, `0`, `off` and `none` name none.
fn named(value: Option<&str>) -> Option<PathBuf> {
    let value = value?.trim();
    let off = ["", "0", "off", "none"].iter().any(|o| value.eq_ignore_ascii_case(o));
    (!off).then(|| PathBuf::from(value))
}

fn folder() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = named(std::env::var("MACBOX_SHADER_REPLACE").ok().as_deref());
        if let Some(dir) = &dir {
            tracing::info!(
                folder = %dir.display(),
                "MACBOX_SHADER_REPLACE: programs with a usable <hash>.<stage>.dxil there run it in place of their translation"
            );
        }
        dir
    })
    .as_deref()
}

fn save_folder() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = named(std::env::var("MACBOX_SHADER_SAVE").ok().as_deref())?;
        match make_dir(&dir) {
            Ok(()) => {
                tracing::info!(folder = %dir.display(), "MACBOX_SHADER_SAVE: translations and their interfaces are written there");
                Some(dir)
            }
            Err(e) => {
                tracing::warn!(folder = %dir.display(), error = %e, "MACBOX_SHADER_SAVE: the folder cannot be made");
                None
            }
        }
    })
    .as_deref()
}

/// Makes folder `dir` unless it is there (under Wine without asking for its
/// metadata: `gdk_pipeline::make_dir`).
fn make_dir(dir: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    return gdk_pipeline::make_dir(dir);
    #[cfg(not(windows))]
    std::fs::create_dir_all(dir)
}

/// The DXIL program kind of a stage as the layer names it.
fn kind(stage: &str) -> Option<ShaderKind> {
    match stage {
        "vertex" => Some(ShaderKind::Vertex),
        "pixel" => Some(ShaderKind::Pixel),
        "compute" => Some(ShaderKind::Compute),
        "mesh" => Some(ShaderKind::Mesh),
        _ => None,
    }
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 3 to 5 SRV (typed, raw,
    /// structured), 6 to 9 UAV (the same, and structured with a counter).
    kind: u32,
    space: u32,
    lower: u32,
    upper: u32,
}

impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (class, what) = match self.kind {
            1 => ('s', "sampler"),
            2 => ('b', "constant buffer"),
            3 => ('t', "typed SRV"),
            4 => ('t', "raw SRV"),
            5 => ('t', "structured SRV"),
            6 => ('u', "typed UAV"),
            7 => ('u', "raw UAV"),
            8 | 9 => ('u', "structured UAV"),
            _ => ('?', "resource of unknown type"),
        };
        write!(f, "{what} {class}{}", self.lower)?;
        if self.upper != self.lower {
            write!(f, "..{}", self.upper)?;
        }
        write!(f, " space{}", self.space)
    }
}

/// The resources a container binds by register (`PSV0`: the runtime info's
/// size and the info, the resource count, the record size, the records,
/// each starting type, space, lower and upper register).
fn bindings(c: &Container) -> Result<Vec<Binding>, String> {
    let psv = c.part(FourCC::PSV0).ok_or("no PSV0 part: its bindings cannot be checked")?.data;
    let word = |at: usize| {
        psv.get(at..at + 4)
            .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
            .ok_or_else(|| "a PSV0 part cut short".to_owned())
    };
    let info = word(0)? as usize;
    let count = word(4 + info)? as usize;
    if count == 0 {
        return Ok(Vec::new());
    }
    let stride = word(8 + info)? as usize;
    if stride < 16 {
        return Err(format!("PSV0 resource records of {stride} bytes"));
    }
    (0..count)
        .map(|i| {
            let at = 12 + info + i * stride;
            Ok(Binding { kind: word(at)?, space: word(at + 4)?, lower: word(at + 8)?, upper: word(at + 12)? })
        })
        .collect()
}

/// Whether the root signature made for a stage translated as `host`
/// (`crate::pipeline::layout`) declares register `register` of binding
/// `b`'s kind: user data at `b0 space0`, root views at `b/t/u<root
/// parameter> space1` (raw), the title-memory page table `t0`, its written
/// pages `u0` and the view addresses `t1` in space 2, immediate samplers at
/// `s<n> space0`. Views from the heaps are not bindings.
fn declared(host: &HostShader, b: &Binding, register: u32) -> bool {
    let root = |slots: &[u8]| b.space == ROOT_CBV_SPACE && u8::try_from(register).is_ok_and(|r| slots.contains(&r));
    match b.kind {
        2 => (b.space == USER_DATA_SPACE && register == 0 && host.user_data_dwords() > 0) || root(&host.root_cbvs),
        4 => {
            root(&host.root_srvs)
                || (b.space == MEMORY_SPACE
                    && ((register == 0 && host.memory) || (register == 1 && host.view_addresses)))
        }
        7 => root(&host.root_uavs) || (b.space == MEMORY_SPACE && register == 0 && host.memory_writes),
        1 => b.space == SAMPLER_SPACE && (register as usize) < host.static_samplers.len(),
        _ => false,
    }
}

/// What the host declares for a stage translated as `host`: the text of
/// `MACBOX_SHADER_SAVE` and of the log.
fn interface(host: &HostShader) -> String {
    let slots = |s: &[u8]| s.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
    let user = host
        .user_data
        .iter()
        .map(|u| format!("{}:{}/{:?}/{}", u.index, u.slot, u.root, u.dword))
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "user data b0 space0 {} dwords [dword:root parameter/type/dword {user}]; root CBVs b space1 [{}]; raw SRVs t \
         space1 [{}]; raw UAVs u space1 [{}]; space2 page table t0 {} written pages u0 {} view addresses t1 {}; \
         immediate samplers {} (s<n> space0); heap {} heap writes {} view marks {} host reads {}",
        host.user_data_dwords(),
        slots(&host.root_cbvs),
        slots(&host.root_srvs),
        slots(&host.root_uavs),
        host.memory,
        host.memory_writes,
        host.view_addresses,
        host.static_samplers.len(),
        host.heap,
        host.heap_writes,
        host.view_marks,
        host.host_reads.len(),
    )
}

/// One element of an input or output signature.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Element {
    name: String,
    index: u32,
    system: u32,
    component: u32,
    register: u32,
    mask: u8,
}

impl std::fmt::Display for Element {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{} (register {}, mask {:#x})", self.name, self.index, self.register, self.mask)
    }
}

/// The elements of signature part `part` (`ISG1`, `OSG1`) of a container,
/// none without the part: a count and the elements' offset, then per
/// element of 32 bytes its stream, its name's offset, semantic index,
/// system value, component type, register and mask.
fn signature(c: &Container, part: &[u8; 4]) -> Result<Vec<Element>, String> {
    let Some(part) = c.part(FourCC(*part)) else { return Ok(Vec::new()) };
    let data = part.data;
    let cut = || "a signature part cut short".to_owned();
    let word = |at: usize| {
        data.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes"))).ok_or_else(cut)
    };
    let (count, first) = (word(0)? as usize, word(4)? as usize);
    (0..count)
        .map(|i| {
            let at = first + 32 * i;
            let name = data.get(word(at + 4)? as usize..).ok_or_else(cut)?;
            let name = &name[..name.iter().position(|&b| b == 0).ok_or_else(cut)?];
            Ok(Element {
                name: String::from_utf8_lossy(name).to_ascii_uppercase(),
                index: word(at + 8)?,
                system: word(at + 12)?,
                component: word(at + 16)?,
                register: word(at + 20)?,
                mask: *data.get(at + 24).ok_or_else(cut)?,
            })
        })
        .collect()
}

/// Whether a replacement with the signatures of `ours` links where the
/// translation `theirs` does: no input the translation has not, and its
/// outputs.
fn signatures(ours: &Container, theirs: &Container) -> Result<(), String> {
    let inputs = signature(theirs, b"ISG1")?;
    if let Some(e) = signature(ours, b"ISG1")?.into_iter().find(|e| !inputs.contains(e)) {
        return Err(format!("it reads input {e}, which the translation does not"));
    }
    let (mut mine, mut outputs) = (signature(ours, b"OSG1")?, signature(theirs, b"OSG1")?);
    let key = |e: &Element| (e.register, e.name.clone(), e.index);
    mine.sort_by_key(key);
    outputs.sort_by_key(key);
    if mine != outputs {
        let list = |l: &[Element]| l.iter().map(Element::to_string).collect::<Vec<_>>().join(", ");
        return Err(format!("it writes [{}], the translation [{}]", list(&mine), list(&outputs)));
    }
    Ok(())
}

/// What a `.meta` file says.
#[derive(Debug, Default, PartialEq, Eq)]
struct Meta {
    user_dwords: u32,
    threads: Option<[u32; 3]>,
    /// The size of the translation it was derived from and that
    /// translation's container digest, in hex.
    translation: Option<(usize, String)>,
    /// A check build: its first dword in the check area and its sites.
    check: Option<(u32, u32)>,
}

/// A `.meta` file's text: `user_dwords <n>` (needed), `threads <x> <y>
/// <z>`, `translation <bytes> <digest>` and `check <word> <sites>`, one per
/// line; `#` begins a comment.
fn meta(text: &str) -> Result<Meta, String> {
    let mut m = Meta::default();
    let mut user_dwords = None;
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or_default().trim();
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some((&key, rest)) = words.split_first() else { continue };
        let numbers: Option<Vec<u32>> = rest.iter().map(|w| w.parse().ok()).collect();
        let hex32 = |w: &str| w.len() == 32 && w.bytes().all(|b| b.is_ascii_hexdigit());
        match (key, numbers.as_deref(), rest) {
            ("user_dwords", Some(&[n]), _) => user_dwords = Some(n),
            ("threads", Some(&[x, y, z]), _) => m.threads = Some([x, y, z]),
            ("check", Some(&[word, sites]), _) if word.checked_add(sites.saturating_mul(3)).is_some_and(|e| e <= CHECK_WORDS) => {
                m.check = Some((word, sites));
            }
            ("translation", _, &[bytes, digest]) if bytes.parse::<usize>().is_ok() && hex32(digest) => {
                m.translation = Some((bytes.parse().expect("checked"), digest.to_ascii_lowercase()));
            }
            _ => {
                return Err(format!(
                    "its .meta file's line {} is not `user_dwords <n>`, `threads <x> <y> <z>`, `translation <bytes> \
                     <digest>` or `check <word> <sites>` (within the check area's {CHECK_WORDS} dwords)",
                    n + 1
                ));
            }
        }
    }
    m.user_dwords = user_dwords.ok_or("its .meta file has no `user_dwords <n>` line")?;
    Ok(m)
}

/// The container in `bytes` as a replacement of `stage`'s program
/// translated as `host`, with what `.meta` says: the bytes to run, or why
/// it cannot be used.
fn check(bytes: &[u8], stage: &str, meta: &Meta, host: &HostShader) -> Result<(), String> {
    let wanted = kind(stage).ok_or("a stage with no replacements")?;
    let c = Container::parse(bytes).map_err(|e| format!("its container does not parse ({e})"))?;
    let stated = u32::from_le_bytes(bytes[0x18..0x1c].try_into().expect("4 bytes")) as usize;
    if stated != bytes.len() {
        return Err(format!("{} bytes, its container {stated}", bytes.len()));
    }
    let part = c.part(FourCC::DXIL).ok_or("a container without a DXIL part")?;
    let program = DxilProgram::parse(part.data).map_err(|e| format!("its DXIL part does not parse: {e}"))?;
    if program.kind != wanted {
        return Err(format!("a {:?} program, named {stage}", program.kind));
    }
    if c.part(FourCC(*b"RTS0")).is_some() {
        return Err("it has a root signature of its own (RTS0); the host's is made from the translation".to_owned());
    }
    // The translation marks what it writes and reads where the host asks
    // for that (not on Metal); a replacement does not.
    if host.view_marks {
        return Err("the translation marks its views for the host here, which a replacement does not".to_owned());
    }
    if let Some((size, digest)) = &meta.translation {
        let theirs: String = host.dxil.get(4..20).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect();
        if *size != host.dxil.len() || theirs != *digest {
            return Err(format!(
                "it was derived from a translation of {size} bytes (digest {digest}), this one is {} bytes ({theirs}): \
                 derive it again from this translation",
                host.dxil.len()
            ));
        }
    }
    if meta.check.is_some() && !host.memory_writes {
        return Err("a check build counts in the page bitmap, which the host does not bind for this program".to_owned());
    }
    if meta.user_dwords > host.user_data_dwords() {
        return Err(format!(
            "it declares {} dwords of user data, the translation {}",
            meta.user_dwords,
            host.user_data_dwords()
        ));
    }
    let undeclared = bindings(&c)?.into_iter().find(|b| {
        let unbounded = b.upper < b.lower || b.upper - b.lower >= 256;
        unbounded || (b.lower..=b.upper).any(|r| !declared(host, b, r))
    });
    if let Some(b) = undeclared {
        return Err(format!("it binds {b}, which the host does not declare for this program"));
    }
    if wanted != ShaderKind::Compute {
        let translation =
            Container::parse(&host.dxil).map_err(|e| format!("the translation's container does not parse ({e})"))?;
        signatures(&c, &translation)?;
    }
    Ok(())
}

/// Program `hash` of `stage`, translated as `host`: its replacement, if the
/// folder has a usable one, is what [`code`] gives from now on. Whether it
/// has one.
pub fn apply(hash: &str, stage: &str, host: &HostShader) -> bool {
    let Some(dir) = folder() else { return false };
    let path = dir.join(format!("{hash}.{stage}.dxil"));
    // Most programs have none: a failed open and no more.
    let Ok(bytes) = crate::read_file(&path) else { return false };
    let checked = crate::read_file(&path.with_extension("meta"))
        .map_err(|e| format!("its .meta file cannot be read ({e})"))
        .and_then(|text| meta(&String::from_utf8_lossy(&text)))
        .and_then(|meta| check(&bytes, stage, &meta, host).map(|()| meta));
    match checked {
        Ok(meta) => {
            REPLACED.fetch_add(1, Relaxed);
            tracing::info!(
                hash,
                stage,
                file = %path.display(),
                size = bytes.len(),
                translation = host.dxil.len(),
                blake3 = %&blake3::hash(&bytes).to_hex()[..16],
                threads = ?meta.threads,
                derived = meta.translation.is_some(),
                check = ?meta.check,
                interface = %interface(host),
                "shader replaced"
            );
            if let Some((word, sites)) = meta.check {
                checking(format!("{hash}.{stage}"), word, sites);
            }
            keep(format!("{hash}.{stage}"), bytes, &host.dxil);
            true
        }
        Err(why) => {
            REFUSED.fetch_add(1, Relaxed);
            tracing::warn!(
                hash,
                stage,
                file = %path.display(),
                interface = %interface(host),
                "shader replacement refused: {why}; the translation is used"
            );
            false
        }
    }
}

/// `code` is program `name`'s (`<hash>.<stage>`) replacement, checked
/// against `translation`.
fn keep(name: String, code: Vec<u8>, translation: &[u8]) {
    let replacement = Replacement { code: Arc::new(code), translation: blake3::hash(translation) };
    CODE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(name, replacement);
}

/// Program `name`'s replacement, if it was checked against `translation`.
fn kept(name: &str, translation: &[u8]) -> Option<Arc<Vec<u8>>> {
    let code = CODE.lock().unwrap_or_else(|e| e.into_inner());
    let replacement = code.as_ref()?.get(name)?;
    (replacement.translation == blake3::hash(translation)).then(|| replacement.code.clone())
}

/// Program `name` has no replacement any more. Whether it had one.
fn drop_kept(name: &str) -> bool {
    CODE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|code| code.remove(name)).is_some()
}

/// The code a pipeline runs for program `hash` of `stage` in place of its
/// translation `translation` (a container): its replacement's, if it has
/// one that was checked against this translation and not withdrawn.
pub fn code(hash: &str, stage: &str, translation: &[u8]) -> Option<Arc<Vec<u8>>> {
    folder()?;
    kept(&format!("{hash}.{stage}"), translation)
}

/// Program `hash` of `stage` runs its translation from now on: a pipeline
/// with its replacement would not be made (`why`). Whether it had one.
pub fn withdraw(hash: &str, stage: &str, why: &str) -> bool {
    let gone = folder().is_some() && drop_kept(&format!("{hash}.{stage}"));
    if gone {
        REPLACED.fetch_sub(1, Relaxed);
        REFUSED.fetch_add(1, Relaxed);
        tracing::warn!(hash, stage, "shader replacement withdrawn: {why}; the translation is used");
    }
    gone
}

/// Where check builds count: from this byte of the page bitmap (`u0` in
/// the memory space), past the bit of every page a shader marks
/// (`gdk_shader::emit`, "Title memory": blocks 0 to `CAPACITY`, 4096 bits
/// each) and before the bitmap's end; nothing else writes or reads there.
pub(crate) const CHECK_BYTE: usize = 0x4_8000;
/// The check area's dwords.
pub(crate) const CHECK_WORDS: u32 = 0x2000;

/// The check area as the CPU sees it: address and dwords.
static CHECK_AREA: OnceLock<(usize, usize)> = OnceLock::new();

/// Check builds being counted: name, first dword, sites.
static CHECKED: Mutex<Vec<(String, u32, u32)>> = Mutex::new(Vec::new());

/// The page bitmap the host binds as `u0` in the memory space is `bytes`
/// bytes at `at` (`metal::pages`, once): check builds' counts are read from
/// it.
#[allow(dead_code)]
pub(crate) fn check_area(at: *mut u8, bytes: usize) {
    const _: () = assert!(CHECK_BYTE >= ((gdk_formats::pagetable::CAPACITY + 1) * gdk_formats::pagetable::BLOCK).div_ceil(8));
    if bytes >= CHECK_BYTE + 4 * CHECK_WORDS as usize {
        let _ = CHECK_AREA.set((at as usize + CHECK_BYTE, CHECK_WORDS as usize));
    }
}

/// Program `name`, a check build counting from dword `word` at `sites`
/// sites, is counted from now on: every ten seconds a line gives its
/// counts while they change.
fn checking(name: String, word: u32, sites: u32) {
    let mut checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner());
    let first = checked.is_empty();
    checked.retain(|(n, ..)| *n != name);
    checked.push((name, word, sites));
    if !first {
        return;
    }
    let started = std::thread::Builder::new().name("shader-replace-check".into()).spawn(|| {
        let mut last: Vec<u64> = Vec::new();
        loop {
            std::thread::sleep(std::time::Duration::from_secs(10));
            let Some(&(at, words)) = CHECK_AREA.get() else {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!("shader replacement check builds run, but the page bitmap was not named for their counts (metal::pages calls shader_replace::check_area)");
                });
                continue;
            };
            // SAFETY: shared memory of the host's, `words` dwords from `at`,
            // alive for the process; the GPU adds to it atomically.
            let area = unsafe { std::slice::from_raw_parts(at as *const std::sync::atomic::AtomicU32, words) };
            let checked = CHECKED.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let now: Vec<u64> = checked
                .iter()
                .flat_map(|&(_, w, s)| (w..w + 3 * s).map(|i| u64::from(area[i as usize].load(Relaxed))))
                .collect();
            if now == last {
                continue;
            }
            for (name, word, sites) in &checked {
                check_line(name, *word, *sites, |i| area[i as usize].load(Relaxed));
            }
            last = now;
        }
    });
    if let Err(e) = started {
        tracing::warn!(error = %e, "shader replacement check: no thread to read the counts");
    }
}

/// One program's counts: sites run, runs, runs where the rewritten value
/// differs, the third counts (what each site's third dword counts is in
/// the `.sites` file beside the replacement: for a lane read, differing
/// where the lane read was not in the wave; for a page walk, memo hits),
/// and the first sites with a difference or a third count.
fn check_line(name: &str, word: u32, sites: u32, read: impl Fn(u32) -> u32) {
    let (mut ran, mut runs, mut differ, mut third) = (0u32, 0u64, 0u64, 0u64);
    let (mut bad, mut thirds) = (Vec::new(), Vec::new());
    for s in 0..sites {
        let at = word + 3 * s;
        let (r, d, t) = (read(at), read(at + 1), read(at + 2));
        ran += u32::from(r != 0);
        runs += u64::from(r);
        differ += u64::from(d);
        third += u64::from(t);
        if d != 0 && bad.len() < 16 {
            bad.push(format!("{s}:{d}/{r}"));
        }
        if t != 0 && thirds.len() < 16 {
            thirds.push(format!("{s}:{t}/{r}"));
        }
    }
    let line = format!("differing site:count/runs [{}]; third counts site:count/runs [{}]", bad.join(" "), thirds.join(" "));
    if differ == 0 {
        tracing::info!(program = name, sites, sites_run = ran, runs, differing = differ, third, "shader replacement check: {line}");
    } else {
        tracing::warn!(
            program = name,
            sites,
            sites_run = ran,
            runs,
            differing = differ,
            third,
            "shader replacement check: the rewritten values DIFFER from the translation's: {line}"
        );
    }
}

/// With `MACBOX_SHADER_SAVE`: the translation of program `hash` of `stage`
/// and its interface, written to that folder.
pub fn save(hash: &str, stage: &str, host: &HostShader) {
    let Some(dir) = save_folder() else { return };
    let path = dir.join(format!("{hash}.{stage}.dxil"));
    let text = format!("{}\n", interface(host));
    if let Err(e) = std::fs::write(&path, &host.dxil).and_then(|()| std::fs::write(path.with_extension("txt"), text)) {
        tracing::debug!(file = %path.display(), error = %e, "MACBOX_SHADER_SAVE: not written");
    }
}

/// With `MACBOX_SHADER_SAVE`: the console container of program `hash`, as
/// `<hash>.<form>.bin` (`form` is the stage, `-threads` added for the form
/// counted in threads), for translating it again offline. Unlike `save`
/// it also covers the forms translated with options of their own.
pub fn save_container(hash: &str, form: &str, container: &[u8]) {
    let Some(dir) = save_folder() else { return };
    if container.is_empty() {
        return;
    }
    let path = dir.join(format!("{hash}.{form}.bin"));
    if let Err(e) = std::fs::write(&path, container) {
        tracing::debug!(file = %path.display(), error = %e, "MACBOX_SHADER_SAVE: not written");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdk_shader::emit::{StaticSampler, UserData};
    use gdk_shader::native::{HwStage, RootType};

    fn host(user_dwords: u32) -> HostShader {
        HostShader {
            stage: HwStage::Cs,
            dxil: vec![1, 2, 3],
            user_data: (0..user_dwords)
                .map(|index| UserData { index, slot: 0, root: RootType::Constants, dword: index })
                .collect(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: false,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        }
    }

    /// A container with a compute (or another kind's) DXIL part and a
    /// `PSV0` part listing `bindings`, and whatever `extra` adds.
    fn container(kind: u16, bindings: &[Binding], extra: &[(FourCC, &[u8])]) -> Vec<u8> {
        // A program header (kind and shader model 6.6, its size in dwords,
        // `DXIL`, the DXIL version, where the bitcode is and its size) and
        // eight bytes that begin as bitcode does.
        let bitcode = [0x42, 0x43, 0xC0, 0xDE, 0, 0, 0, 0];
        let mut dxil: Vec<u8> = Vec::new();
        for word in [u32::from(kind) << 16 | 6 << 4 | 6, 8, u32::from_le_bytes(*b"DXIL"), 0x106, 16, 8] {
            dxil.extend(word.to_le_bytes());
        }
        dxil.extend(bitcode);
        let mut psv: Vec<u32> = vec![4, 0, bindings.len() as u32];
        if !bindings.is_empty() {
            psv.push(16);
        }
        for b in bindings {
            psv.extend([b.kind, b.space, b.lower, b.upper]);
        }
        let psv: Vec<u8> = psv.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut parts: Vec<(FourCC, &[u8])> = vec![(FourCC::DXIL, &dxil), (FourCC::PSV0, &psv)];
        parts.extend_from_slice(extra);
        // The container: magic, digest, version, size, part count, the
        // parts' offsets, then each part as its name, size and bytes.
        let table = 0x20 + 4 * parts.len();
        let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
        let mut out = b"DXBC".to_vec();
        out.extend([0; 16]);
        out.extend(1u32.to_le_bytes());
        out.extend((total as u32).to_le_bytes());
        out.extend((parts.len() as u32).to_le_bytes());
        let mut at = table;
        for (_, data) in &parts {
            out.extend((at as u32).to_le_bytes());
            at += 8 + data.len();
        }
        for (name, data) in &parts {
            out.extend(name.0);
            out.extend((data.len() as u32).to_le_bytes());
            out.extend(*data);
        }
        out
    }

    const COMPUTE: u16 = 5;
    const USER: Binding = Binding { kind: 2, space: 0, lower: 0, upper: 0 };

    #[test]
    fn switch_values_name_a_folder_or_none() {
        assert_eq!(named(None), None);
        for off in ["", " ", "0", "off", "OFF", "none"] {
            assert_eq!(named(Some(off)), None, "{off:?}");
        }
        assert_eq!(named(Some(" Z:\\replace ")), Some(PathBuf::from("Z:\\replace")));
    }

    #[test]
    fn a_meta_file_gives_the_user_dwords_and_the_threads() {
        assert_eq!(
            meta("# made by the build\nuser_dwords 8\nthreads 64 1 1 # one console wave\n"),
            Ok(Meta { user_dwords: 8, threads: Some([64, 1, 1]), ..Meta::default() })
        );
        assert_eq!(meta("user_dwords 0\n"), Ok(Meta { user_dwords: 0, ..Meta::default() }));
        assert!(meta("threads 8 8 1\n").is_err(), "no user_dwords");
        assert!(meta("user_dwords eight\n").is_err());
        assert!(meta("user_dwords 8\nwaves 32\n").is_err());
    }

    #[test]
    fn a_meta_file_pins_the_translation_and_names_a_check_build() {
        let m = meta("user_dwords 8\ntranslation 81044 A728F842C550307A2F4BFDBB02B816BC\ncheck 96 40\n").expect("meta");
        assert_eq!(m.translation, Some((81044, "a728f842c550307a2f4bfdbb02b816bc".to_owned())));
        assert_eq!(m.check, Some((96, 40)));
        assert!(meta("user_dwords 8\ntranslation 81044 a728f842\n").is_err(), "32 hex digits");
        assert!(meta("user_dwords 8\ntranslation many a728f842c550307a2f4bfdbb02b816bc\n").is_err());
        assert!(meta(&format!("user_dwords 8\ncheck {} 1\n", CHECK_WORDS - 2)).is_err(), "past the check area");
        assert!(meta("user_dwords 8\ncheck 0 1 2\n").is_err());
    }

    #[test]
    fn a_derived_replacement_is_refused_for_another_translation() {
        let mut h = host(8);
        h.dxil = b"DXBC: the translation it was derived from".to_vec();
        let blake: String = h.dxil[4..20].iter().map(|b| format!("{b:02x}")).collect();
        let bytes = container(COMPUTE, &[USER], &[]);
        let pinned = |size: usize, blake: &str| Meta {
            user_dwords: 8,
            translation: Some((size, blake.to_owned())),
            ..Meta::default()
        };
        assert_eq!(check(&bytes, "compute", &pinned(h.dxil.len(), &blake), &h), Ok(()));
        let why = check(&bytes, "compute", &pinned(h.dxil.len() + 1, &blake), &h).unwrap_err();
        assert!(why.contains("derive it again"), "{why}");
        assert!(check(&bytes, "compute", &pinned(h.dxil.len(), &"0".repeat(32)), &h).is_err());
        // A check build needs the page bitmap.
        let checked = Meta { user_dwords: 8, check: Some((0, 4)), ..Meta::default() };
        assert!(check(&bytes, "compute", &checked, &h).unwrap_err().contains("page bitmap"));
        h.memory_writes = true;
        assert_eq!(check(&bytes, "compute", &checked, &h), Ok(()));
    }

    #[test]
    fn the_check_area_is_past_every_page_bit_and_inside_the_bitmap() {
        let bits = (gdk_formats::pagetable::CAPACITY + 1) * gdk_formats::pagetable::BLOCK;
        assert!(CHECK_BYTE >= bits.div_ceil(8));
        // The bitmap's size (metal::pages): its bits, to a multiple of 64 KiB.
        assert!(CHECK_BYTE + 4 * CHECK_WORDS as usize <= (bits / 8).next_multiple_of(1 << 16));
    }

    #[test]
    fn a_replacement_binding_a_subset_of_the_interface_is_usable() {
        let mut h = host(8);
        h.root_srvs = vec![gdk_shader::emit::VIEW_STRIDES];
        h.memory = true;
        h.static_samplers = vec![StaticSampler {
            filter: 0x15,
            address: [1; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 0,
            border: 0,
            min_lod: 0.0,
            max_lod: 13.0,
        }];
        let strides = Binding { kind: 4, space: 1, lower: 255, upper: 255 };
        let memory = Binding { kind: 4, space: 2, lower: 0, upper: 0 };
        let sampler = Binding { kind: 1, space: 0, lower: 0, upper: 0 };
        let bytes = container(COMPUTE, &[USER, strides, memory, sampler], &[]);
        let m = Meta { user_dwords: 8, ..Meta::default() };
        assert_eq!(check(&bytes, "compute", &m, &h), Ok(()));
        // And one that binds nothing at all.
        assert_eq!(check(&container(COMPUTE, &[], &[]), "compute", &Meta::default(), &host(0)), Ok(()));
    }

    #[test]
    fn a_replacement_binding_what_the_host_does_not_declare_is_refused() {
        let h = host(8);
        let m = Meta { user_dwords: 8, ..Meta::default() };
        // larp's table lists and view shifts, which this runtime has not.
        for register in [252, 253] {
            let b = Binding { kind: 4, space: 1, lower: register, upper: register };
            let why = check(&container(COMPUTE, &[USER, b], &[]), "compute", &m, &h).unwrap_err();
            assert!(why.contains(&format!("raw SRV t{register} space1")), "{why}");
        }
        // The page table, its written pages and a sampler the translation has not.
        for b in [
            Binding { kind: 4, space: 2, lower: 0, upper: 0 },
            Binding { kind: 7, space: 2, lower: 0, upper: 0 },
            Binding { kind: 1, space: 0, lower: 0, upper: 0 },
            Binding { kind: 3, space: 1, lower: 4, upper: 4 },
            Binding { kind: 4, space: 1, lower: 0, upper: u32::MAX },
        ] {
            assert!(check(&container(COMPUTE, &[b], &[]), "compute", &m, &h).is_err(), "{b}");
        }
        // User data with none in the translation.
        assert!(check(&container(COMPUTE, &[USER], &[]), "compute", &Meta::default(), &host(0)).is_err());
    }

    #[test]
    fn more_user_data_another_stage_a_root_signature_or_marks_are_refused() {
        let bytes = container(COMPUTE, &[USER], &[]);
        let why = check(&bytes, "compute", &Meta { user_dwords: 12, ..Meta::default() }, &host(8)).unwrap_err();
        assert!(why.contains("12 dwords of user data, the translation 8"), "{why}");
        // Six dwords of user data are eight of root constants.
        assert_eq!(check(&bytes, "compute", &Meta { user_dwords: 8, ..Meta::default() }, &host(6)), Ok(()));
        let m = Meta { user_dwords: 8, ..Meta::default() };
        assert!(check(&bytes, "pixel", &m, &host(8)).unwrap_err().contains("named pixel"));
        let signed = container(COMPUTE, &[USER], &[(FourCC(*b"RTS0"), &[0; 24])]);
        assert!(check(&signed, "compute", &m, &host(8)).unwrap_err().contains("RTS0"));
        let mut marking = host(8);
        marking.view_marks = true;
        assert!(check(&bytes, "compute", &m, &marking).unwrap_err().contains("marks"));
        assert!(check(&bytes[..bytes.len() - 4], "compute", &m, &host(8)).is_err(), "cut short");
        assert!(check(b"not a container", "compute", &m, &host(8)).is_err());
    }

    /// Under Wine with the Metal bridge (`tools/macos/test-metal.sh`'s
    /// environment) and `MACBOX_SHADER_REPLACE_TEST=<folder>`: every compute
    /// replacement of the folder goes through Apple's shader converter and
    /// becomes a Metal compute pipeline, under a root signature of the shape
    /// the layer makes for it (its user data, its immediate samplers, both
    /// heaps directly indexed). Without the folder or the bridge it prints
    /// SKIPPED and passes. Pixel replacements need their vertex program,
    /// which only a run has.
    #[cfg(windows)]
    #[test]
    fn replacements_of_the_test_folder_become_metal_compute_pipelines() {
        use gdk_shader::emit::root::{Param, ParamKind, RootLayout, RootSampler, Visibility, with_root_signature};
        let name = "replacements_of_the_test_folder_become_metal_compute_pipelines";
        let Some(dir) = named(std::env::var("MACBOX_SHADER_REPLACE_TEST").ok().as_deref()) else {
            println!("SKIPPED {name}: no MACBOX_SHADER_REPLACE_TEST folder");
            return;
        };
        let Some(m) = crate::metal::metal() else {
            println!("SKIPPED {name}: no Metal bridge (MACBOX_METAL_DLL, WINEDLLPATH)");
            return;
        };
        let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("the folder")
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with(".compute.dxil"))
            .collect();
        files.sort();
        assert!(!files.is_empty(), "no <hash>.compute.dxil in {}", dir.display());
        let sampler = StaticSampler {
            filter: 0x15,
            address: [1, 1, 1],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 0,
            border: 0,
            min_lod: 0.0,
            max_lod: 13.0,
        };
        let mut failed = Vec::new();
        for path in &files {
            let bytes = crate::read_file(path).expect("the container");
            let meta = meta(&String::from_utf8_lossy(&crate::read_file(&path.with_extension("meta")).expect("its .meta")))
                .expect("a .meta file");
            let samplers = bindings(&Container::parse(&bytes).expect("a container"))
                .expect("PSV0")
                .iter()
                .filter(|b| b.kind == 1)
                .map(|b| b.upper + 1)
                .max()
                .unwrap_or(0);
            let mut h = host(meta.user_dwords);
            h.static_samplers = vec![sampler; samplers as usize];
            if let Err(why) = check(&bytes, "compute", &meta, &h) {
                failed.push(format!("{}: refused: {why}", path.display()));
                continue;
            }
            let layout = RootLayout {
                params: vec![Param {
                    kind: ParamKind::Constants { dwords: meta.user_dwords },
                    register: 0,
                    space: USER_DATA_SPACE,
                    visibility: Visibility::All,
                }],
                samplers: (0..samplers)
                    .map(|register| RootSampler {
                        sampler,
                        filter: sampler.filter,
                        register,
                        space: SAMPLER_SPACE,
                        visibility: Visibility::All,
                    })
                    .collect(),
                flags: RootLayout::flags_for(true),
            };
            let container = with_root_signature(&bytes, &layout.serialize()).expect("container");
            match m.compute_pipeline(&container) {
                Ok(p) => {
                    println!("{}: a Metal compute pipeline, threads {:?}", path.display(), p.threads);
                    if let Some(threads) = meta.threads {
                        assert_eq!(p.threads.map(|t| t as u32), threads, "{}", path.display());
                    }
                }
                Err(e) if e.contains("MACBOX_MSC_LIB") => {
                    println!("SKIPPED {name}: {e}");
                    return;
                }
                Err(e) => failed.push(format!("{}: {e}", path.display())),
            }
        }
        assert!(failed.is_empty(), "{failed:#?}");
    }

    /// A signature part of elements (name, semantic index, register, mask).
    fn elements(list: &[(&str, u32, u32, u8)]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        out.extend((list.len() as u32).to_le_bytes());
        out.extend(8u32.to_le_bytes());
        let mut names: Vec<u8> = Vec::new();
        for &(name, index, register, mask) in list {
            let at = (8 + 32 * list.len() + names.len()) as u32;
            // Stream, name, index, system value, component type (float), register.
            for word in [0, at, index, 0, 3, register] {
                out.extend(word.to_le_bytes());
            }
            out.extend([mask, 0, 0, 0]);
            out.extend(0u32.to_le_bytes());
            names.extend(name.as_bytes());
            names.push(0);
        }
        out.extend(names);
        out
    }

    #[test]
    fn a_pixel_replacement_links_where_its_translation_does() {
        const PIXEL: u16 = 0;
        let m = Meta { user_dwords: 8, ..Meta::default() };
        let position = ("SV_Position", 0, 0, 15);
        let (uv, extra, target) = (("TEXCOORD", 0, 1, 15), ("TEXCOORD", 1, 2, 1), ("SV_Target", 0, 0, 15));
        let inputs = elements(&[position, uv, extra]);
        let outputs = elements(&[target]);
        let mut h = host(8);
        h.dxil =
            container(PIXEL, &[USER], &[(FourCC(*b"ISG1"), &inputs[..]), (FourCC(*b"OSG1"), &outputs[..])]);
        let made = |inputs: &[(&str, u32, u32, u8)], outputs: &[(&str, u32, u32, u8)]| {
            let (i, o) = (elements(inputs), elements(outputs));
            container(PIXEL, &[USER], &[(FourCC(*b"ISG1"), &i[..]), (FourCC(*b"OSG1"), &o[..])])
        };
        // The same signatures, and fewer inputs (names in either case).
        assert_eq!(check(&made(&[position, uv, extra], &[target]), "pixel", &m, &h), Ok(()));
        assert_eq!(check(&made(&[("sv_position", 0, 0, 15), uv], &[target]), "pixel", &m, &h), Ok(()));
        // An input the translation has not, one at another register, other outputs.
        let why = check(&made(&[position, ("TEXCOORD", 2, 3, 15)], &[target]), "pixel", &m, &h).unwrap_err();
        assert!(why.contains("reads input TEXCOORD2"), "{why}");
        assert!(check(&made(&[position, ("TEXCOORD", 0, 2, 15)], &[target]), "pixel", &m, &h).is_err());
        let why = check(&made(&[position], &[]), "pixel", &m, &h).unwrap_err();
        assert!(why.contains("it writes [], the translation [SV_TARGET0"), "{why}");
        assert!(check(&made(&[position], &[target, ("SV_Target", 1, 1, 15)]), "pixel", &m, &h).is_err());
        // A translation that is no container.
        assert!(check(&made(&[position], &[target]), "pixel", &m, &host(8)).is_err());
    }

    #[test]
    fn a_replacement_is_given_for_the_translation_it_was_checked_against_until_withdrawn() {
        let name = "0123456789abcdef.compute (test)";
        assert_eq!(kept(name, b"translation"), None);
        keep(name.to_owned(), vec![7, 8, 9], b"translation");
        assert_eq!(kept(name, b"translation").as_deref(), Some(&vec![7, 8, 9]));
        // The same program linked with another stage is another translation.
        assert_eq!(kept(name, b"linked translation"), None);
        assert_eq!(kept("fedcba9876543210.compute (test)", b"translation"), None);
        assert!(drop_kept(name));
        assert_eq!(kept(name, b"translation"), None);
        assert!(!drop_kept(name));
    }

    #[test]
    fn the_interface_text_lists_the_user_data_and_the_views() {
        let mut h = host(2);
        h.user_data[1] = UserData { index: 5, slot: 3, root: RootType::Table, dword: 0 };
        h.root_cbvs = vec![2];
        let text = interface(&h);
        assert!(text.starts_with("user data b0 space0 8 dwords"), "{text}");
        assert!(text.contains("0:0/Constants/0 5:3/Table/0"), "{text}");
        assert!(text.contains("root CBVs b space1 [2]"), "{text}");
    }
}
