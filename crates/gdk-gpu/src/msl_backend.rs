//! Mac: the native MSL backend's switches (gdk-shader `emit::msl`).
//!
//! `MACBOX_SHADER_BACKEND=msl` translates compute programs with MSL source
//! next to their DXIL (`Options::msl`; the shader cache keys on it), and the
//! Metal bridge compiles that source instead of converting the DXIL. Per
//! program, by the title shader's hash (hex, any prefix, comma separated):
//! `MACBOX_MSL_ONLY` makes only the listed programs go the MSL way,
//! `MACBOX_MSL_DENY` keeps the listed ones on the DXIL way. A program the
//! emitter cannot write, or whose source Metal will not make a pipeline
//! of, goes the DXIL way as before.

use std::sync::OnceLock;

/// Whether `MACBOX_SHADER_BACKEND=msl`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MACBOX_SHADER_BACKEND").is_ok_and(|v| v.trim().eq_ignore_ascii_case("msl")))
}

fn list(name: &str) -> Vec<String> {
    std::env::var(name)
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Whether the program of title-shader hash `hash` goes the MSL way.
pub(crate) fn allowed(hash: &str) -> bool {
    static LISTS: OnceLock<(Vec<String>, Vec<String>)> = OnceLock::new();
    let (only, deny) = LISTS.get_or_init(|| (list("MACBOX_MSL_ONLY"), list("MACBOX_MSL_DENY")));
    allowed_by(hash, only, deny)
}

fn allowed_by(hash: &str, only: &[String], deny: &[String]) -> bool {
    let h = hash.to_ascii_lowercase();
    let listed = |l: &[String]| l.iter().any(|p| h.starts_with(p.as_str()));
    on() && (only.is_empty() || listed(only)) && !listed(deny)
}

#[cfg(test)]
mod tests {
    use super::allowed_by;

    #[test]
    fn the_lists_pick_programs_by_hash_prefix() {
        if !super::on() {
            return;
        }
        let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert!(allowed_by("aa01", &[], &[]));
        assert!(allowed_by("aa01", &s(&["aa"]), &[]));
        assert!(!allowed_by("bb02", &s(&["aa"]), &[]));
        assert!(!allowed_by("aa01", &[], &s(&["AA"])));
    }
}
