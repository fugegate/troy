//! Mac (MSL backend): the `dx.op` calls of a compute module, as MSL.
//!
//! What each does is what DXIL says it does, in the form Apple's converter
//! gives it where DXIL leaves a choice (unchecked buffer reads, the
//! resource kinds of the handles' annotations). Calls not listed here make
//! the program go through DXIL instead.

use super::super::{Ty, V};
use super::emit::{Emitter, Handle, LANE, Res};

type R = Result<(), String>;

pub(super) fn call(e: &mut Emitter<'_>, i: u32, op: &str, opcode: u32, a: &[V], ty: Ty) -> R {
    let family = op.split('.').next().unwrap_or(op);
    match family {
        "threadId" | "groupId" | "threadIdInGroup" => {
            let comp = e.e_int(a[1]).ok_or("a thread id component not constant")?;
            let var = match family {
                "threadId" => "mb_tid",
                "groupId" => "mb_gid",
                _ => "mb_ltid",
            };
            let c = ["x", "y", "z"].get(comp as usize).ok_or("a thread id component past z")?;
            e.e_set(i, &format!("{var}.{c}"));
        }
        "flattenedThreadIdInGroup" => e.e_set(i, "mb_lidx"),
        "unary" => unary(e, i, opcode, a, ty)?,
        "isSpecialFloat" => {
            let x = e.e_val(a[1])?;
            let s = match opcode {
                8 => format!("isnan({x})"),
                9 => format!("isinf({x})"),
                10 => format!("isfinite({x})"),
                11 => format!("isnormal({x})"),
                _ => return Err(format!("isSpecialFloat {opcode}")),
            };
            e.e_set(i, &s);
        }
        "unaryBits" => {
            let x = e.e_val(a[1])?;
            let s = match opcode {
                30 => format!("reverse_bits({x})"),
                31 => format!("popcount({x})"),
                32 => format!("({x} == 0u) ? 0xffffffffu : ctz({x})"),
                33 => format!("({x} == 0u) ? 0xffffffffu : clz({x})"),
                34 => format!("(int({x}) < 0 ? (~{x} == 0u ? 0xffffffffu : clz(~{x})) : ({x} == 0u ? 0xffffffffu : clz({x})))"),
                _ => return Err(format!("unaryBits {opcode}")),
            };
            e.e_set(i, &s);
        }
        "binary" => {
            let (x, y) = (e.e_val(a[1])?, e.e_val(a[2])?);
            let s = match opcode {
                35 => format!("{}fmax({x}, {y})", math_ns()),
                36 => format!("{}fmin({x}, {y})", math_ns()),
                37 => format!("uint(max(int({x}), int({y})))"),
                38 => format!("uint(min(int({x}), int({y})))"),
                39 => format!("max({x}, {y})"),
                40 => format!("min({x}, {y})"),
                _ => return Err(format!("binary {opcode}")),
            };
            e.e_set(i, &s);
        }
        "tertiary" => {
            let (x, y, z) = (e.e_val(a[1])?, e.e_val(a[2])?, e.e_val(a[3])?);
            let s = match opcode {
                46 => format!("{}({x}, {y}, {z})", fmad()),
                48 | 49 => format!("{x} * {y} + {z}"),
                51 => format!("mb_ibfe({x}, {y}, {z})"),
                52 => format!("mb_ubfe({x}, {y}, {z})"),
                _ => return Err(format!("tertiary {opcode}")),
            };
            e.e_set(i, &s);
        }
        "quaternary" => {
            let (w, o, v, r) = (e.e_val(a[1])?, e.e_val(a[2])?, e.e_val(a[3])?, e.e_val(a[4])?);
            match opcode {
                53 => e.e_set(i, &format!("mb_bfi({w}, {o}, {v}, {r})")),
                _ => return Err(format!("quaternary {opcode}")),
            }
        }
        "legacyF32ToF16" => {
            let x = e.e_val(a[1])?;
            e.e_set(i, &format!("uint(as_type<ushort>(half({x})))"));
        }
        "legacyF16ToF32" => {
            let x = e.e_val(a[1])?;
            e.e_set(i, &format!("float(as_type<half>(ushort({x})))"));
        }
        "createHandleFromHeap" => {
            let idx = e.e_val(a[1])?;
            e.e_note_handle(i)?;
            e.e_set(i, &idx);
        }
        "createHandleFromBinding" => {
            e.e_note_handle(i)?;
            e.e_set(i, "0u");
        }
        "annotateHandle" => {
            let h = e.e_val(a[1])?;
            e.e_note_handle(i)?;
            e.e_set(i, &h);
            // A heap buffer view: its address and size loaded once, here.
            let hd = e.handle(V::Inst(i))?;
            if matches!(hd.res, Res::Heap { sampler: false }) && matches!(kind(hd), 11 | 12) {
                e.e_decl(&format!("  device uchar* hb{i};\n  uint hs{i};\n"));
                e.e_line(&format!("hb{i} = mb_heap[v{i}].va; hs{i} = uint(mb_heap[v{i}].meta);"));
                e.hoisted.insert(i);
            }
        }
        "cbufferLoadLegacy" => {
            let h = e.handle(a[1])?;
            let row = e.e_val(a[2])?;
            let base = cbuffer(e, h)?;
            let s = e.e_ty(ty)?;
            let fields = e.e_struct_fields(ty);
            let f = fields.first().copied().ok_or("an odd constant buffer return")?;
            let conv = if e.e_is_float(f) { "as_type<float4>" } else { "uint4" };
            e.e_line(&format!("{{ uint4 mb_r = {base}[{row}]; {} mb_c = {conv}(mb_r); v{i} = {s}{{mb_c.x, mb_c.y, mb_c.z, mb_c.w}}; }}", if e.e_is_float(f) { "float4" } else { "uint4" }));
        }
        "rawBufferLoad" | "bufferLoad" => load(e, i, family, a, ty)?,
        "rawBufferStore" | "bufferStore" => store(e, family, a)?,
        "textureLoad" => texture_load(e, i, a, ty)?,
        "textureStore" => texture_store(e, a)?,
        "sample" | "sampleBias" | "sampleGrad" | "sampleCmp" | "sampleCmpBias" | "sampleCmpGrad" | "sampleLevel"
        | "sampleCmpLevelZero" | "sampleCmpLevel" | "textureGather" | "textureGatherCmp" => {
            sample(e, i, family, a, ty)?
        }
        "getDimensions" => dimensions(e, i, a, ty)?,
        "atomicBinOp" | "atomicCompareExchange" => atomic(e, i, family, a)?,
        "barrier" => {
            let mode = e.e_int(a[1]).ok_or("a barrier mode not constant")?;
            let mut flags = Vec::new();
            if mode & 8 != 0 {
                flags.push("mem_flags::mem_threadgroup");
            }
            if mode & 6 != 0 {
                flags.push("mem_flags::mem_device");
                flags.push("mem_flags::mem_texture");
            }
            let flags = if flags.is_empty() { "mem_flags::mem_none".to_owned() } else { flags.join(" | ") };
            if mode & 1 != 0 {
                e.e_line(&format!("threadgroup_barrier({flags});"));
            } else if mode & 2 != 0 {
                e.e_line(&format!("atomic_thread_fence({flags}, memory_order_seq_cst, thread_scope_device);"));
            } else {
                e.e_line(&format!("atomic_thread_fence({flags}, memory_order_seq_cst, thread_scope_threadgroup);"));
            }
        }
        "waveIsFirstLane" => e.e_set(i, "simd_is_first()"),
        "waveGetLaneIndex" => e.e_set(i, LANE),
        "waveGetLaneCount" => e.e_set(i, "32u"),
        "waveAnyTrue" => {
            let c = e.e_val(a[1])?;
            e.e_set(i, &format!("simd_any({c})"));
        }
        "waveAllTrue" => {
            let c = e.e_val(a[1])?;
            e.e_set(i, &format!("simd_all({c})"));
        }
        "waveActiveAllEqual" => {
            let v = e.e_val(a[1])?;
            e.e_set(i, &format!("simd_all({v} == simd_broadcast_first({v}))"));
        }
        "waveActiveBallot" => {
            let c = e.e_val(a[1])?;
            let s = e.e_ty(ty)?;
            e.e_line(&format!(
                "{{ ulong mb_b = ulong(simd_ballot({c})); v{i} = {s}{{uint(mb_b), uint(mb_b >> 32), 0u, 0u}}; }}"
            ));
        }
        "waveReadLaneAt" => {
            let (v, l) = (e.e_val(a[1])?, e.e_val(a[2])?);
            e.e_set(i, &format!("simd_shuffle({v}, ushort({l}))"));
        }
        "waveReadLaneFirst" => {
            let v = e.e_val(a[1])?;
            e.e_set(i, &format!("simd_broadcast_first({v})"));
        }
        "waveActiveOp" | "wavePrefixOp" => {
            let v = a[1];
            let k = e.e_int(a[2]).ok_or("a wave operation not constant")?;
            let signed = e.e_int(a[3]).ok_or("a wave sign not constant")? == 0;
            let prefix = family == "wavePrefixOp";
            let float = e.e_is_float(ty);
            let x = if signed && !float { e.e_sval(v)? } else { e.e_val(v)? };
            let f = match (k, prefix) {
                (0, false) => "simd_sum",
                (1, false) => "simd_product",
                (2, false) => "simd_min",
                (3, false) => "simd_max",
                (0, true) => "simd_prefix_exclusive_sum",
                (1, true) => "simd_prefix_exclusive_product",
                _ => return Err(format!("wave operation {k}")),
            };
            let s = e.e_ty(ty)?;
            e.e_set(i, &format!("{s}({f}({x}))"));
        }
        "waveActiveBit" => {
            let v = e.e_val(a[1])?;
            let f = match e.e_int(a[2]).ok_or("a wave bit operation not constant")? {
                0 => "simd_and",
                1 => "simd_or",
                2 => "simd_xor",
                k => return Err(format!("wave bit operation {k}")),
            };
            e.e_set(i, &format!("{f}({v})"));
        }
        "waveAllBitCount" => {
            let c = e.e_val(a[1])?;
            e.e_set(i, &format!("popcount(ulong(simd_ballot({c})))"));
        }
        "wavePrefixBitCount" => {
            let c = e.e_val(a[1])?;
            e.e_set(i, &format!("uint(popcount(ulong(simd_ballot({c})) & ((1ul << {LANE}) - 1ul)))"));
        }
        "quadReadLaneAt" => {
            let (v, l) = (e.e_val(a[1])?, e.e_val(a[2])?);
            e.e_set(i, &format!("quad_shuffle({v}, ushort({l}))"));
        }
        "quadOp" => {
            let v = e.e_val(a[1])?;
            let m = match e.e_int(a[2]).ok_or("a quad operation not constant")? {
                0 => 1,
                1 => 2,
                2 => 3,
                k => return Err(format!("quad operation {k}")),
            };
            e.e_set(i, &format!("quad_shuffle_xor({v}, ushort({m}))"));
        }
        "isHelperLane" => e.e_set(i, "false"),
        _ => return Err(format!("dx.op.{op}")),
    }
    Ok(())
}

/// How `FMad` runs: fused, as Apple's converter gives it (`MACBOX_MSL_FMAD`
/// = `split` for a multiply then an add, to compare).
fn fmad() -> &'static str {
    static F: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    F.get_or_init(|| match std::env::var("MACBOX_MSL_FMAD").as_deref() {
        Ok("split") => "mb_mad_split",
        _ => "fma",
    })
}

/// The namespace of the math functions: `fast::`, as Apple's converter
/// gives them (`MACBOX_MSL_MATH`=`precise` or `default` to compare).
pub(super) fn math_ns() -> &'static str {
    static NS: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    NS.get_or_init(|| match std::env::var("MACBOX_MSL_MATH").as_deref() {
        Ok("precise") => "precise::",
        Ok("default") => "",
        // The converter's: air.fast_* for every math function.
        _ => "fast::",
    })
}

fn unary(e: &mut Emitter<'_>, i: u32, opcode: u32, a: &[V], ty: Ty) -> R {
    let x = e.e_val(a[1])?;
    if !e.e_is_float(ty) {
        return match opcode {
            30 => {
                e.e_set(i, &format!("reverse_bits({x})"));
                Ok(())
            }
            31 => {
                e.e_set(i, &format!("popcount({x})"));
                Ok(())
            }
            _ => Err(format!("unary {opcode} on integers")),
        };
    }
    let s = match opcode {
        6 => format!("{}fabs({x})", math_ns()),
        7 => format!("mb_saturate({x})"),
        12 => format!("{}cos({x})", math_ns()),
        13 => format!("{}sin({x})", math_ns()),
        14 => format!("{}tan({x})", math_ns()),
        15 => format!("{}acos({x})", math_ns()),
        16 => format!("{}asin({x})", math_ns()),
        17 => format!("{}atan({x})", math_ns()),
        21 => format!("{}exp2({x})", math_ns()),
        22 => format!("mb_frc({x})"),
        23 => format!("{}log2({x})", math_ns()),
        24 => format!("{}sqrt({x})", math_ns()),
        25 => format!("{}rsqrt({x})", math_ns()),
        26 => format!("{}rint({x})", math_ns()),
        27 => format!("{}floor({x})", math_ns()),
        28 => format!("{}ceil({x})", math_ns()),
        29 => format!("{}trunc({x})", math_ns()),
        _ => return Err(format!("unary {opcode}")),
    };
    e.e_set(i, &s);
    Ok(())
}

/// A constant buffer as a pointer to rows.
fn cbuffer(e: &mut Emitter<'_>, h: Handle) -> Result<String, String> {
    match h.res {
        Res::Bind { class: 2, space, register } if space == crate::emit::USER_DATA_SPACE => {
            Ok(format!("((constant uint4*)(mb_root + MB_ROOT_2_{space}_{register}))"))
        }
        Res::Bind { class: 2, space, register } => {
            Ok(format!("((device const uint4*)((constant MBPtr*)(mb_root + MB_ROOT_2_{space}_{register}))->p)"))
        }
        _ => {
            let _ = e;
            Err("a constant buffer from the heap".into())
        }
    }
}

/// A raw (or structured) buffer's first byte, and its size in bytes where
/// the host gives it (a heap view's entry; as the converter's bounds checks
/// read it: reads past it give 0, writes are dropped).
fn buffer_base(e: &mut Emitter<'_>, h: Handle, hv: V) -> Result<(String, Option<String>), String> {
    if let V::Inst(j) = hv
        && e.hoisted.contains(&j)
    {
        return Ok((format!("hb{j}"), Some(format!("hs{j}"))));
    }
    match h.res {
        Res::Heap { sampler: false } => {
            let idx = e.e_val(hv)?;
            Ok((format!("mb_heap[{idx}].va"), Some(format!("uint(mb_heap[{idx}].meta)"))))
        }
        Res::Bind { class: 0 | 1, space, register } => {
            Ok((format!("((constant MBPtr*)(mb_root + MB_ROOT_{}_{space}_{register}))->p", class_of(h)), None))
        }
        _ => Err("a buffer from an odd binding".into()),
    }
}

fn class_of(h: Handle) -> u8 {
    match h.res {
        Res::Bind { class, .. } => class,
        Res::Heap { .. } => 0,
    }
}

fn kind(h: Handle) -> u32 {
    h.props.0 & 0xFF
}

fn uav(h: Handle) -> bool {
    h.props.0 & 0x1000 != 0 || matches!(h.res, Res::Bind { class: 1, .. })
}

/// The MSL element type of a typed resource's component type.
fn elem(h: Handle) -> &'static str {
    match h.props.1 & 0xFF {
        2 | 4 | 6 => "int",
        3 | 5 | 7 => "uint",
        _ => "float",
    }
}

/// Reads of `count` dwords from `ptr` (a `device uchar*`) at byte `addr`,
/// within `size` bytes when given.
fn dwords(ptr: &str, size: Option<&str>, addr: &str, count: u32) -> Vec<String> {
    (0..count)
        .map(|k| {
            let at = if k == 0 { format!("({addr})") } else { format!("(({addr}) + {}u)", 4 * k) };
            match size {
                Some(n) => format!("mb_in({ptr}, {n}, {at})[{at} >> 2]"),
                None => format!("((device uint*)({ptr}))[{at} >> 2]"),
            }
        })
        .collect()
}

fn ret_fields(e: &mut Emitter<'_>, i: u32, ty: Ty, vals: &[String]) -> R {
    let fields = e.e_struct_fields(ty);
    let s = e.e_ty(ty)?;
    let mut parts = Vec::new();
    for (k, f) in fields.iter().enumerate() {
        let v = vals.get(k).cloned().unwrap_or_else(|| "0u".into());
        let part = if k < 4 && e.e_is_float(*f) {
            format!("as_type<float>(uint({v}))")
        } else if e.e_bits(*f) == Some(1) {
            format!("({v}) != 0u")
        } else {
            format!("uint({v})")
        };
        parts.push(part);
    }
    e.e_line(&format!("v{i} = {s}{{{}}};", parts.join(", ")));
    Ok(())
}

fn mask_count(mask: i64) -> Result<u32, String> {
    match mask {
        1 => Ok(1),
        3 => Ok(2),
        7 => Ok(3),
        15 => Ok(4),
        m => Err(format!("a buffer access mask {m}")),
    }
}

fn load(e: &mut Emitter<'_>, i: u32, family: &str, a: &[V], ty: Ty) -> R {
    let h = e.handle(a[1])?;
    match kind(h) {
        11 | 12 => {
            let (base, size) = buffer_base(e, h, a[1])?;
            let index = e.e_val(a[2])?;
            let addr = if kind(h) == 12 && !e.e_undef(a[3]) {
                let stride = h.props.1;
                let off = e.e_val(a[3])?;
                format!("({index} * {stride}u + {off})")
            } else {
                index
            };
            let count = if family == "rawBufferLoad" {
                mask_count(e.e_int(a[4]).ok_or("a load mask not constant")?)?
            } else {
                4
            };
            if let Some(n) = &size {
                e.e_line(&format!("{{ uint mb_b = {addr}; device uint* mb_q = mb_in({base}, {n}, mb_b); mb_b >>= 2;"));
                let mut vals: Vec<String> =
                    (0..count).map(|k| if k == 0 { "mb_q[mb_b]".to_owned() } else { format!("mb_q[mb_b + {k}u]") }).collect();
                vals.push("1u".into());
                ret_fields(e, i, ty, &vals)?;
                e.e_line("}");
                return Ok(());
            }
            let mut vals = dwords(&base, None, &addr, count);
            vals.push("1u".into());
            ret_fields(e, i, ty, &vals)
        }
        10 => {
            let idx = e.e_val(a[1 + 1])?;
            let t = texture_expr(e, h, a[1], "texture_buffer")?;
            let el = elem(h);
            e.e_line(&format!("{{ uint mb_i = uint({idx}); {el}4 mb_x = mb_i < {t}.get_width() ? {t}.read(mb_i) : {el}4(0);"));
            let vals = ["mb_x.x", "mb_x.y", "mb_x.z", "mb_x.w", "1u"].map(|s| conv_out(s, el));
            ret_fields(e, i, ty, &vals)?;
            e.e_line("}");
            Ok(())
        }
        k => Err(format!("a buffer load from kind {k}")),
    }
}

/// A component read from a texture, as the dword `ret_fields` takes.
fn conv_out(s: &str, el: &str) -> String {
    match el {
        "float" => format!("as_type<uint>({s})"),
        _ => format!("uint({s})"),
    }
}

fn conv_in(e: &mut Emitter<'_>, v: V, el: &str) -> Result<String, String> {
    let t = e.e_module().type_of(v);
    let x = e.e_val(v)?;
    let float = e.e_is_float(t);
    Ok(match (el, float) {
        ("float", true) | ("uint", false) => x,
        ("float", false) => format!("as_type<float>({x})"),
        ("uint", true) => format!("as_type<uint>({x})"),
        ("int", true) => format!("as_type<int>({x})"),
        _ => format!("int({x})"),
    })
}

fn store(e: &mut Emitter<'_>, family: &str, a: &[V]) -> R {
    let h = e.handle(a[1])?;
    let (vals, mask) = (&a[4..8], a[8]);
    let mask = e.e_int(mask).ok_or("a store mask not constant")?;
    match kind(h) {
        11 | 12 => {
            let (base, size) = buffer_base(e, h, a[1])?;
            let index = e.e_val(a[2])?;
            let addr = if kind(h) == 12 && !e.e_undef(a[3]) {
                let off = e.e_val(a[3])?;
                format!("({index} * {}u + {off})", h.props.1)
            } else {
                index
            };
            if let Some(n) = &size {
                e.e_line(&format!("if ({n} > ({addr}) + 3u) {{"));
            }
            for k in 0..4 {
                if mask >> k & 1 == 0 {
                    continue;
                }
                let v = vals[k];
                let t = e.e_module().type_of(v);
                let x = e.e_val(v)?;
                let x = if e.e_is_float(t) { format!("as_type<uint>({x})") } else { x };
                let at = if k == 0 { format!("({addr})") } else { format!("(({addr}) + {}u)", 4 * k) };
                e.e_line(&format!("((device uint*)({base}))[{at} >> 2] = {x};"));
            }
            if size.is_some() {
                e.e_line("}");
            }
            let _ = family;
            Ok(())
        }
        10 => {
            if mask != 15 {
                return Err("a typed buffer store of part of a texel".into());
            }
            let idx = e.e_val(a[2])?;
            let t = texture_expr(e, h, a[1], "texture_buffer")?;
            let el = elem(h);
            let mut c = Vec::new();
            for &v in vals {
                c.push(conv_in(e, v, el)?);
            }
            e.e_line(&format!("{t}.write({el}4({}), uint({idx}));", c.join(", ")));
            Ok(())
        }
        k => Err(format!("a buffer store to kind {k}")),
    }
}

/// The MSL texture type of a handle, of `family` when given (buffers).
fn texture_type(h: Handle, depth: bool) -> Result<String, String> {
    let el = elem(h);
    let access = if uav(h) { ", access::read_write" } else { "" };
    let base = match (kind(h), depth) {
        (1, false) => "texture1d",
        (2, false) => "texture2d",
        (3, false) => "texture2d_ms",
        (4, false) => "texture3d",
        (5, false) => "texturecube",
        (6, false) => "texture1d_array",
        (7, false) => "texture2d_array",
        (8, false) => "texture2d_ms_array",
        (9, false) => "texturecube_array",
        (10, false) => "texture_buffer",
        (2, true) => "depth2d",
        (5, true) => "depthcube",
        (7, true) => "depth2d_array",
        (9, true) => "depthcube_array",
        (k, d) => return Err(format!("a texture of kind {k} (depth {d})")),
    };
    if depth {
        return Ok(format!("{base}<float>"));
    }
    Ok(format!("{base}<{el}{access}>"))
}

fn texture_expr(e: &mut Emitter<'_>, h: Handle, hv: V, _family: &str) -> Result<String, String> {
    texture_expr_depth(e, h, hv, false)
}

fn texture_expr_depth(e: &mut Emitter<'_>, h: Handle, hv: V, depth: bool) -> Result<String, String> {
    let Res::Heap { sampler: false } = h.res else {
        return Err("a texture not from the heap".into());
    };
    let t = texture_type(h, depth)?;
    let idx = e.e_val(hv)?;
    Ok(format!("((constant MBTex<{t}>*)mb_heap_t)[{idx}].t"))
}

fn sampler_expr(e: &mut Emitter<'_>, sv: V) -> Result<String, String> {
    let s = e.handle(sv)?;
    match s.res {
        Res::Heap { sampler: true } => {
            let idx = e.e_val(sv)?;
            Ok(format!("mb_sheap[{idx}].s"))
        }
        Res::Bind { class: 3, register, .. } => Ok(format!("((constant MBSamplers*)(mb_root + MB_SAMPLERS))->p[{register}].s")),
        _ => Err("a sampler from an odd binding".into()),
    }
}

/// Coordinates `c` (as many as the kind takes) and the array index.
fn coords_f(e: &mut Emitter<'_>, h: Handle, c: &[V], t: &str) -> Result<(String, Option<String>), String> {
    let n = match kind(h) {
        1 | 6 => 1,
        2 | 7 => 2,
        4 | 5 | 9 => 3,
        k => return Err(format!("sampling a texture of kind {k}")),
    };
    // A NaN coordinate samples at 0 (the converter's flag 32, as it does it).
    let mut parts = Vec::new();
    for &v in &c[..n] {
        parts.push(format!("mb_nz({})", e.e_val(v)?));
    }
    let coord = if n == 1 { parts[0].clone() } else { format!("float{n}({})", parts.join(", ")) };
    let array = match kind(h) {
        6 | 7 => Some(c[n]),
        9 => Some(c[3]),
        _ => None,
    };
    let _ = t;
    let array = match array {
        Some(v) => {
            let x = e.e_val(v)?;
            Some(format!("uint(fast::rint({x}))"))
        }
        None => None,
    };
    Ok((coord, array))
}

/// The gradients of an implicit-LOD sample (`sample`, `sampleBias`,
/// `sampleCmp`: the coordinates' differences across the 2x2 quad of lanes,
/// coarse unless `MACBOX_MSL_DERIV=fine`), scaled by the bias and the
/// sampler's own (its entry's metadata, as the converter's LOD-bias flag
/// reads it); or a `sampleGrad`'s own.
fn gradients(e: &mut Emitter<'_>, i: u32, h: Handle, family: &str, a: &[V], at: usize, coord: &str) -> Result<String, String> {
    let (n, g) = match kind(h) {
        2 | 7 => (2, "gradient2d"),
        4 => (3, "gradient3d"),
        5 | 9 => (3, "gradientcube"),
        k => return Err(format!("gradients of kind {k}")),
    };
    let ft = format!("float{n}");
    if family.ends_with("Grad") {
        let mut dx = Vec::new();
        let mut dy = Vec::new();
        for k in 0..n {
            dx.push(e.e_val(a[at + k])?);
            dy.push(e.e_val(a[at + 3 + k])?);
        }
        return Ok(format!("{g}({ft}({}), {ft}({}))", dx.join(", "), dy.join(", ")));
    }
    let fine = std::env::var("MACBOX_MSL_DERIV").is_ok_and(|v| v == "fine");
    e.e_line(&format!("{ft} mb_c{i} = {coord};"));
    if fine {
        e.e_line(&format!("{ft} mb_dx{i} = quad_shuffle(mb_c{i}, ushort(({LANE} & 2u) | 1u)) - quad_shuffle(mb_c{i}, ushort({LANE} & 2u));"));
        e.e_line(&format!("{ft} mb_dy{i} = quad_shuffle(mb_c{i}, ushort(({LANE} & 1u) | 2u)) - quad_shuffle(mb_c{i}, ushort({LANE} & 1u));"));
    } else {
        e.e_line(&format!("{ft} mb_dx{i} = quad_shuffle(mb_c{i}, ushort(1)) - quad_shuffle(mb_c{i}, ushort(0));"));
        e.e_line(&format!("{ft} mb_dy{i} = quad_shuffle(mb_c{i}, ushort(2)) - quad_shuffle(mb_c{i}, ushort(0));"));
    }
    let sb = sampler_bias(e, a[2])?;
    let bias = if family.ends_with("Bias") { format!("({sb} + {})", e.e_val(a[at])?) } else { sb };
    e.e_line(&format!("{{ float mb_b = {bias}; if (mb_b != 0.0f) {{ float mb_s = exp2(mb_b); mb_dx{i} *= mb_s; mb_dy{i} *= mb_s; }} }}"));
    Ok(format!("{g}(mb_dx{i}, mb_dy{i})"))
}

fn sampler_bias(e: &mut Emitter<'_>, sv: V) -> Result<String, String> {
    let s = e.handle(sv)?;
    Ok(match s.res {
        Res::Heap { sampler: true } => format!("as_type<float>(uint(mb_sheap[{}].meta))", e.e_val(sv)?),
        Res::Bind { register, .. } => format!("as_type<float>(uint(((constant MBSamplers*)(mb_root + MB_SAMPLERS))->p[{register}].meta))"),
        _ => return Err("a sampler from an odd binding".into()),
    })
}

fn offsets(e: &mut Emitter<'_>, h: Handle, o: &[V]) -> Result<Option<String>, String> {
    let n = match kind(h) {
        1 | 6 => 1,
        2 | 7 => 2,
        4 => 3,
        _ => return Ok(None),
    };
    let mut parts = Vec::new();
    let mut any = false;
    for &v in &o[..n] {
        if e.e_undef(v) {
            parts.push(0);
            continue;
        }
        let k = e.e_int(v).ok_or("a texel offset not constant")?;
        // Four-bit signed, as the hardware takes them.
        let k = ((k as i32) << 28) >> 28;
        any |= k != 0;
        parts.push(k);
    }
    if !any {
        return Ok(None);
    }
    Ok(Some(if n == 1 {
        format!("{}", parts[0])
    } else {
        format!("int{n}({})", parts.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(", "))
    }))
}

fn sample(e: &mut Emitter<'_>, i: u32, family: &str, a: &[V], ty: Ty) -> R {
    let h = e.handle(a[1])?;
    let cmp = family.starts_with("sampleCmp") || family == "textureGatherCmp";
    let t = texture_expr_depth(e, h, a[1], cmp)?;
    let s = sampler_expr(e, a[2])?;
    let (coord, array) = coords_f(e, h, &a[3..7], &t)?;
    let mut args = vec![s, coord];
    if let Some(ar) = array {
        args.push(ar);
    }
    let gather = family.starts_with("textureGather");
    let off = if gather { offsets(e, h, &a[7..9])? } else { offsets(e, h, &a[7..10])? };
    // The view's minimum LOD (its entry's metadata, as the converter's
    // LOD-clamp flag reads it).
    // The sampler's LOD bias (its entry's metadata) is added to an explicit
    // LOD, as the converter's flag 8 does it; comparisons take none.
    match family {
        "sampleLevel" => {
            if kind(h) != 1 {
                let lod = e.e_val(a[10])?;
                let b = sampler_bias(e, a[2])?;
                args.push(format!("level({lod} + {b})"));
            }
        }
        "sampleCmpLevelZero" => {
            let c = e.e_val(a[10])?;
            args.push(c);
            args.push("level(0.0f)".into());
        }
        "sampleCmpLevel" => {
            let (c, lod) = (e.e_val(a[10])?, e.e_val(a[11])?);
            args.push(c);
            args.push(format!("level({lod})"));
        }
        "textureGatherCmp" => {
            let c = e.e_val(a[10])?;
            args.push(c);
        }
        "sample" | "sampleBias" | "sampleGrad" | "sampleCmp" | "sampleCmpBias" | "sampleCmpGrad" => {
            if cmp {
                let c = e.e_val(a[10])?;
                args.insert(args.len(), c);
            }
            let at = if cmp { 11 } else { 10 };
            if kind(h) != 1 {
                let g = gradients(e, i, h, family, a, at, &args[1].clone())?;
                args.push(g);
                // The instruction's clamp (last argument), and the view's.
                let clamp = a[a.len() - 1];
                if !e.e_undef(clamp) {
                    args.push(format!("min_lod_clamp({})", e.e_val(clamp)?));
                }
            }
        }
        _ => {}
    }
    if let Some(o) = off {
        args.push(o);
    } else if gather && matches!(kind(h), 2 | 7) {
        args.push("int2(0)".into());
    }
    let el = if cmp { "float" } else { elem(h) };
    let call = match family {
        "sampleLevel" | "sample" | "sampleBias" | "sampleGrad" => format!("{t}.sample({})", args.join(", ")),
        _ if family.starts_with("sampleCmp") => format!("{t}.sample_compare({})", args.join(", ")),
        "textureGather" => {
            let ch = e.e_int(a[9]).ok_or("a gather channel not constant")?;
            let comp = ["x", "y", "z", "w"].get(ch as usize).ok_or("a gather channel past w")?;
            format!("{t}.gather({}, component::{comp})", args.join(", "))
        }
        _ => format!("{t}.gather_compare({})", args.join(", ")),
    };
    if family.starts_with("sampleCmp") {
        e.e_line(&format!("{{ float mb_x = {call};"));
        let vals = ["mb_x", "mb_x", "mb_x", "mb_x", "1u"].map(|s| conv_out(s, "float"));
        ret_fields(e, i, ty, &vals)?;
    } else {
        e.e_line(&format!("{{ {el}4 mb_x = {call};"));
        let vals = ["mb_x.x", "mb_x.y", "mb_x.z", "mb_x.w", "1u"].map(|s| conv_out(s, el));
        ret_fields(e, i, ty, &vals)?;
    }
    e.e_line("}");
    Ok(())
}

/// Integer coordinates of a load or store, the array index and (loads)
/// the level or sample.
fn coords_u(e: &mut Emitter<'_>, h: Handle, c: &[V], o: Option<&[V]>) -> Result<(String, Option<String>), String> {
    let n = match kind(h) {
        1 | 6 | 10 => 1,
        2 | 3 | 7 | 8 => 2,
        4 => 3,
        k => return Err(format!("a texel of kind {k}")),
    };
    let mut parts = Vec::new();
    for k in 0..n {
        let mut x = e.e_val(c[k])?;
        if let Some(o) = o
            && !e.e_undef(o[k])
        {
            let off = e.e_int(o[k]).ok_or("a texel offset not constant")?;
            if off != 0 {
                x = format!("({x} + {:#x}u)", off as i32 as u32);
            }
        }
        parts.push(x);
    }
    let coord = if n == 1 { format!("uint({})", parts[0]) } else { format!("uint{n}({})", parts.join(", ")) };
    let array = match kind(h) {
        6 => Some(e.e_val(c[1])?),
        7 | 8 => Some(e.e_val(c[2])?),
        _ => None,
    };
    Ok((coord, array))
}

fn texture_load(e: &mut Emitter<'_>, i: u32, a: &[V], ty: Ty) -> R {
    let h = e.handle(a[1])?;
    let t = texture_expr(e, h, a[1], "")?;
    let (coord, array) = coords_u(e, h, &a[3..6], Some(&a[6..9]))?;
    let mut args = vec![coord];
    if let Some(ar) = array {
        args.push(ar);
    }
    let multisample = matches!(kind(h), 3 | 8);
    if multisample || (!uav(h) && !matches!(kind(h), 1 | 6 | 10)) {
        let m = e.e_val(a[2])?;
        args.push(m);
    }
    let el = elem(h);
    // A writable view's earlier writes by this thread are seen (the
    // converter fences there too).
    if uav(h) {
        e.e_line(&format!("{t}.fence();"));
    }
    e.e_line(&format!("{{ {el}4 mb_x = {t}.read({});", args.join(", ")));
    let vals = ["mb_x.x", "mb_x.y", "mb_x.z", "mb_x.w", "1u"].map(|s| conv_out(s, el));
    ret_fields(e, i, ty, &vals)?;
    e.e_line("}");
    Ok(())
}

fn texture_store(e: &mut Emitter<'_>, a: &[V]) -> R {
    let h = e.handle(a[1])?;
    let mask = e.e_int(a[9]).ok_or("a texture store mask not constant")?;
    if mask != 15 {
        return Err("a texture store of part of a texel".into());
    }
    let t = texture_expr(e, h, a[1], "")?;
    let (coord, array) = coords_u(e, h, &a[2..5], None)?;
    let el = elem(h);
    let mut c = Vec::new();
    for &v in &a[5..9] {
        c.push(conv_in(e, v, el)?);
    }
    let mut args = vec![format!("{el}4({})", c.join(", ")), coord];
    if let Some(ar) = array {
        args.push(ar);
    }
    // Writes outside the view are dropped (as D3D and the converter's
    // bounds checks have it; Metal leaves them undefined).
    e.e_line(&format!("{t}.write({});", args.join(", ")));
    Ok(())
}

fn dimensions(e: &mut Emitter<'_>, i: u32, a: &[V], ty: Ty) -> R {
    let h = e.handle(a[1])?;
    let s = e.e_ty(ty)?;
    if matches!(kind(h), 11 | 12) {
        let Res::Heap { .. } = h.res else { return Err("the size of a root buffer".into()) };
        let idx = e.e_val(a[1])?;
        e.e_line(&format!("v{i} = {s}{{uint(mb_heap[{idx}].meta), 0u, 0u, 0u}};"));
        return Ok(());
    }
    let t = texture_expr(e, h, a[1], "")?;
    let mip = e.e_val(a[2])?;
    let (w, hh, d, levels) = match kind(h) {
        1 => (format!("{t}.get_width()"), "0u".into(), "0u".into(), "1u".to_owned()),
        2 | 5 => (format!("{t}.get_width({mip})"), format!("{t}.get_height({mip})"), "0u".into(), format!("{t}.get_num_mip_levels()")),
        7 | 9 => (
            format!("{t}.get_width({mip})"),
            format!("{t}.get_height({mip})"),
            format!("{t}.get_array_size()"),
            format!("{t}.get_num_mip_levels()"),
        ),
        4 => (
            format!("{t}.get_width({mip})"),
            format!("{t}.get_height({mip})"),
            format!("{t}.get_depth({mip})"),
            format!("{t}.get_num_mip_levels()"),
        ),
        3 => (format!("{t}.get_width()"), format!("{t}.get_height()"), "0u".into(), format!("{t}.get_num_samples()")),
        10 => (format!("{t}.get_width()"), "0u".into(), "0u".into(), "0u".into()),
        k => return Err(format!("the size of a texture of kind {k}")),
    };
    let levels = if uav(h) && !matches!(kind(h), 3) { "0u".to_owned() } else { levels };
    e.e_line(&format!("v{i} = {s}{{uint({w}), uint({hh}), uint({d}), uint({levels})}};"));
    Ok(())
}

fn atomic(e: &mut Emitter<'_>, i: u32, family: &str, a: &[V]) -> R {
    let h = e.handle(a[1])?;
    let (c, rest) = if family == "atomicBinOp" { (&a[3..6], &a[6..]) } else { (&a[2..5], &a[5..]) };
    let (ptr, guard) = match kind(h) {
        11 | 12 => {
            let (base, size) = buffer_base(e, h, a[1])?;
            let mut addr = e.e_val(c[0])?;
            if kind(h) == 12 && !e.e_undef(c[1]) {
                let off = e.e_val(c[1])?;
                addr = format!("({addr} * {}u + {off})", h.props.1);
            }
            let guard = size.map(|n| format!("{n} > ({addr}) + 3u"));
            (format!("&((device atomic_uint*)({base}))[({addr}) >> 2]"), guard)
        }
        1 | 2 | 4 | 6 | 7 => return texture_atomic(e, i, family, h, a, c, rest),
        k => return Err(format!("an atomic on kind {k}")),
    };
    let (open, close) = match &guard {
        Some(g) => (format!("v{i} = 0u; if ({g}) {{ "), " }".to_owned()),
        None => (String::new(), String::new()),
    };
    if family == "atomicCompareExchange" {
        let (cmp, new) = (e.e_val(rest[0])?, e.e_val(rest[1])?);
        e.e_line(&format!(
            "{open}{{ uint mb_e = {cmp}; while (!atomic_compare_exchange_weak_explicit({ptr}, &mb_e, {new}, memory_order_relaxed, memory_order_relaxed) && mb_e == {cmp}) {{}} v{i} = mb_e; }}{close}"
        ));
        return Ok(());
    }
    let op = e.e_int(a[2]).ok_or("an atomic operation not constant")?;
    let signed = matches!(op, 4 | 5);
    let v = if signed { e.e_sval(rest[0])? } else { e.e_val(rest[0])? };
    let ptr = if signed { ptr.replace("atomic_uint", "atomic_int") } else { ptr };
    let f = match op {
        0 => "atomic_fetch_add_explicit",
        1 => "atomic_fetch_and_explicit",
        2 => "atomic_fetch_or_explicit",
        3 => "atomic_fetch_xor_explicit",
        4 | 6 => "atomic_fetch_min_explicit",
        5 | 7 => "atomic_fetch_max_explicit",
        8 => "atomic_exchange_explicit",
        k => return Err(format!("atomic operation {k}")),
    };
    e.e_line(&format!("{open}v{i} = uint({f}({ptr}, {v}, memory_order_relaxed));{close}"));
    Ok(())
}

fn texture_atomic(e: &mut Emitter<'_>, i: u32, family: &str, h: Handle, a: &[V], c: &[V], rest: &[V]) -> R {
    let t = texture_expr(e, h, a[1], "")?;
    let (coord, array) = coords_u(e, h, c, None)?;
    let mut at = coord;
    if let Some(ar) = array {
        at = format!("{at}, uint({ar})");
    }
    let el = elem(h);
    if el == "float" {
        return Err("an atomic on a float texture".into());
    }
    if family == "atomicCompareExchange" {
        let (cmp, new) = (conv_in(e, rest[0], el)?, conv_in(e, rest[1], el)?);
        e.e_line(&format!(
            "{{ {el}4 mb_e = {el}4({cmp}); while (!{t}.atomic_compare_exchange_weak({at}, &mb_e, {new}) && mb_e.x == {el}({cmp})) {{}} v{i} = uint(mb_e.x); }}"
        ));
        return Ok(());
    }
    let v = conv_in(e, rest[0], el)?;
    let f = match e.e_int(a[2]).ok_or("an atomic operation not constant")? {
        0 => "atomic_fetch_add",
        1 => "atomic_fetch_and",
        2 => "atomic_fetch_or",
        3 => "atomic_fetch_xor",
        4 | 6 => "atomic_fetch_min",
        5 | 7 => "atomic_fetch_max",
        8 => "atomic_exchange",
        k => return Err(format!("atomic operation {k}")),
    };
    e.e_set(i, &format!("uint({t}.{f}({at}, {v}).x)"));
    Ok(())
}
