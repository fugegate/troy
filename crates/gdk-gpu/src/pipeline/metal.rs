//! mac: a title pipeline as a Metal pipeline (`MACBOX_GPU=metal`).
//!
//! The same stages and root signature as the D3D12 path (`super::layout`);
//! each stage's part of the root signature goes into that stage's DXIL
//! container, and Apple's shader converter turns the containers into Metal
//! programs (`crate::metal`). The render state becomes Metal's: target
//! formats and blending in the pipeline, depth and stencil in a state of
//! their own, and the rasterizer state the recorder sets with each draw.
//!
//! Rectangle lists take the geometry shader the D3D12 path gives them
//! (`gdk_shader::emit::rectangle_gs`), run through the converter's
//! geometry emulation: the vertex shader as an object program, the geometry
//! shader as a mesh program. Quads are drawn as triangle lists, as on the
//! D3D12 path.
//!
//! Input layouts are Metal's vertex fetch (`metal-bridge.sh`): each element
//! by its semantic, the title's slot at buffer 6 + slot, strides with each
//! draw's buffers. Not yet: input layouts in rectangle lists; such
//! pipelines are refused and counted ([`refused`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gdk_shader::emit::root::{Visibility, with_root_signature};
use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::host::{GraphicsState, QUADS, RECTANGLES, host_blend};
use super::layout::{Layout, layout};
use crate::metal::format::{self, mtl};
use crate::metal::stream::GeometrySizes;
use crate::metal::{DepthArgs, Handle, Program, RenderTargets, VertexInput, blend_word};

/// What a draw sets besides the pipeline: `MTLCullMode`, `MTLWinding`,
/// `MTLTriangleFillMode`, depth bias, slope and clamp, `MTLDepthClipMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Raster {
    pub(crate) cull: u64,
    pub(crate) winding: u64,
    pub(crate) fill: u64,
    pub(crate) bias: [f32; 3],
    pub(crate) clip: u64,
}

/// A title pipeline on Metal.
pub(crate) struct MetalPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    /// The compute or render pipeline.
    pub(crate) handle: Handle,
    /// A compute program's or a mesh program's thread-group size.
    pub(crate) threads: [u64; 3],
    /// The depth-stencil state (0: none, for compute).
    pub(crate) depth: Handle,
    pub(crate) raster: Raster,
    /// Where each stage's bindings are (the stages in `stages`' order).
    pub(crate) layout: Layout,
    pub(crate) stages: Vec<(Arc<Shader>, Visibility)>,
    /// A pipeline with a geometry program: its draw sizes. Its vertex
    /// program's arguments go to the object stage.
    pub(crate) geometry: Option<GeometrySizes>,
    /// The title's vertex buffer slots its input layout reads (bit per slot).
    pub(crate) vertex_slots: u32,
    /// Per-vertex input elements `(slot, byte_offset, dxgi_format)` when this
    /// is a rectangle-list pipeline with an input layout (expanded to triangles
    /// by `crate::primitive::expand_rects` on `DrawInstanced`).
    pub(crate) rect_inputs: Vec<(u32, u32, u32)>,
    /// Per-stage GPU address of its static samplers' table (in `stages` order,
    /// matching `layout.root.for_stage(v).samplers`), which the converter reads
    /// after that stage's root arguments (0: none).
    pub(crate) static_samplers: Vec<u64>,
    /// What a rectangle-list form needs, for a pipeline without an input
    /// layout or geometry program that the title may draw as a rectangle
    /// list all the same (D3D12X lets the topology differ from the
    /// pipeline's type), and that form once made ([`MetalPipeline::rect_geometry`]).
    rect_source: Option<Arc<RectSource>>,
    rect_form: Arc<RectForm>,
}

/// A vertex program's translated DXIL and the containers and targets its
/// pipeline was made from (fork 9f6283e).
struct RectSource {
    vertex_dxil: Vec<u8>,
    vertex: Vec<u8>,
    fragment: Option<Vec<u8>>,
    targets: RenderTargets,
}

/// The rectangle-list form, made on a thread of its own (see
/// [`MetalPipeline::rect_geometry`]): once made, whether it was asked for,
/// and whether its pipeline was dropped and the form's handle let go.
#[derive(Default)]
struct RectForm {
    made: std::sync::OnceLock<Option<(Handle, GeometrySizes)>>,
    started: std::sync::atomic::AtomicBool,
    dropped: std::sync::atomic::AtomicBool,
    released: std::sync::atomic::AtomicBool,
}

impl RectForm {
    /// Lets the form's pipeline go, once, if it was made and its owner dropped.
    fn release_if_dropped(&self) {
        if self.dropped.load(Ordering::SeqCst)
            && let Some(Some((h, _))) = self.made.get()
            && !self.released.swap(true, Ordering::SeqCst)
        {
            crate::metal::memory::bury(*h);
        }
    }
}

/// Makes the rectangle-list form of a vertex pipeline: the rectangle
/// geometry program after its vertex program, through geometry emulation.
fn make_rect_form(src: &RectSource) -> Option<(Handle, GeometrySizes)> {
    let m = crate::metal::metal()?;
    let gs = match gdk_shader::emit::rectangle_gs(&src.vertex_dxil) {
        Ok(gs) => gs,
        Err(e) => {
            tracing::warn!(error = %e, "metal: no rectangle geometry shader for a pipeline drawn as a rectangle list");
            return None;
        }
    };
    let first = Program::Geometry { vertex: &src.vertex, geometry: &gs };
    match m.render_pipeline(first, src.fragment.as_deref(), &src.targets, &[]) {
        Ok(p) => {
            MADE[3].fetch_add(1, Ordering::Relaxed);
            Some((p.handle, p.threads))
        }
        Err(e) => {
            tracing::warn!(error = %e, "metal: rectangle-list form of a pipeline refused");
            None
        }
    }
}

impl MetalPipeline {
    /// The render pipeline and draw sizes to draw this pipeline as a
    /// rectangle list: its own if it has a geometry program, else a form
    /// with the rectangle geometry program (the same program `new` gives
    /// rectangle-list pipelines), made at the first such draw. `None` if
    /// there is none or it is not made yet (the draw is dropped, as for any
    /// pipeline not ready). The recorder (`list::metal`, `geometry_draw` and
    /// the pipeline it sets) asks for it.
    ///
    /// The form is made on a thread of its own: the first draw that asks
    /// waits for it only as long as a first use waits for any graphics
    /// pipeline (`make::first_use_budget`), so a conversion and Metal build
    /// never hold the recording thread longer than that.
    pub(crate) fn rect_geometry(&self) -> Option<(Handle, GeometrySizes)> {
        if let Some(sizes) = self.geometry {
            return Some((self.handle, sizes));
        }
        let src = self.rect_source.as_ref()?;
        let form = &self.rect_form;
        if let Some(made) = form.made.get() {
            return *made;
        }
        if !form.started.swap(true, Ordering::Relaxed) {
            let (thread_src, thread_form) = (src.clone(), form.clone());
            let spawned = std::thread::Builder::new().name("gdk-rect-form".into()).spawn(move || {
                let _ = thread_form.made.set(make_rect_form(&thread_src));
                thread_form.release_if_dropped();
            });
            if spawned.is_err() {
                let _ = form.made.set(make_rect_form(src));
            }
            let budget = super::make::first_use_budget();
            let started = std::time::Instant::now();
            while form.made.get().is_none() && started.elapsed() < budget {
                std::thread::sleep(std::time::Duration::from_micros(500));
            }
        }
        form.made.get().copied().flatten()
    }
}

/// An input layout as the bridge takes it, its slots, and per-vertex
/// `(slot, byte_offset, dxgi_format)` descriptors for rectangle expansion;
/// `None` for one Metal's vertex fetch cannot read (a format, more than 16
/// elements or slots past 15).
fn vertex_inputs(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Option<(Vec<VertexInput>, u32, Vec<(u32, u32, u32)>)> {
    if inputs.len() > 16 {
        return None;
    }
    let mut ends = [0u64; 16];
    let mut slots = 0u32;
    let mut out = Vec::new();
    let mut rect_elems = Vec::new();
    for e in inputs {
        let slot = e.InputSlot as usize;
        if slot >= 16 {
            return None;
        }
        let format = format::vertex(e.Format.0 as u32)?;
        let bytes = crate::resource::element(e.Format.0 as u32)?.0;
        // D3D12_APPEND_ALIGNED_ELEMENT: after the slot's last element, aligned up to 4 bytes.
        let align = bytes.clamp(1, 4);
        let offset = if e.AlignedByteOffset == u32::MAX {
            ends[slot].next_multiple_of(align)
        } else {
            u64::from(e.AlignedByteOffset)
        };
        ends[slot] = offset + bytes;
        // SAFETY: the element's name points into the state's own strings.
        let semantic = unsafe { e.SemanticName.to_string() }.ok()?;
        let name = format!("{}{}", semantic.to_ascii_lowercase(), e.SemanticIndex);
        let instanced = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        if !instanced {
            rect_elems.push((slot as u32, offset as u32, e.Format.0 as u32));
        }
        let mut input = VertexInput {
            format,
            offset,
            slot: slot as u64,
            instanced: u64::from(instanced),
            step_rate: u64::from(e.InstanceDataStepRate),
            ..Default::default()
        };
        let n = name.len().min(39);
        input.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        out.push(input);
        slots |= 1 << slot;
    }
    Some((out, slots, rect_elems))
}

impl Drop for MetalPipeline {
    // Lists recorded or running may still use it (command buffers keep no
    // references): released frames on (`metal::memory::bury`).
    fn drop(&mut self) {
        for h in [self.handle, self.depth] {
            if h != 0 {
                crate::metal::memory::bury(h);
            }
        }
        // The form's thread may still be making it: whichever of the two
        // sees it made after the pipeline is dropped lets it go.
        self.rect_form.dropped.store(true, Ordering::SeqCst);
        self.rect_form.release_if_dropped();
    }
}

/// Pipelines made: compute, vertex, mesh, geometry.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Pipelines refused: input layout, rectangle list, unsupported/converter, untranslated stage, mesh>32KiB.
static REFUSED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// (compute, vertex, mesh, geometry) pipelines made so far.
pub(crate) fn made() -> [u64; 4] {
    MADE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

/// (input_layout, rect_list, unsupported_or_converter, untranslated, mesh_over_32k) pipelines refused so far.
pub(crate) fn refused() -> [u64; 5] {
    REFUSED.each_ref().map(|r| r.load(Ordering::Relaxed))
}

fn refuse(why: usize, text: &str, shaders: &[Arc<Shader>]) -> Option<MetalPipeline> {
    REFUSED[why.min(REFUSED.len() - 1)].fetch_add(1, Ordering::Relaxed);
    tracing::debug!(why, ?shaders, "metal: pipeline refused: {text}");
    None
}

/// `D3D12_BLEND` as `MTLBlendFactor`.
fn blend_factor(b: D3D12_BLEND) -> u64 {
    match b.0 {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 8,
        8 => 9,
        9 => 6,
        10 => 7,
        11 => 10,
        14 => 11,
        15 => 12,
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        20 => 13,
        21 => 14,
        _ => 1,
    }
}

/// `D3D12_BLEND_OP` as `MTLBlendOperation`.
fn blend_op(o: D3D12_BLEND_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(4)
}

/// `D3D12_COMPARISON_FUNC` as `MTLCompareFunction` (0, none, as always).
pub(crate) fn compare(c: D3D12_COMPARISON_FUNC) -> u64 {
    match c.0 {
        1..=8 => c.0 as u64 - 1,
        _ => 7,
    }
}

/// `D3D12_STENCIL_OP` as `MTLStencilOperation`.
fn stencil_op(o: D3D12_STENCIL_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(7)
}

/// The D3D12 write mask (red 1, green 2, blue 4, alpha 8) as Metal's
/// (red 8, green 4, blue 2, alpha 1).
fn write_mask(m: u8) -> u64 {
    u64::from(m & 1) << 3 | u64::from(m & 2) << 1 | u64::from(m & 4) >> 1 | u64::from(m & 8) >> 3
}

/// The targets, blending, depth state and raster state of `g`.
fn graphics(g: &GraphicsState) -> Result<(RenderTargets, DepthArgs, bool, Raster), &'static str> {
    let mut t = RenderTargets { samples: u64::from(g.samples.Count.max(1)), ..Default::default() };
    let blend = host_blend(&g.blend, &g.targets);
    let independent = blend.IndependentBlendEnable.as_bool();
    for i in 0..(g.targets.NumRenderTargets as usize).min(8) {
        let format = format::pixel(g.targets.RTFormats[i].0 as u32);
        if format == mtl::INVALID && g.targets.RTFormats[i].0 != 0 {
            return Err("a target format Metal has not");
        }
        t.colors[i] = format;
        let b = &blend.RenderTarget[if independent { i } else { 0 }];
        t.blend[i] = blend_word(
            b.BlendEnable.as_bool(),
            [blend_factor(b.SrcBlend), blend_factor(b.DestBlend), blend_op(b.BlendOp)],
            [blend_factor(b.SrcBlendAlpha), blend_factor(b.DestBlendAlpha), blend_op(b.BlendOpAlpha)],
            write_mask(b.RenderTargetWriteMask),
        );
    }
    t.alpha_to_coverage = blend.AlphaToCoverageEnable.as_bool();
    let depth_format = format::pixel(g.depth_format.0 as u32);
    if format::has_depth(depth_format) {
        t.depth = depth_format;
    }
    let stencil_target = format::has_stencil(depth_format);
    if stencil_target {
        t.stencil = depth_format;
    }
    t.topology = match g.topology.0 {
        0..=3 => g.topology.0 as u64,
        QUADS | RECTANGLES => 3,
        _ => return Err("a topology Metal has not"),
    };
    let d = &g.depth;
    let depth_on = d.DepthEnable.as_bool() && t.depth != 0;
    let stencil_on = d.StencilEnable.as_bool() && stencil_target;
    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
        [stencil_op(f.StencilFailOp), stencil_op(f.StencilDepthFailOp), stencil_op(f.StencilPassOp), compare(f.StencilFunc)]
    };
    let depth = DepthArgs {
        compare: if depth_on { compare(d.DepthFunc) } else { 7 },
        write: u64::from(depth_on && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL),
        stencil: u64::from(stencil_on),
        front: face(&d.FrontFace),
        back: face(&d.BackFace),
        read_mask: u64::from(d.StencilReadMask),
        write_mask: u64::from(d.StencilWriteMask),
        ..Default::default()
    };
    let r = &g.rasterizer;
    let raster = Raster {
        cull: match r.CullMode.0 {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        winding: u64::from(r.FrontCounterClockwise.as_bool()),
        fill: u64::from(r.FillMode == D3D12_FILL_MODE_WIREFRAME),
        bias: [r.DepthBias as f32, r.SlopeScaledDepthBias, r.DepthBiasClamp],
        clip: u64::from(!r.DepthClipEnable.as_bool()),
    };
    Ok((t, depth, depth_on || stencil_on, raster))
}

impl MetalPipeline {
    /// A Metal pipeline for one compute shader, or vertex (or mesh) and
    /// pixel shaders with the graphics state `g`; `None` (said once per
    /// reason, counted in [`refused`]) when it cannot be made.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<MetalPipeline> {
        let m = crate::metal::metal()?;
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse(2, "only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        let mut stages: Vec<(Arc<Shader>, Visibility)> = if let Some(cs) = compute {
            vec![(cs.clone(), Visibility::All)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms.clone(), Visibility::Mesh),
                (None, Some(vs)) => (vs.clone(), Visibility::Vertex),
                (None, None) => return refuse(2, "no vertex or mesh shader", shaders),
            };
            let mut v = vec![first];
            v.extend(find("pixel").map(|ps| (ps.clone(), Visibility::Pixel)));
            v
        };
        if stages.iter().any(|(s, _)| s.translated().is_none()) {
            return refuse(3, "a stage not translated", shaders);
        }
        // Mesh outputs over Metal's 32 KiB: translated again together with
        // the pixel shader, as the D3D12 path does.
        if let Some(ms) = mesh.filter(|_| super::link_mesh_outputs())
            && let Some(bytes) = gdk_shader::emit::mesh_outputs(&ms.translated()?.host.dxil)
                .map(|o| o.bytes().max(o.metal_bytes()))
            && bytes > super::link_mesh_over()
            && let Some((ms, ps)) = super::translate_linked(ms, find("pixel").map(Arc::as_ref))
        {
            stages = vec![(ms, Visibility::Mesh)];
            stages.extend(ps.map(|ps| (ps, Visibility::Pixel)));
        }
        if mesh.is_some()
            && super::refuse_over_limit_mesh()
            && let Some(o) = gdk_shader::emit::mesh_outputs(&stages[0].0.translated()?.host.dxil)
            && o.metal_bytes() > gdk_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            tracing::warn!(
                mesh = %stages[0].0.hash,
                bytes = o.bytes(),
                metal_bytes = o.metal_bytes(),
                "metal: refusing mesh pipeline still over Metal's 32 KiB limit after linking"
            );
            return refuse(4, "mesh outputs over 32 KiB", shaders);
        }
        let host: Vec<(&gdk_shader::emit::HostShader, Visibility)> =
            stages.iter().map(|(s, v)| Some((&s.translated()?.host, *v))).collect::<Option<_>>()?;
        let layout = layout(&host, compute.is_some(), true);
        let stage_samplers = |v: Visibility| {
            let s = layout.root.for_stage(v).samplers;
            if s.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&s).unwrap_or(0) }
        };
        // mac, title-specific (`MACBOX_SHADER_REPLACE`): a stage's compiled
        // replacement in place of its translation's code. A pipeline that
        // cannot be made with one is made again from the translations.
        let replaced: Vec<Option<Arc<Vec<u8>>>> = stages
            .iter()
            .zip(&host)
            .map(|((s, _), (h, _))| crate::shader_replace::code(&s.hash, s.stage, &h.dxil))
            .collect();
        let withdraw = |why: &str| {
            let mut any = false;
            for ((s, _), _) in stages.iter().zip(&replaced).filter(|(_, r)| r.is_some()) {
                any |= crate::shader_replace::withdraw(&s.hash, s.stage, why);
            }
            any
        };
        let container = |i: usize| {
            let (shader, v) = host[i];
            let code = replaced[i].as_ref().map_or(&shader.dxil, |code| &**code);
            with_root_signature(code, &layout.root.for_stage(v).serialize())
        };
        // mac (`MACBOX_SHADER_BACKEND=msl`): a compute program's MSL source,
        // with its root arguments' offsets, for the bridge to compile in
        // place of its DXIL; the DXIL way for any other, and for one whose
        // MSL pipeline Metal will not make.
        let msl_root = layout.root.for_stage(Visibility::All);
        let msl_way = |c: Vec<u8>| -> (Vec<u8>, bool) {
            match compute.filter(|cs| crate::msl_backend::allowed(&cs.hash)) {
                Some(_) => match gdk_shader::emit::msl::with_prelude(&c, &msl_root) {
                    Some(m) => (m, true),
                    None => (c, false),
                },
                None => (gdk_shader::emit::msl::without_source(&c), false),
            }
        };
        if compute.is_some() {
            let c = match container(0).map(msl_way) {
                Ok((c, true)) => match m.compute_pipeline_checked(&c, bounds_checked(&stages[0].0.hash)) {
                    Ok(_) => Ok(c),
                    Err(e) => {
                        tracing::warn!(error = %e, ?shaders, "metal: MSL pipeline refused; the DXIL way instead");
                        Ok(gdk_shader::emit::msl::without_source(&c))
                    }
                },
                Ok((c, false)) => Ok(c),
                Err(e) => Err(e),
            };
            let c = match c {
                Ok(c) => c,
                Err(_) if withdraw("its container would not take the root signature") => return Self::new(shaders, g),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: a translated container would not take its root signature");
                    return refuse(2, "container", shaders);
                }
            };
            let compute_samplers = vec![stage_samplers(Visibility::All)];
            return match m.compute_pipeline_checked(&c, bounds_checked(&stages[0].0.hash)) {
                Ok(p) => {
                    note_stats_key(&stages[0].0.hash, &c, p.threads);
                    Some(count_made(0, MetalPipeline {
                    compute: true,
                    mesh: false,
                    handle: p.handle,
                    threads: p.threads,
                    depth: 0,
                    raster: Raster::default(),
                    layout,
                    stages,
                    geometry: None,
                    vertex_slots: 0,
                    rect_inputs: Vec::new(),
                    static_samplers: compute_samplers,
                    rect_source: None,
                    rect_form: Arc::default(),
                }))
                }
                Err(e) if withdraw(&format!("Metal would not make its compute pipeline ({e})")) => Self::new(shaders, g),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: compute pipeline refused");
                    refuse(2, "compute pipeline", shaders)
                }
            };
        }
        let Some(g) = g else {
            return refuse(2, "a graphics pipeline without its state", shaders);
        };
        let Some((inputs, vertex_slots, rect_elems)) = vertex_inputs(&g.inputs) else {
            return refuse(0, "an input layout Metal's vertex fetch cannot read", shaders);
        };
        let rect_inputs = if !inputs.is_empty() && g.topology.0 == RECTANGLES { rect_elems } else { Vec::new() };
        // Rectangle lists without input layouts: the geometry shader that adds
        // each rectangle's fourth corner, as on the D3D12 path (which refuses
        // those whose pixel shader reads non-provoking vertex values too).
        // Rectangle lists with input layouts run as plain vertex pipelines and
        // expand rectangles into triangles at submission (`primitive::expand_rects`).
        let geometry = if inputs.is_empty() && g.topology.0 == RECTANGLES {
            if stages[0].1 != Visibility::Vertex {
                return refuse(1, "a rectangle list without a vertex shader", shaders);
            }
            if host.get(1).is_some_and(|(ps, _)| gdk_shader::emit::needs_vertex_deltas(&ps.dxil)) {
                return refuse(1, "non-provoking vertex values in a rectangle list", shaders);
            }
            match gdk_shader::emit::rectangle_gs(&host[0].0.dxil) {
                Ok(gs) => Some(gs),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: no rectangle geometry shader");
                    return refuse(1, "no rectangle geometry shader", shaders);
                }
            }
        } else {
            None
        };
        let (targets, depth_args, depth_used, raster) = match graphics(g) {
            Ok(t) => t,
            Err(why) => return refuse(2, why, shaders),
        };
        let containers: Option<Vec<Vec<u8>>> = (0..host.len()).map(|i| container(i).ok()).collect();
        let Some(containers) = containers else {
            if withdraw("its container would not take the root signature") {
                return Self::new(shaders, Some(g));
            }
            return refuse(2, "container", shaders);
        };
        let is_mesh = stages[0].1 == Visibility::Mesh;
        let fragment = (containers.len() > 1).then(|| containers[1].as_slice());
        let first = match &geometry {
            Some(gs) => Program::Geometry { vertex: &containers[0], geometry: gs },
            None if is_mesh => Program::Mesh(&containers[0]),
            None => Program::Vertex(&containers[0]),
        };
        let pipeline = match m.render_pipeline(first, fragment, &targets, &inputs) {
            Ok(p) => p,
            Err(e) if withdraw(&format!("Metal would not make its render pipeline ({e})")) => {
                return Self::new(shaders, Some(g));
            }
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "metal: render pipeline refused");
                return refuse(2, "render pipeline", shaders);
            }
        };
        // A vertex pipeline without an input layout: kept able to become a
        // rectangle list's (as `geometry` above would have made it), unless
        // its pixel shader reads non-provoking vertex values.
        let rect_source = (!is_mesh
            && inputs.is_empty()
            && geometry.is_none()
            && !host.get(1).is_some_and(|(ps, _)| gdk_shader::emit::needs_vertex_deltas(&ps.dxil)))
        .then(|| {
            Arc::new(RectSource {
                vertex_dxil: host[0].0.dxil.clone(),
                vertex: containers[0].clone(),
                fragment: containers.get(1).cloned(),
                targets,
            })
        });
        let depth = if depth_used { m.depth_state(depth_args).unwrap_or(0) } else { 0 };
        let static_samplers = stages.iter().map(|&(_, v)| stage_samplers(v)).collect();
        Some(count_made(if geometry.is_some() { 3 } else if is_mesh { 2 } else { 1 }, MetalPipeline {
            compute: false,
            mesh: is_mesh,
            handle: pipeline.handle,
            threads: pipeline.threads,
            depth,
            raster,
            layout,
            stages,
            geometry: geometry.map(|_| pipeline.threads),
            vertex_slots,
            rect_inputs,
            static_samplers,
            rect_source,
            rect_form: Arc::default(),
        }))
    }
}

/// What tells this pipeline's Metal pipeline apart from others: its
/// shaders, and of the graphics state only what [`MetalPipeline::new`]
/// hands the bridge's pipeline (targets, blending, sample count,
/// alpha-to-coverage, topology class, vertex fetch, and whether a rectangle
/// geometry program is added). Depth and stencil (a state object of their
/// own) and the rasterizer state (set with each draw) are left out, so
/// pipelines that differ only there are one Metal pipeline: the ahead-of-
/// time pass compiles one of them, and the run finds the others in the
/// binary archives. `None` when the state is one Metal refuses.
pub(crate) fn metal_key(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<[u8; 32]> {
    let mut h = blake3::Hasher::new();
    for s in shaders {
        h.update(s.stage.as_bytes());
        h.update(&s.full_hash);
    }
    if let Some(g) = g {
        let (targets, _, _, _) = graphics(g).ok()?;
        let (inputs, _, _) = vertex_inputs(&g.inputs)?;
        let rect = inputs.is_empty() && g.topology.0 == RECTANGLES;
        h.update(format!("{targets:?} {inputs:?} {rect}").as_bytes());
    }
    Some(*h.finalize().as_bytes())
}

/// mac, title-specific (`MACBOX_METAL_BOUNDS_SHADERS`, upstream #106):
/// compute shaders, by the first 16 hex digits of their container's BLAKE3
/// (`*`: all), that keep the shader converter's bounds checks, which
/// `MACBOX_METAL_FAST_IR` drops for speed. For programs that read a buffer
/// past its end and need the zeros D3D12 gives there (a probe record read at
/// the index meaning "no probe" floods night scenes with garbage light).
/// `tools/macos/run.sh` sets the list for the title; unset, none.
fn bounds_checked(hash: &str) -> bool {
    static LIST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    listed(LIST.get_or_init(|| std::env::var("MACBOX_METAL_BOUNDS_SHADERS").unwrap_or_default()), hash)
}

/// Whether `list` (hashes separated by commas or spaces, `*` for all)
/// names `hash`.
fn listed(list: &str, hash: &str) -> bool {
    list.split(|c: char| c == ',' || c.is_whitespace())
        .any(|h| h == "*" || (!h.is_empty() && h.eq_ignore_ascii_case(hash)))
}

/// The name the bridge's profiler gives a compute pipeline made from
/// `container` in its `gpu_hot/frame` lines (`metal-bridge.sh`,
/// `gprof_note_cpipe`): the low 32 bits of an FNV-1a hash of the container's
/// first 4096 bytes, xored with its length times the FNV prime.
fn stats_key(container: &[u8]) -> u32 {
    const PRIME: u64 = 1_099_511_628_211;
    let mut h: u64 = 14_695_981_039_346_656_037;
    for &b in container.iter().take(4096) {
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    (h ^ (container.len() as u64).wrapping_mul(PRIME)) as u32
}

/// With `MACBOX_METAL_STATS` at 2 or more: which title program each name
/// in the profiler's `gpu_hot/frame` compute list is, said once per
/// pipeline made.
fn note_stats_key(hash: &str, container: &[u8], threads: [u64; 3]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        std::env::var("MACBOX_METAL_STATS").ok().and_then(|v| v.trim().parse::<u32>().ok()).is_some_and(|v| v >= 2)
    });
    if on {
        tracing::info!(
            hash,
            key = format_args!("{:08x}", stats_key(container)),
            ?threads,
            bytes = container.len(),
            "metal: compute program's name in gpu_hot/frame"
        );
    }
}

/// Counts a pipeline made of kind `kind` (compute, vertex, mesh, geometry).
fn count_made(kind: usize, p: MetalPipeline) -> MetalPipeline {
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_profilers_name_of_a_compute_pipeline_is_the_bridges_hash() {
        // FNV-1a of nothing, xored with a length of 0.
        assert_eq!(stats_key(&[]), 14_695_981_039_346_656_037u64 as u32);
        // One byte: ((offset ^ b) * prime) ^ (1 * prime).
        let prime = 1_099_511_628_211u64;
        let one = ((14_695_981_039_346_656_037u64 ^ 0x44).wrapping_mul(prime) ^ prime) as u32;
        assert_eq!(stats_key(&[0x44]), one);
        // Only the first 4096 bytes and the length count.
        let mut long = vec![7u8; 5000];
        let a = stats_key(&long);
        long[4999] = 9;
        assert_eq!(stats_key(&long), a);
        long[4095] = 9;
        assert_ne!(stats_key(&long), a);
        assert_ne!(stats_key(&long[..4999]), stats_key(&long));
    }

    #[test]
    fn bounds_shader_lists_name_hashes_or_everything() {
        assert!(!listed("", "0123456789abcdef"));
        assert!(!listed(" , ", ""));
        assert!(listed("fedcba9876543210, 0123456789ABCDEF", "0123456789abcdef"));
        assert!(listed("fedcba9876543210 0123456789abcdef", "0123456789abcdef"));
        assert!(!listed("fedcba9876543210", "0123456789abcdef"));
        assert!(listed("*", "0123456789abcdef"));
    }

    #[test]
    fn d3d12_render_state_values_become_metals() {
        // ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DEST_COLOR, BLEND_FACTOR.
        let got: Vec<u64> = [1, 2, 5, 6, 9, 14].iter().map(|&b| blend_factor(D3D12_BLEND(b))).collect();
        assert_eq!(got, [0, 1, 4, 5, 6, 11]);
        assert_eq!(blend_op(D3D12_BLEND_OP_REV_SUBTRACT), 2);
        assert_eq!(compare(D3D12_COMPARISON_FUNC_LESS_EQUAL), 3);
        assert_eq!(compare(D3D12_COMPARISON_FUNC(0)), 7);
        assert_eq!(stencil_op(D3D12_STENCIL_OP_REPLACE), 2);
        assert_eq!(write_mask(0xf), 0xf);
        assert_eq!(write_mask(1), 8, "red");
        assert_eq!(write_mask(8), 1, "alpha");
    }

    #[test]
    fn graphics_state_becomes_targets_depth_and_raster() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        g.targets.RTFormats[1] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(10);
        g.depth_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.FrontCounterClockwise = true.into();
        let (t, d, used, r) = graphics(&g).unwrap();
        assert_eq!(t.colors[..3], [mtl::RGBA8_UNORM, mtl::RGBA16_FLOAT, 0]);
        assert_eq!((t.depth, t.stencil), (mtl::DEPTH32_FLOAT_STENCIL8, mtl::DEPTH32_FLOAT_STENCIL8));
        assert_eq!(t.topology, 3);
        assert!(used);
        assert_eq!((d.compare, d.write, d.stencil), (1, 1, 0), "less, written, no stencil");
        assert_eq!((r.cull, r.winding, r.clip), (0, 1, 0));
        // D3D12's default blend: one, zero, add, every channel.
        assert_eq!(t.blend[0], blend_word(false, [1, 0, 0], [1, 0, 0], 15));
    }

    /// Pipelines that differ only in depth, stencil or rasterizer state are
    /// one Metal pipeline; another target format or blend is another.
    #[test]
    fn metal_keys_leave_out_what_draws_set() {
        let shaders = [Shader::for_test_hash("vertex", [1; 32]), Shader::for_test_hash("pixel", [2; 32])];
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let base = metal_key(&shaders, Some(&g)).unwrap();
        g.rasterizer.CullMode = D3D12_CULL_MODE_FRONT;
        g.rasterizer.DepthBias = 7;
        g.depth.DepthEnable = true.into();
        g.depth.StencilEnable = true.into();
        assert_eq!(metal_key(&shaders, Some(&g)), Some(base));
        g.blend.RenderTarget[0].BlendEnable = true.into();
        assert_ne!(metal_key(&shaders, Some(&g)), Some(base));
        g.blend.RenderTarget[0].BlendEnable = false.into();
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(10);
        assert_ne!(metal_key(&shaders, Some(&g)), Some(base));
        let other = [Shader::for_test_hash("vertex", [1; 32]), Shader::for_test_hash("pixel", [3; 32])];
        assert_ne!(metal_key(&other, Some(&g)), metal_key(&shaders, Some(&g)));
        assert!(metal_key(&[Shader::for_test_hash("compute", [4; 32])], None).is_some());
    }

    #[test]
    fn append_aligned_vertex_elements_align_to_four_bytes() {
        use windows::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        let name = c"TEXCOORD";
        let desc = [
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT(61), // R8_UNORM (1 byte)
                InputSlot: 0,
                AlignedByteOffset: u32::MAX,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT(41), // R32_FLOAT (4 bytes)
                InputSlot: 0,
                AlignedByteOffset: u32::MAX,
                ..Default::default()
            },
        ];
        let (inputs, slots, _) = vertex_inputs(&desc).expect("vertex inputs");
        assert_eq!(slots, 1);
        assert_eq!(inputs[0].offset, 0);
        assert_eq!(inputs[1].offset, 4);
    }
}
