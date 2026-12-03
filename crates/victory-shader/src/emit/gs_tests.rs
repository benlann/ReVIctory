//! Geometry programs (the GS half of the console's merged ES+GS stage) as
//! DXIL geometry shaders, end to end: a hand-written program in the
//! console compiler's shape (the merged prologue, the driver's ring-table
//! load, input vertices read from LDS at the offsets in v0 and v1, output
//! vertices written to LDS and emitted with `s_sendmsg`), translated,
//! validated by `dxil.dll` when present, and drawn on the host GPU.

#[cfg(windows)]
use super::bitcode::{Attr, Term};
use super::container::{self, SigElement};
#[cfg(windows)]
use super::shader::Shader;
use super::{HostShader, emit};
use crate::dxbc::{Container, FourCC};
use crate::native::{GsIo, HwStage, NativeProgram, StageIo};
use crate::{ShaderError, io, resource, spill, structure};

/// `ds_read2_b32 v[dst:dst+1], v<addr> offset0:o0 offset1:o1`.
fn read2(dst: u32, addr: u32, o0: u32, o1: u32) -> [u32; 2] {
    [0xD8DC_0000 | o1 << 8 | o0, dst << 24 | addr]
}

/// `ds_write2_b32 v<addr>, v<d0>, v<d1> offset0:o0 offset1:o1`.
fn write2(addr: u32, d0: u32, d1: u32, o0: u32, o1: u32) -> [u32; 2] {
    [0xD838_0000 | o1 << 8 | o0, d1 << 16 | d0 << 8 | addr]
}

const EMIT: u32 = 0xBF90_0022; // s_sendmsg sendmsg(MSG_GS, GS_OP_EMIT, 0)
const CUT: u32 = 0xBF90_0012; // s_sendmsg sendmsg(MSG_GS, GS_OP_CUT, 0)

/// A wave64 geometry program of triangles in, a three-vertex strip out,
/// two rows a vertex (a position and a float4): output vertex k is input
/// vertex k's position with input vertex (k + 1) % 3's second row, so the
/// strip is the input triangle with its colours turned one corner on.
fn turning_program() -> Vec<u32> {
    let mut w = vec![
        0x9400_FF03,
        0x0008_0008, // s_bfe_i32 s0, s3, 0x80008
        0x92FE_8000, // s_bfm_b64 exec, s0, 0
        0xBF06_C000, // s_cmp_eq_u32 s0, 64
        0x85FE_7EC1, // s_cselect_b64 exec, -1, exec
        0x8701_FF09,
        0x0000_00FF, // s_and_b32 s1, s9, 0xff
        0xBE80_0308, // s_mov_b32 s0, s8
        0xD765_0002,
        0x0001_00C1, // v_mbcnt_lo_u32_b32 v2, -1, 0
        0xF400_0000,
        0xFA00_00B8, // s_load_dword s0, s[0:1], 0xb8
        0x3406_0082, // v_lshlrev_b32 v3, 2, v0
        0x3402_0282, // v_lshlrev_b32 v1, 2, v1
        0xBE81_0382, // s_mov_b32 s1, 2
        0xD766_0002,
        0x0002_04C1, // v_mbcnt_hi_u32_b32 v2, -1, v2
        0x3410_00F9,
        0x0586_0601, // v_lshlrev_b32 v8, s1, v0 src1_sel:WORD_1 (vertex 1)
        0x3614_06FF,
        0x0003_FFFC, // v_and_b32 v10, 0x3fffc, v3 (vertex 0)
        0x360C_02FF,
        0x0003_FFFC, // v_and_b32 v6, 0x3fffc, v1 (vertex 2)
        0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
        0x8F00_8800, // s_lshl_b32 s0, s0, 8
        0x8100_0200, // s_add_i32 s0, s0, s2
        0xD543_000C,
        0x0002_04FF,
        0x0000_0060, // v_mad_u32_u24 v12, 0x60, v2, s0
    ];
    // Input vertex k (at v10, v8, v6) into v[16 + 8k .. 24 + 8k].
    let inputs = [(10, 16), (8, 24), (6, 32)];
    for (addr, base) in inputs {
        for pair in 0..4 {
            w.extend(read2(base + 2 * pair, addr, 2 * pair, 2 * pair + 1));
        }
    }
    w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    for k in 0..3u32 {
        let position = inputs[k as usize].1;
        let colour = inputs[(k as usize + 1) % 3].1 + 4;
        let at = 8 * k;
        w.extend(write2(12, position, position + 1, at, at + 1));
        w.extend(write2(12, position + 2, position + 3, at + 2, at + 3));
        w.extend(write2(12, colour, colour + 1, at + 4, at + 5));
        w.extend(write2(12, colour + 2, colour + 3, at + 6, at + 7));
        w.push(EMIT);
    }
    w.extend([
        CUT,
        0xBF8C_0000, // s_waitcnt 0
        0xBF90_0003, // s_sendmsg sendmsg(MSG_GS_DONE, GS_OP_NOP)
        0xBF81_0000, // s_endpgm
    ]);
    w
}

fn element(name: &str, kind: u8, row: u32, interp: u8) -> SigElement {
    SigElement {
        name: name.into(),
        index: 0,
        kind,
        comp: 9,
        interp,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0xF,
        half: false,
    }
}

/// A position and a colour, as the console's signatures name them.
fn rows() -> Vec<SigElement> {
    vec![element("SV_Position", 3, 0, 0), element("COLOR", 0, 1, 0)]
}

/// `PSV0` of a geometry stage: `input` primitive (3 triangles), `topology`
/// (5 triangle strips), stream mask 1, a position, `max` vertices.
fn psv0(input: u32, topology: u32, max: u16) -> Vec<u8> {
    let words = [
        28u32,
        input,
        topology,
        1,
        1,
        0,
        u32::MAX,
        2 | u32::from(max) << 16,
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The program translated from a container with `psv` and stage data
/// `gs`.
fn translate(words: &[u32], psv: &[u8], gs: GsIo) -> Result<HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Gs,
        wave64: true,
        vgprs: 40,
        layout: vec![],
        used: vec![],
        io: StageIo::Gs(gs),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let (isg1, osg1) = (
        container::signature(&rows(), true),
        container::signature(&rows(), false),
    );
    let bytes = crate::dxbc::build(&[
        (FourCC::ISG1, &isg1),
        (FourCC::OSG1, &osg1),
        (FourCC::PSV0, psv),
    ]);
    let c = Container::parse(&bytes)?;
    let p = spill::build(&native)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    emit(&c, &native, &p, &st, &io, &res)
}

const STRIP: GsIo = GsIo {
    max_vertices: 3,
    vertex_dwords: 8,
    primitive_dwords: 24,
};

/// The I/O raising places every LDS read at its vertex and row, and every
/// write at its output dword.
#[test]
fn geometry_lds_accesses_are_placed() {
    let words = turning_program();
    let native = NativeProgram {
        stage: HwStage::Gs,
        wave64: true,
        vgprs: 40,
        layout: vec![],
        used: vec![],
        io: StageIo::Gs(STRIP),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = spill::build(&native).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let g = io.geometry.expect("a geometry program's accesses");
    // Four reads of each vertex, from its start; vertices 0, 1, 2 in order.
    let vertices: Vec<u8> = g.reads.iter().map(|r| r.1).collect();
    assert_eq!(vertices, [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
    assert!(g.reads.iter().all(|r| r.2 == 0));
    assert_eq!(g.writes.len(), 12);
    // Three emits, a cut, the end of the program.
    let messages: Vec<u16> = g.messages.iter().map(|m| m.1).collect();
    assert_eq!(messages, [0x22, 0x22, 0x22, 0x12, 0x03]);
}

/// The translation is a geometry shader of triangles in and three strip
/// vertices out, with the console's signatures; `dxil.dll`, where there
/// is one, takes it. A container that says points, or stage data that
/// disagrees with it, is refused.
#[test]
fn a_geometry_program_is_a_geometry_shader() {
    let gs = translate(&turning_program(), &psv0(3, 5, 3), STRIP).unwrap();
    assert_eq!(gs.stage, HwStage::Gs);
    let c = Container::parse(&gs.dxil).unwrap();
    // Program version: geometry (2), shader model 6.6.
    assert_eq!(c.part(FourCC::DXIL).unwrap().data[..4], [0x66, 0, 2, 0]);
    let psv = c.part(FourCC::PSV0).unwrap().data;
    // Triangles in, triangle strips out, stream 0, a position.
    assert_eq!(psv[4..17], [3, 0, 0, 0, 5, 0, 0, 0, 1, 0, 0, 0, 1]);
    // Geometry stage, three vertices, two inputs, two outputs.
    assert_eq!(psv[28..34], [2, 0, 3, 0, 2, 2]);
    #[cfg(windows)]
    if let Ok(mut v) =
        super::validator::Validator::load(super::validator::Validator::default_path().as_deref())
    {
        v.validate(&mut gs.dxil.clone()).unwrap();
    }
    let refused = |psv: &[u8], io: GsIo| match translate(&turning_program(), psv, io) {
        Err(ShaderError::Unsupported { .. }) => {}
        other => panic!("not refused: {:?}", other.map(|s| s.stage)),
    };
    refused(&psv0(1, 5, 3), STRIP);
    refused(&psv0(3, 3, 3), STRIP);
    refused(&psv0(3, 5, 4), STRIP);
    refused(
        &psv0(3, 5, 3),
        GsIo {
            primitive_dwords: 20,
            ..STRIP
        },
    );
}

/// A pass-through stage of ours: each output element from the input of the
/// same id, four float channels.
#[cfg(windows)]
fn pass(
    pixel: bool,
    inputs: Vec<SigElement>,
    outputs: Vec<SigElement>,
    copies: &[(u32, u32)],
) -> HostShader {
    let mut s = Shader::new(pixel);
    s.inputs = inputs;
    s.outputs = outputs;
    let b = s.entry;
    for &(from, to) in copies {
        for col in 0..4 {
            let args = [s.m.i32(from), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
            let v = s.op(b, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let args = [s.m.i32(to), s.m.i32(0), s.m.i8(col), v];
            s.op(b, "storeOutput.f32", Attr::NoUnwind, s.t.void, 5, &args);
        }
    }
    s.m.terminate(b, Term::Ret);
    HostShader {
        stage: if pixel { HwStage::Ps } else { HwStage::Vs },
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        ray_queries: Default::default(),
    }
}

/// On the host GPU: the triangle drawn through the translated geometry
/// stage is the triangle drawn without it with its colours turned one
/// corner on, texel for texel. So each input vertex is read where the
/// program reads it, each output row lands in its output, and the vertices
/// go out in the order they were emitted.
#[test]
#[cfg(windows)]
fn the_geometry_stage_draws_what_it_emits() {
    use super::host::{Draw, Host};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_SHADER_VISIBILITY_GEOMETRY, D3D12_SHADER_VISIBILITY_PIXEL,
        D3D12_SHADER_VISIBILITY_VERTEX,
    };
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 device; skipped");
        return;
    };
    let gs = translate(&turning_program(), &psv0(3, 5, 3), STRIP).unwrap();
    let vertex_in = vec![element("POSITION", 0, 0, 0), element("COLOR", 0, 1, 0)];
    let vertex_out = vec![element("SV_Position", 3, 0, 4), element("COLOR", 0, 1, 2)];
    let vs = pass(false, vertex_in, vertex_out.clone(), &[(0, 0), (1, 1)]);
    let mut pixel_in = vertex_out;
    pixel_in[0].usage = 0;
    let target = SigElement {
        interp: 0,
        ..element("SV_Target", 16, 0, 0)
    };
    let ps = pass(true, pixel_in, vec![target], &[(1, 0)]);
    let root = host
        .root_signature_for(&[
            (&vs, D3D12_SHADER_VISIBILITY_VERTEX),
            (&gs, D3D12_SHADER_VISIBILITY_GEOMETRY),
            (&ps, D3D12_SHADER_VISIBILITY_PIXEL),
        ])
        .unwrap();
    // A triangle over the whole 8 x 8 target, a colour at each corner.
    let corners = [(-1.0f32, -1.0f32), (-1.0, 3.0), (3.0, -1.0)];
    let colours = [
        [1.0f32, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
    ];
    let draw = |gs: Option<&[u8]>, turn: usize| {
        let vertices: Vec<f32> = (0..3)
            .flat_map(|k| {
                let (x, y) = corners[k];
                let c = colours[(k + turn) % 3];
                [x, y, 0.5, 1.0, c[0], c[1], c[2], c[3]]
            })
            .collect();
        let pso = host
            .pipeline_with_gs(&root, &vs.dxil, gs, &ps.dxil)
            .unwrap_or_else(|e| panic!("pipeline: {e}"));
        host.draw(
            &root,
            &pso,
            &Draw {
                roots: Vec::new(),
                textures: &[],
                samplers: &[],
                vertices: &vertices,
                stride: 32,
                size: (8, 8),
                mesh_groups: 0,
            },
        )
        .unwrap_or_else(|e| panic!("draw: {e}"))
    };
    let through = draw(Some(&gs.dxil[..]), 0);
    let turned = draw(None, 1);
    let plain = draw(None, 0);
    for (i, (a, b)) in through.iter().zip(&turned).enumerate() {
        assert!(
            a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5),
            "texel {i}: {a:?} through the stage, {b:?} turned without it"
        );
    }
    assert!(
        through.iter().all(|t| t[3] == 1.0),
        "the stage left texels undrawn"
    );
    assert_ne!(through, plain, "the stage turned nothing");
}
