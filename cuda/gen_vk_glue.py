#!/usr/bin/env python3
"""Generate cuda/vk_glue.go: Vulkan glue for the 65 k_*_async entry points.

The CUDA build compiles *_wrapper.go (nvcc produces k_*_async). The Vulkan
build must provide the same symbols from Go. This generator extracts the
exact wrapper signatures from the *_wrapper.go files (so hand-written call
sites compile unchanged) and pairs each one with its verified .comp shader
(from vkbackend/testdata + vulkan-verify, embedded via vulkan.ShaderSource).

Two kinds of bodies:

  AUTO     The shader's push-constant fields match the wrapper's scalar
           arguments by name, pointer args match bindings 1:1, and the
           dispatch is derivable (1D: N / 3D: Nx,Ny,Nz / grid-stride:
           cfg.Grid). Emitted mechanically.

  MANUAL   Kernels with *Null flags (scalar-or-array duality), extra push
           constants (mu0, prefac), or name aliases. Hand-written bodies
           live in MANUAL_BODIES below, modeled on the verified dispatch
           tests in vkbackend/*_test.go.

Anything neither AUTO nor MANUAL gets a panic stub naming the kernel, so
failures are loud and specific.

Usage:  python3 gen_vk_glue.py > vk_glue.go && gofmt -w vk_glue.go
"""
import re, os, sys

CUDA_DIR = os.path.dirname(os.path.abspath(__file__))
SHADERS_DIR = os.path.join(CUDA_DIR, "..", "vulkan", "shaders")

# k_ name -> shader file (in vulkan/shaders/)
SHADER_MAP = {
    "addcubicanisotropy2": "cubicanisotropy2.comp",
    "adddmi": "dmi.comp",
    "adddmibulk": "dmibulk.comp",
    "addexchange": "exchange.comp",
    "addmagnetoelasticfield": "magnetoelasticfield.comp",
    "addslonczewskitorque2": "slonczewski2.comp",
    "adduniaxialanisotropy2": "uniaxialanisotropy2.comp",
    "addzhanglitorque2": "zhangli2.comp",
    "cellindices": "cellindices.comp",
    "copypadmul2": "copypadmul2.comp",
    "copyunpad": "copyunpad.comp",
    "crop": "crop.comp",
    "crossproduct": "crossproduct.comp",
    "dotproduct": "dotproduct.comp",
    "exchangedecode": "exchangedecode.comp",
    "getmagnetoelasticforce": "magnetoelasticforce.comp",
    "kernmulC": "kernmulc.comp",
    "kernmulRSymm2Dxy": "kernmulrsymm2dxy.comp",
    "kernmulRSymm2Dz": "kernmulrsymm2dz.comp",
    "kernmulRSymm3D": "kernmulrsymm3d.comp",
    "llnoprecess": "llnoprecess.comp",
    "lltorque2": "lltorque2.comp",
    "madd2": "madd2.comp",
    "madd3": "madd3.comp",
    "madd4": "madd4.comp",
    "madd5": "madd5.comp",
    "madd6": "madd6.comp",
    "madd7": "madd7.comp",
    "maxangle": "maxangle.comp",
    "minimize": "minimize.comp",
    "mul": "mul.comp",
    "normalize": "normalize.comp",
    "pointwise_div": "div.comp",
    "reducedot": "reducedot.comp",
    "reducemaxabs": "reducemaxabs.comp",
    "reducemaxdiff": "reducemaxdiff.comp",
    "reducemaxvecdiff2": "reducemaxvecdiff2.comp",
    "reducemaxvecnorm2": "reducemaxvecnorm2.comp",
    "reducesum": "reducesum.comp",
    "regionadds": "regionadds.comp",
    "regionaddv": "regionaddv.comp",
    "regiondecode": "regiondecode.comp",
    "regionselect": "regionselect.comp",
    "resize": "resize.comp",
    "scaleemergentfield": "hopfindex-solidangle-fourier-scale.comp",
    "setemergentmagneticfieldfivepoint": "hopf-emergentmagneticfieldfivepoint.comp",
    "setemergentmagneticfieldsolidangle": "hopf-emergentmagneticfield-solidangle.comp",
    "setemergentmagneticfieldtwopoint": "hopf-emergentmagneticfieldtwopoint.comp",
    "setmaxangle": "maxangle.comp",
    "setPhi": "phi.comp",
    "settemperature2": "temperature2.comp",
    "setTheta": "theta.comp",
    "settopologicalcharge": "topologicalcharge.comp",
    "settopologicalchargelattice": "topologicalcharge-lattice.comp",
    "setvectorpotential": "hopf-vectorpotential.comp",
    "shiftbytes": "shiftbytesx.comp",
    "shiftbytesy": "shiftbytesy.comp",
    "shiftedgecarryX": "shiftedgecarryx.comp",
    "shiftedgecarryY": "shiftedgecarryy.comp",
    "shiftx": "shiftx.comp",
    "shifty": "shifty.comp",
    "shiftz": "shiftz.comp",
    "solidanglefourierfield": "hopfindex-solidangle-fourier-field.comp",
    "solidanglefouriersummand": "hopfindex-solidangle-fourier-summand.comp",
    "zeromask": "zeromask.comp",
    "zeromaskinv": "zeromaskinv.comp",
}

# Pointer-name aliases: wrapper arg name -> shader member name (harmless
# naming drift between the CUDA wrapper and the ported shader).
POINTER_ALIASES = {
    "dstx": "dx", "dsty": "dy", "dstz": "dz",
    "othercomp": "other", "anothercomp": "ano",
}

# Hand-written bodies for kernels AUTO can't express (Null flags, extra
# constants, aliases). Keyed by the SHADER_MAP base name (e.g. "normalize").
# Each is a complete function body (the signature comes from the wrapper
# file). Modeled on the verified dispatch tests in
# /home/escience/qwen4-test/vkbackend/. Defined after HEADER below.


def wrapper_sigs():
    """Extract all `func k_X_async(...)` signatures from *_wrapper.go."""
    sigs = {}
    for fn in sorted(os.listdir(CUDA_DIR)):
        if not fn.endswith("_wrapper.go"):
            continue
        text = open(os.path.join(CUDA_DIR, fn)).read()
        for m in re.finditer(r"^func (k_[A-Za-z0-9_]+_async)\((.*?)\) \{", text, re.S | re.M):
            name = m.group(1)
            params = re.sub(r"\s+", " ", m.group(2)).strip()
            sigs[name[:-6]] = params  # strip _async
    return sigs


def parse_comp(path):
    """Return (local (x,y,z), [binding member names], [(type, name)], grid_stride)."""
    t = open(path).read()
    m = re.search(r"local_size_x\s*=\s*(\d+)\s*(?:,\s*local_size_y\s*=\s*(\d+)\s*)?(?:,\s*local_size_z\s*=\s*(\d+))?", t)
    lx = int(m.group(1)); ly = int(m.group(2) or 1); lz = int(m.group(3) or 1)
    bindings = re.findall(r"layout\(set = 0, binding = (\d+), std430\) buffer \w+\s*\{\s*\w+\s+(\w+)\[\]", t)
    bindings.sort(key=lambda x: int(x[0]))
    pm = re.search(r"layout\(push_constant\) uniform \w+\s*\{(.*?)\}\s*\w+;", t, re.S)
    push = []
    if pm:
        body = re.sub(r"//[^\n]*", "", pm.group(1))  # strip comments
        for stmt in body.split(";"):
            stmt = stmt.strip()
            if not stmt:
                continue
            fm = re.match(r"(float|int|uint|bool|uvec[234]|ivec[234]|vec[234])\s+(\w+)$", stmt)
            if not fm:
                push = None
                break
            push.append((fm.group(1), fm.group(2)))
    gs = "gl_NumWorkGroups" in t
    # guard dimension names, e.g. "if (id.x >= pc.Dx ...)" -> Dx
    dims = []
    for ax in "xyz":
        m = re.search(r"id\." + ax + r"\s*>=\s*pc\.(\w+)", t)
        dims.append(m.group(1) if m else None)
    return (lx, ly, lz), [b[1] for b in bindings], push, gs, dims


def parse_args(params):
    args = []
    for p in params.split(","):
        p = p.strip()
        if not p:
            continue
        m = re.match(r"([A-Za-z_0-9]+)\s+([\w.]+)$", p)
        if m:
            args.append((m.group(1), m.group(2)))
    return args


# Scalar-name aliases: shader push field -> wrapper arg name (harmless naming
# drift, e.g. shiftx.comp says "sh" where the wrapper says "shx").
SCALAR_ALIASES = {
    "sh": ["shx", "shy", "shz"],
    "clampLo": ["clampL", "clampD", "clampB"],
    "clampHi": ["clampR", "clampU", "clampF"],
    "freeLayerPos": ["freeLayerPosition"],
}


def encode_push(fields, args_by_name, arg_types):
    """Emit Go push-packing lines for shader fields matched to scalar args."""
    lines = []
    matched_args = []
    for typ, fname in fields:
        # find matching arg (case-insensitive, then alias)
        match = None
        for a in args_by_name:
            if a.lower() == fname.lower():
                match = a
                break
        if match is None:
            for alias in SCALAR_ALIASES.get(fname, []):
                for a in args_by_name:
                    if a.lower() == alias.lower():
                        match = a
                        break
                if match:
                    break
        if match is None:
            return None, None  # unresolvable -> manual
        matched_args.append(match)
        at = arg_types[match]
        if typ == "float":
            if at == "float32":
                lines.append(f"pb.f32({match})")
            elif at in ("int", "byte"):
                lines.append(f"pb.f32(float32({match}))")
            else:
                return None, None
        elif typ == "int":
            if at == "int":
                lines.append(f"pb.i32(int32({match}))")
            else:
                return None, None
        elif typ == "uint":
            if at in ("int", "byte"):
                lines.append(f"pb.u32(uint32({match}))")
            else:
                return None, None
        else:
            return None, None  # bool / vector -> manual
    return lines, matched_args


HEADER = '''// Code generated by gen_vk_glue.py; DO NOT EDIT.
//
// Vulkan glue for the 65 k_*_async entry points: signatures are copied from
// the *_wrapper.go files so hand-written call sites compile unchanged.
//
// Bodies marked AUTO are derived from the verified .comp shaders
// (vulkan/shaders/, embedded). Bodies marked MANUAL carry *Null flags,
// extra push constants, or name aliases; they follow the verified dispatch
// tests in vkbackend/*_test.go. Everything else panics with a clear message.

//go:build vulkan

package cuda

/*
#include <stdlib.h>
*/
import "C"

import (
	"math"
	"unsafe"

	"github.com/mumax/3/vulkan"
)

var (
	_ = math.Ceil
	_ = unsafe.Sizeof(0)
)

// ---------------------------------------------------------------------------
// runtime helpers
// ---------------------------------------------------------------------------

// vkPool is declared in vk_init.go.

func vkInitIfNeeded() *vulkan.MemPool {
	if vkPool == nil {
		panic("cuda (vulkan): kernel called before cuda.Init")
	}
	return vkPool
}

// vkLoad compiles (once) and returns the shader program for a kernel.
func vkLoad(name string, nBinding, pushSize uint32, localSize uint32) *vulkan.Program {
	if p, ok := vkPrograms[name]; ok {
		return p
	}
	src, serr := vulkan.ShaderSource(name)
	if serr != nil {
		panic("cuda (vulkan): shader " + name + ": " + serr.Error())
	}
	dev, derr := vulkan.DefaultDevice()
	if derr != nil {
		panic("cuda (vulkan): " + derr.Error())
	}
	prog, err := dev.NewProgram(src, int(nBinding), pushSize)
	if err != nil {
		panic("cuda (vulkan): compile " + name + ": " + err.Error())
	}
	vkPrograms[name] = prog
	return prog
}

var vkPrograms = map[string]*vulkan.Program{}

// vkBind resolves a token to a shader-binding view covering the rest of its
// block (k_*_async carries no sizes; the block always covers the data).
func vkBind(tok unsafe.Pointer) *vulkan.Buffer {
	buf, err := vkInitIfNeeded().Bindable(tok, 0)
	if err != nil {
		panic("cuda (vulkan): bind: " + err.Error())
	}
	return buf
}

// vkBindOpt binds tok, falling back to alt when tok is nil. The shader's
// Null flag guarantees the fallback is never read (scalar-or-array duality:
// e.g. cuda.Normalize(vec, nil) passes a nil volume pointer).
func vkBindOpt(tok, alt unsafe.Pointer) *vulkan.Buffer {
	if tok == nil {
		return vkBind(alt)
	}
	return vkBind(tok)
}

// pushBuf packs push constants: scalars in natural size, little-endian,
// no padding (matches GLSL push_constant layout for scalar fields).
type pushBuf struct{ b []byte }

func newPush(n int) *pushBuf { return &pushBuf{b: make([]byte, 0, n)} }

func (p *pushBuf) f32(v float32) { p.b = appendFloat32(p.b, v) }
func (p *pushBuf) i32(v int32)   { p.b = appendUint32(p.b, uint32(v)) }
func (p *pushBuf) u32(v uint32)  { p.b = appendUint32(p.b, v) }
func (p *pushBuf) u8(v byte)     { p.b = append(p.b, v) }

func appendFloat32(b []byte, v float32) []byte {
	return appendUint32(b, math.Float32bits(v))
}

func appendUint32(b []byte, v uint32) []byte {
	return append(b, byte(v), byte(v>>8), byte(v>>16), byte(v>>24))
}

// vkBindAll resolves tokens to binding views and binds them to the program.
func vkBindAll(prog *vulkan.Program, toks []unsafe.Pointer) *vulkan.Bindings {
	dev, derr := vulkan.DefaultDevice()
	if derr != nil {
		panic("cuda (vulkan): " + derr.Error())
	}
	_ = dev
	bnds := make([]*vulkan.Buffer, len(toks))
	for i, t := range toks {
		bnds[i] = vkBind(t)
	}
	bindings, err := prog.BindBuffers(bnds)
	if err != nil {
		panic("cuda (vulkan): bind: " + err.Error())
	}
	return bindings
}

// vkRun dispatches a 1D kernel over N elements: groups = ceil(N / localSize).
func vkRun(prog *vulkan.Program, toks []unsafe.Pointer, push []byte, localSize uint32, N int) {
	dev, derr := vulkan.DefaultDevice()
	if derr != nil {
		panic("cuda (vulkan): " + derr.Error())
	}
	bindings := vkBindAll(prog, toks)
	err := dev.DispatchGrid(prog, bindings, push, localSize, uint32(N))
	bindings.Free() // Dispatch is synchronous (vkQueueWaitIdle)
	if err != nil {
		panic("cuda (vulkan): dispatch: " + err.Error())
	}
}

// vkRunGroups dispatches with an explicit workgroup count (grid-stride
// kernels: the CUDA reducecfg decides the group count, and matching it
// keeps the reduction order bit-identical).
func vkRunGroups(prog *vulkan.Program, toks []unsafe.Pointer, push []byte, local, groups [3]uint32) {
	dev, derr := vulkan.DefaultDevice()
	if derr != nil {
		panic("cuda (vulkan): " + derr.Error())
	}
	bindings := vkBindAll(prog, toks)
	err := dev.Dispatch(prog, bindings, push, local, groups)
	bindings.Free() // Dispatch is synchronous (vkQueueWaitIdle)
	if err != nil {
		panic("cuda (vulkan): dispatch: " + err.Error())
	}
}

func vkGroupsFromCfg(cfg *config) [3]uint32 {
	return [3]uint32{uint32(cfg.Grid.X), uint32(cfg.Grid.Y), uint32(cfg.Grid.Z)}
}

func vkCeilDiv(a, b int) int { return (a + b - 1) / b }

// vkBool is the 0/1 encoding the shaders use for their *Null flags.
func vkBool(b bool) uint32 {
	if b {
		return 1
	}
	return 0
}

// vkOnesTok is a pool buffer filled with float32 1.0, grown on demand.
var (
	vkOnesTok unsafe.Pointer
	vkOnesN   int
)

// vkOnesBuf returns a pool token to a buffer of n float32 1.0 values.
//
// Some ported shaders read an array directly where the CUDA original used
// amul(arr, 1.0, i) — which yields 1.0 when arr is NULL (e.g. copypadmul2's
// vol). Binding such a NULL pointer would read garbage, so those kernels bind
// this all-ones buffer instead. The buffer is cached and regrown (and the old
// one freed) only when a larger n is needed; dispatch is synchronous, so the
// previous user has finished by the time this is called again.
func vkOnesBuf(n int) unsafe.Pointer {
	if vkOnesTok != nil && vkOnesN >= n {
		return vkOnesTok
	}
	tok := MemAlloc(int64(n) * 4)
	b := make([]byte, n*4)
	for i := 0; i < n; i++ {
		// float32 1.0 = 0x3F800000, little-endian
		b[i*4+0] = 0x00
		b[i*4+1] = 0x00
		b[i*4+2] = 0x80
		b[i*4+3] = 0x3F
	}
	if err := vkInitIfNeeded().HtoD(tok, b); err != nil {
		panic("cuda (vulkan): ones buffer fill: " + err.Error())
	}
	if vkOnesTok != nil {
		vkPool.Free(vkOnesTok)
	}
	vkOnesTok = tok
	vkOnesN = n
	return tok
}
'''

# ---------------------------------------------------------------------------
# MANUAL bodies (see MANUAL_BODIES note at top)
# ---------------------------------------------------------------------------

MANUAL_BODIES = {
    # normalize.comp: push {N int, VolNull uint}; binding 3 (vol) is a dummy
    # when VolNull==1. cuda.Normalize(vec, nil) passes a nil vol pointer
    # (engine/customfield.go), so bind vx as the never-read dummy.
    "normalize": '''	prog := vkLoad("normalize", 4, 8, 64)
	pb := newPush(8)
	pb.i32(int32(N))
	pb.u32(vkBool(vol == nil))
	volTok := vol
	if volTok == nil {
		volTok = vx // VolNull=1: shader never reads BufVol
	}
	vkRun(prog, []unsafe.Pointer{vx, vy, vz, volTok}, pb.b, 64, N)
''',

    # exchange.comp: push {Ms_mul, wx, wy, wz | Nx, Ny, Nz, PBC, msNull} = 36B.
    # msNull=1 when the Ms_ array pointer is NULL (scalar Ms_mul used instead);
    # then BufMs is a dummy bound to Bx.
    "addexchange": '''	prog := vkLoad("exchange", 9, 36, 64)
	pb := newPush(36)
	pb.f32(Ms_mul)
	pb.f32(wx)
	pb.f32(wy)
	pb.f32(wz)
	pb.i32(int32(Nx))
	pb.i32(int32(Ny))
	pb.i32(int32(Nz))
	pb.u32(uint32(PBC))
	pb.u32(vkBool(Ms_ == nil))
	msTok := Ms_
	if msTok == nil {
		msTok = Bx // msNull=1: shader never reads BufMs
	}
	vkRunGroups(prog, []unsafe.Pointer{Bx, By, Bz, mx, my, mz, msTok, aLUT2d, regions},
		pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Nx, 8)), uint32(vkCeilDiv(Ny, 8)), uint32(vkCeilDiv(Nz, 1))})
''',

    # dmi.comp / dmibulk.comp: push {Ms_mul, cx, cy, cz | Nx, Ny, Nz, PBC,
    # OpenBC, msNull} = 40B, 10 bindings (two LUTs).
    "adddmi": '''	prog := vkLoad("dmi", 10, 40, 64)
	pb := newPush(40)
	pb.f32(Ms_mul)
	pb.f32(cx)
	pb.f32(cy)
	pb.f32(cz)
	pb.i32(int32(Nx))
	pb.i32(int32(Ny))
	pb.i32(int32(Nz))
	pb.u32(uint32(PBC))
	pb.u32(vkBool(OpenBC != 0))
	pb.u32(vkBool(Ms_ == nil))
	msTok := Ms_
	if msTok == nil {
		msTok = Hx // msNull=1: shader never reads BufMs
	}
	vkRunGroups(prog, []unsafe.Pointer{Hx, Hy, Hz, mx, my, mz, msTok, aLUT2d, dLUT2d, regions},
		pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Nx, 8)), uint32(vkCeilDiv(Ny, 8)), uint32(vkCeilDiv(Nz, 1))})
''',
    "adddmibulk": '''	prog := vkLoad("dmibulk", 10, 40, 64)
	pb := newPush(40)
	pb.f32(Ms_mul)
	pb.f32(cx)
	pb.f32(cy)
	pb.f32(cz)
	pb.i32(int32(Nx))
	pb.i32(int32(Ny))
	pb.i32(int32(Nz))
	pb.u32(uint32(PBC))
	pb.u32(vkBool(OpenBC != 0))
	pb.u32(vkBool(Ms_ == nil))
	msTok := Ms_
	if msTok == nil {
		msTok = Hx // msNull=1: shader never reads BufMs
	}
	vkRunGroups(prog, []unsafe.Pointer{Hx, Hy, Hz, mx, my, mz, msTok, aLUT2d, DLUT2d, regions},
		pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Nx, 8)), uint32(vkCeilDiv(Ny, 8)), uint32(vkCeilDiv(Nz, 1))})
''',

    # lltorque2.comp: push {alpha_mul, N, AlphaNull} = 12B, 10 bindings, 1D.
    # AlphaNull=1 when the alpha array pointer is NULL (alpha_mul scalar used).
    "lltorque2": '''	prog := vkLoad("lltorque2", 10, 12, 64)
	pb := newPush(12)
	pb.f32(alpha_mul)
	pb.i32(int32(N))
	pb.u32(vkBool(alpha_ == nil))
	alphaTok := alpha_
	if alphaTok == nil {
		alphaTok = tx // AlphaNull=1: shader never reads BufAlpha
	}
	vkRun(prog, []unsafe.Pointer{tx, ty, tz, mx, my, mz, hx, hy, hz, alphaTok}, pb.b, 64, N)
''',

    # temperature2.comp: push {kB2_VgammaDt, Ms_mul, temp_mul, alpha_mul, N,
    # MsNull, TempNull, AlphaNull} = 32B, 5 bindings, 1D. Null arrays fall
    # back to the B binding (never read when the flag is set).
    "settemperature2": '''	prog := vkLoad("temperature2", 5, 32, 64)
	pb := newPush(32)
	pb.f32(kB2_VgammaDt)
	pb.f32(Ms_mul)
	pb.f32(temp_mul)
	pb.f32(alpha_mul)
	pb.i32(int32(N))
	pb.u32(vkBool(Ms_ == nil))
	pb.u32(vkBool(temp_ == nil))
	pb.u32(vkBool(alpha_ == nil))
	msTok := Ms_
	if msTok == nil {
		msTok = B
	}
	tempTok := temp_
	if tempTok == nil {
		tempTok = B
	}
	alphaTok := alpha_
	if alphaTok == nil {
		alphaTok = B
	}
	vkRun(prog, []unsafe.Pointer{B, noise, msTok, tempTok, alphaTok}, pb.b, 64, N)
''',

    # uniaxialanisotropy2.comp: push 11 fields = 44B, 12 bindings, 1D.
    # ux_/uy_/uz_ share UNull (all-or-none, as in CUDA).
    "adduniaxialanisotropy2": '''	prog := vkLoad("uniaxialanisotropy2", 12, 44, 64)
	pb := newPush(44)
	pb.f32(Ms_mul)
	pb.f32(K1_mul)
	pb.f32(K2_mul)
	pb.f32(ux_mul)
	pb.f32(uy_mul)
	pb.f32(uz_mul)
	pb.i32(int32(N))
	pb.u32(vkBool(Ms_ == nil))
	pb.u32(vkBool(K1_ == nil))
	pb.u32(vkBool(K2_ == nil))
	pb.u32(vkBool(ux_ == nil && uy_ == nil && uz_ == nil))
	msTok := Ms_
	if msTok == nil {
		msTok = Bx
	}
	k1Tok := K1_
	if k1Tok == nil {
		k1Tok = Bx
	}
	k2Tok := K2_
	if k2Tok == nil {
		k2Tok = Bx
	}
	uxTok, uyTok, uzTok := ux_, uy_, uz_
	if uxTok == nil {
		uxTok, uyTok, uzTok = Bx, Bx, Bx
	}
	vkRun(prog, []unsafe.Pointer{Bx, By, Bz, mx, my, mz, msTok, k1Tok, k2Tok, uxTok, uyTok, uzTok}, pb.b, 64, N)
''',

    # cubicanisotropy2.comp: push 17 fields = 68B, 16 bindings, 1D.
    # c1x_/c1y_/c1z_ share C1Null; c2x_/c2y_/c2z_ share C2Null (all-or-none).
    "addcubicanisotropy2": '''	prog := vkLoad("cubicanisotropy2", 16, 68, 64)
	pb := newPush(68)
	pb.f32(Ms_mul)
	pb.f32(k1_mul)
	pb.f32(k2_mul)
	pb.f32(k3_mul)
	pb.f32(c1x_mul)
	pb.f32(c1y_mul)
	pb.f32(c1z_mul)
	pb.f32(c2x_mul)
	pb.f32(c2y_mul)
	pb.f32(c2z_mul)
	pb.i32(int32(N))
	pb.u32(vkBool(Ms_ == nil))
	pb.u32(vkBool(k1_ == nil))
	pb.u32(vkBool(k2_ == nil))
	pb.u32(vkBool(k3_ == nil))
	pb.u32(vkBool(c1x_ == nil && c1y_ == nil && c1z_ == nil))
	pb.u32(vkBool(c2x_ == nil && c2y_ == nil && c2z_ == nil))
	nil2Tok := func(p unsafe.Pointer) unsafe.Pointer {
		if p == nil {
			return Bx
		}
		return p
	}
	vkRun(prog, []unsafe.Pointer{Bx, By, Bz, mx, my, mz,
		nil2Tok(Ms_), nil2Tok(k1_), nil2Tok(k2_), nil2Tok(k3_),
		nil2Tok(c1x_), nil2Tok(c1y_), nil2Tok(c1z_),
		nil2Tok(c2x_), nil2Tok(c2y_), nil2Tok(c2z_)}, pb.b, 64, N)
''',

    # copypadmul2.comp: push {Dx,Dy,Dz,Sx,Sy,Sz, Ms_mul, mu0, MsNull} = 36B.
    # mu0 = 4*pi*1e-7 (MU0 from constants.h, computed host-side in float64).
    # MsNull=1 when Ms_ is NULL (Ms_mul scalar used; BufMs never read).
    # The shader reads vol[sI] directly, but the CUDA original used
    # amul(vol, 1.0, i) => 1.0 when vol is NULL (the common case: a simple
    # geometry has no volume mask, and conv_selftest passes NilSlice). A nil
    # vol therefore binds an all-ones buffer.
    "copypadmul2": '''	prog := vkLoad("copypadmul2", 4, 36, 64)
	pb := newPush(36)
	pb.i32(int32(Dx))
	pb.i32(int32(Dy))
	pb.i32(int32(Dz))
	pb.i32(int32(Sx))
	pb.i32(int32(Sy))
	pb.i32(int32(Sz))
	pb.f32(Ms_mul)
	pb.f32(float32(4 * math.Pi * 1e-7))
	pb.u32(vkBool(Ms_ == nil))
	msTok := Ms_
	if msTok == nil {
		msTok = dst // MsNull=1: shader never reads BufMs
	}
	volTok := vol
	if volTok == nil {
		volTok = vkOnesBuf(Sx * Sy * Sz)
	}
	// grid covers the SOURCE box (shader guards id < Sx,Sy,Sz); dst is larger
	vkRunGroups(prog, []unsafe.Pointer{dst, src, msTok, volTok}, pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Sx, 8)), uint32(vkCeilDiv(Sy, 8)), uint32(vkCeilDiv(Sz, 1))})
''',

    # shiftbytesx/y.comp: push {Nx, Ny, Nz, N, sh, clamp} = 24B; N (total
    # cells) is synthesized from Nx*Ny*Nz; sh <- shx/shy; clamp uint <- byte.
    "shiftbytes": '''	prog := vkLoad("shiftbytesx", 2, 24, 64)
	pb := newPush(24)
	pb.i32(int32(Nx))
	pb.i32(int32(Ny))
	pb.i32(int32(Nz))
	pb.i32(int32(Nx * Ny * Nz))
	pb.i32(int32(shx))
	pb.u32(uint32(clamp))
	vkRunGroups(prog, []unsafe.Pointer{dst, src}, pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Nx, 8)), uint32(vkCeilDiv(Ny, 8)), uint32(vkCeilDiv(Nz, 1))})
''',
    "shiftbytesy": '''	prog := vkLoad("shiftbytesy", 2, 24, 64)
	pb := newPush(24)
	pb.i32(int32(Nx))
	pb.i32(int32(Ny))
	pb.i32(int32(Nz))
	pb.i32(int32(Nx * Ny * Nz))
	pb.i32(int32(shy))
	pb.u32(uint32(clamp))
	vkRunGroups(prog, []unsafe.Pointer{dst, src}, pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Nx, 8)), uint32(vkCeilDiv(Ny, 8)), uint32(vkCeilDiv(Nz, 1))})
''',

    # zhangli2.comp: 13 bindings (tx,ty,tz | mx,my,mz,Ms,Jx,Jy,Jz,Alpha,Xi,Pol),
    # 88B push {Ms_mul,jx_mul,jy_mul,jz_mul,alpha_mul,xi_mul,pol_mul,cx,cy,cz |
    # Nx,Ny,Nz,PBC | 7 *Null flags | prefac}. prefac = MUB/(2*QE*GAMMA0) from
    # cuda/constants.h, evaluated in float64. 3D dispatch (8,8,1); the shader
    # takes central differences of J with PBC-aware clamping.
    "addzhanglitorque2": '''	prog := vkLoad("zhangli2", 13, 88, 64)
	pb := newPush(88)
	pb.f32(Ms_mul)
	pb.f32(jx_mul)
	pb.f32(jy_mul)
	pb.f32(jz_mul)
	pb.f32(alpha_mul)
	pb.f32(xi_mul)
	pb.f32(pol_mul)
	pb.f32(cx)
	pb.f32(cy)
	pb.f32(cz)
	pb.u32(uint32(Nx))
	pb.u32(uint32(Ny))
	pb.u32(uint32(Nz))
	pb.u32(uint32(PBC))
	pb.u32(vkBool(Ms_ == nil))
	pb.u32(vkBool(jx_ == nil))
	pb.u32(vkBool(jy_ == nil))
	pb.u32(vkBool(jz_ == nil))
	pb.u32(vkBool(alpha_ == nil))
	pb.u32(vkBool(xi_ == nil))
	pb.u32(vkBool(pol_ == nil))
	pb.f32(float32(9.2740091523e-24 / (2 * 1.60217646e-19 * 1.7595e11)))
	dummy := tx
	msTok := Ms_
	if msTok == nil { msTok = dummy }
	jxTok := jx_
	if jxTok == nil { jxTok = dummy }
	jyTok := jy_
	if jyTok == nil { jyTok = dummy }
	jzTok := jz_
	if jzTok == nil { jzTok = dummy }
	alTok := alpha_
	if alTok == nil { alTok = dummy }
	xiTok := xi_
	if xiTok == nil { xiTok = dummy }
	poTok := pol_
	if poTok == nil { poTok = dummy }
	vkRunGroups(prog, []unsafe.Pointer{tx, ty, tz, mx, my, mz, msTok, jxTok, jyTok, jzTok, alTok, xiTok, poTok},
		pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Nx, 8)), uint32(vkCeilDiv(Ny, 8)), uint32(vkCeilDiv(Nz, 1))})
''',

    # slonczewski2.comp: 16 bindings (tx,ty,tz | mx,my,mz,Ms,Jz,Px,Py,Pz,Alpha,
    # Pol,Lambda,EpsPrime,Thickness), 96B push {12 muls/meshTh/freePos | N |
    # hbarOverQe | 10 *Null flags}. hbarOverQe = HBAR/QE from cuda/constants.h.
    # Purely local (no spatial derivatives) -> 1D dispatch over N.
    "addslonczewskitorque2": '''	prog := vkLoad("slonczewski2", 16, 96, 64)
	pb := newPush(96)
	pb.f32(Ms_mul)
	pb.f32(jz_mul)
	pb.f32(px_mul)
	pb.f32(py_mul)
	pb.f32(pz_mul)
	pb.f32(alpha_mul)
	pb.f32(pol_mul)
	pb.f32(lambda_mul)
	pb.f32(epsPrime_mul)
	pb.f32(thickness_mul)
	pb.f32(meshThickness)
	pb.f32(freeLayerPosition)
	pb.u32(uint32(N))
	pb.f32(float32(1.05457173e-34 / 1.60217646e-19))
	pb.u32(vkBool(Ms_ == nil))
	pb.u32(vkBool(jz_ == nil))
	pb.u32(vkBool(px_ == nil))
	pb.u32(vkBool(py_ == nil))
	pb.u32(vkBool(pz_ == nil))
	pb.u32(vkBool(alpha_ == nil))
	pb.u32(vkBool(pol_ == nil))
	pb.u32(vkBool(lambda_ == nil))
	pb.u32(vkBool(epsPrime_ == nil))
	pb.u32(vkBool(thickness_ == nil))
	dummy := tx
	msTok := Ms_
	if msTok == nil { msTok = dummy }
	jzTok := jz_
	if jzTok == nil { jzTok = dummy }
	pxTok := px_
	if pxTok == nil { pxTok = dummy }
	pyTok := py_
	if pyTok == nil { pyTok = dummy }
	pzTok := pz_
	if pzTok == nil { pzTok = dummy }
	alTok := alpha_
	if alTok == nil { alTok = dummy }
	poTok := pol_
	if poTok == nil { poTok = dummy }
	lamTok := lambda_
	if lamTok == nil { lamTok = dummy }
	epTok := epsPrime_
	if epTok == nil { epTok = dummy }
	thTok := thickness_
	if thTok == nil { thTok = dummy }
	vkRun(prog, []unsafe.Pointer{tx, ty, tz, mx, my, mz, msTok, jzTok, pxTok, pyTok, pzTok, alTok, poTok, lamTok, epTok, thTok}, pb.b, 64, N)
''',

    # magnetoelasticfield.comp: 15 bindings (Bx,By,Bz | mx,my,mz,Exx,Eyy,Ezz,
    # Exy,Exz,Eyz,B1,B2,Ms), 76B push {9 muls | N | 9 *Null flags}. Local
    # (strain couples to m pointwise) -> 1D dispatch over N.
    "addmagnetoelasticfield": '''	prog := vkLoad("magnetoelasticfield", 15, 76, 64)
	pb := newPush(76)
	pb.f32(exx_mul)
	pb.f32(eyy_mul)
	pb.f32(ezz_mul)
	pb.f32(exy_mul)
	pb.f32(exz_mul)
	pb.f32(eyz_mul)
	pb.f32(B1_mul)
	pb.f32(B2_mul)
	pb.f32(Ms_mul)
	pb.u32(uint32(N))
	pb.u32(vkBool(exx_ == nil))
	pb.u32(vkBool(eyy_ == nil))
	pb.u32(vkBool(ezz_ == nil))
	pb.u32(vkBool(exy_ == nil))
	pb.u32(vkBool(exz_ == nil))
	pb.u32(vkBool(eyz_ == nil))
	pb.u32(vkBool(B1_ == nil))
	pb.u32(vkBool(B2_ == nil))
	pb.u32(vkBool(Ms_ == nil))
	dummy := Bx
	exxTok := exx_
	if exxTok == nil { exxTok = dummy }
	eyyTok := eyy_
	if eyyTok == nil { eyyTok = dummy }
	ezzTok := ezz_
	if ezzTok == nil { ezzTok = dummy }
	exyTok := exy_
	if exyTok == nil { exyTok = dummy }
	exzTok := exz_
	if exzTok == nil { exzTok = dummy }
	eyzTok := eyz_
	if eyzTok == nil { eyzTok = dummy }
	b1Tok := B1_
	if b1Tok == nil { b1Tok = dummy }
	b2Tok := B2_
	if b2Tok == nil { b2Tok = dummy }
	msTok := Ms_
	if msTok == nil { msTok = dummy }
	vkRun(prog, []unsafe.Pointer{Bx, By, Bz, mx, my, mz, exxTok, eyyTok, ezzTok, exyTok, exzTok, eyzTok, b1Tok, b2Tok, msTok}, pb.b, 64, N)
''',

    # magnetoelasticforce.comp: 8 bindings (fx,fy,fz | mx,my,mz,B1,B2), 44B push
    # {B1_mul,B2_mul,rcsx,rcsy,rcsz | Nx,Ny,Nz,PBC | 2 *Null flags}. Force is the
    # divergence of the magnetoelastic stress -> spatial derivatives -> 3D dispatch.
    "getmagnetoelasticforce": '''	prog := vkLoad("magnetoelasticforce", 8, 44, 64)
	pb := newPush(44)
	pb.f32(B1_mul)
	pb.f32(B2_mul)
	pb.f32(rcsx)
	pb.f32(rcsy)
	pb.f32(rcsz)
	pb.u32(uint32(Nx))
	pb.u32(uint32(Ny))
	pb.u32(uint32(Nz))
	pb.u32(uint32(PBC))
	pb.u32(vkBool(B1_ == nil))
	pb.u32(vkBool(B2_ == nil))
	dummy := fx
	b1Tok := B1_
	if b1Tok == nil { b1Tok = dummy }
	b2Tok := B2_
	if b2Tok == nil { b2Tok = dummy }
	vkRunGroups(prog, []unsafe.Pointer{fx, fy, fz, mx, my, mz, b1Tok, b2Tok}, pb.b, [3]uint32{8, 8, 1},
		[3]uint32{uint32(vkCeilDiv(Nx, 8)), uint32(vkCeilDiv(Ny, 8)), uint32(vkCeilDiv(Nz, 1))})
''',
}


def gen_auto(name, shader, params, comp):
    (lx, ly, lz), members, fields, gs, dims = comp
    args = parse_args(params)
    ptrs = [a[0] for a in args if a[1] == "unsafe.Pointer"]
    scalars = [(a[0], a[1]) for a in args if a[1] in ("float32", "int", "byte")]
    if len(ptrs) != len(members) or fields is None:
        return None
    # binding order must match wrapper pointer-arg order (member names mirror
    # the param names in theverified shaders; a mismatch would silently bind
    # the wrong buffer). POINTER_ALIASES covers harmless naming drift.
    for i, (pn, mn) in enumerate(zip(ptrs, members)):
        a = POINTER_ALIASES.get(pn.lower(), pn.lower())
        b = POINTER_ALIASES.get(mn.lower(), mn.lower())
        if a != b:
            return None
    arg_types = {a: t for a, t in args}
    # match scalars to push fields by name (with aliases)
    push_lines, matched = encode_push(fields, [s[0] for s in scalars], arg_types)
    if push_lines is None:
        return None
    # every scalar must be consumed
    matched_l = {m.lower() for m in matched}
    for s, _ in scalars:
        if s.lower() not in matched_l:
            return None
    # push size: all fields are 4-byte scalars (encode_push guarantees)
    push_size = 4 * len(fields)

    body = []
    body.append(f"\t// AUTO: {shader}, {len(members)} bindings, push {push_size}B, local ({lx},{ly},{lz})"
                + (", grid-stride" if gs else ""))
    body.append(f"\tprog := vkLoad({json_str(os.path.splitext(shader)[0])}, {len(members)}, {push_size}, {lx * ly * lz})")
    body.append("\tpb := newPush(%d)" % push_size)
    for line in push_lines:
        body.append("\t" + line)
    body.append("\t_ = pb")
    toks = ", ".join(ptrs) if ptrs else ""
    local = f"[3]uint32{{{lx},{ly},{lz}}}" if (ly > 1 or lz > 1 or gs) else str(lx)
    if gs:
        body.append(f"\tvkRunGroups(prog, []unsafe.Pointer{{{toks}}}, pb.b, {local}, vkGroupsFromCfg(cfg))")
    elif ly > 1 or lz > 1:
        # grid dimensions: prefer the shader's guard names (Dx/Dy/Dz for
        # crop/copyunpad, Nx/Ny/Nz elsewhere), falling back to Nx/Ny/Nz
        # per axis: guard name -> ceil(dim/local); no guard + local==1 -> 1
        gexpr = []
        for d, l in zip(dims, (lx, ly, lz)):
            if d:
                if d not in arg_types:
                    return None
                gexpr.append(f"uint32(vkCeilDiv({d}, {l}))")
            elif l == 1:
                gexpr.append("1")
            else:
                return None
        body.append(f"\tvkRunGroups(prog, []unsafe.Pointer{{{toks}}}, pb.b, {local}, "
                    f"[3]uint32{{{', '.join(gexpr)}}})")
    else:
        body.append(f"\tvkRun(prog, []unsafe.Pointer{{{toks}}}, pb.b, {local}, N)")
    return "\n".join(body)


def json_str(s):
    return '"' + s + '"'


def main():
    sigs = wrapper_sigs()
    missing_shader = [k for k in sigs if k not in SHADER_MAP]
    if missing_shader:
        print(f"WARNING: no shader mapping for: {missing_shader}", file=sys.stderr)

    out = [HEADER]
    stats = {"auto": [], "manual": [], "stub": []}
    for name in sorted(sigs):  # name = "k_X"
        params = sigs[name]
        base = name[2:]  # SHADER_MAP key, e.g. "madd2"
        sig = f"func {name}_async({params}) "
        shader = SHADER_MAP.get(base)
        comp = None
        if shader:
            path = os.path.join(SHADERS_DIR, shader)
            if os.path.exists(path):
                comp = parse_comp(path)

        if base in MANUAL_BODIES:
            out.append(f"{sig}{{\n{MANUAL_BODIES[base]}\n}}\n")
            stats["manual"].append(base)
        elif comp is not None:
            body = gen_auto(base, shader, params, comp)
            if body is not None:
                out.append(f"{sig}{{\n{body}\n}}\n")
                stats["auto"].append(base)
                continue
            out.append(f"{sig}{{\n\tpanic(\"cuda (vulkan): {name} needs manual glue (push mismatch)\")\n}}\n")
            stats["stub"].append(base)
        else:
            out.append(f"{sig}{{\n\tpanic(\"cuda (vulkan): {name} not wired yet\")\n}}\n")
            stats["stub"].append(base)

    print(f"AUTO {len(stats['auto'])}: {' '.join(stats['auto'])}", file=sys.stderr)
    print(f"MANUAL {len(stats['manual'])}: {' '.join(stats['manual'])}", file=sys.stderr)
    print(f"STUB {len(stats['stub'])}: {' '.join(stats['stub'])}", file=sys.stderr)
    print("\n".join(out))


if __name__ == "__main__":
    main()