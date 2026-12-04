#!/usr/bin/env python3
"""rwkv_next/kernels/fp8_gemm.py (FP8 / E4M3 weight-only GEMM), no model needed.

1. format: quantize_fp8 gives the nearest E4M3 value under a power-of-two column scale (checked against a
   search over all values), its relative error stays within 1/16, weights that already are FP8 come back
   exactly, subnormals are rounded away, and the in-kernel decode of every storable byte equals torch's float8_e4m3fn;
2. kernel: fp8_matmul == activations @ dequantised weight (fp32 reference) for decode and prefill shapes,
   both contraction forms, split-K, batched weights, odd sizes;
3. the torch.compile path (fp8_matmul_op through model.QW) equals the eager one;
   and the native FP8 GEMM path (kernels/fp8_native.py: activation encoding, 1 and 2 terms, compile, CUDA graph);
4. --bench: ms per call against the int8 / int6 kernels and bf16 on the model's shapes.

  python tools/test_fp8.py [--device cuda:0] [--bench] [--c 4096] [--nw 4]
"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--bench", action="store_true")
    ap.add_argument("--c", type=int, default=4096, help="model width for --bench")
    ap.add_argument("--nw", type=int, default=4, help="--bench: distinct weights per shape, used in turn (VRAM: the head is 0.5 GB each at bf16)")
    a = ap.parse_args()
    from rwkv_next.kernels.fp8_gemm import quantize_fp8, dequantize_fp8, fp8_matmul, plan_fp8
    dev = torch.device(a.device)
    torch.cuda.set_device(dev)
    g = torch.Generator(device="cpu").manual_seed(0)
    ok = True

    def check(name, cond, extra=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'ok  ' if cond else 'FAIL'} {name} {extra}", flush=True)

    # ---- 1. format ---------------------------------------------------------------------------------------
    codes = torch.arange(256, dtype=torch.uint8, device=dev)
    table = codes.view(torch.float8_e4m3fn).float()                        # every byte's value (2 NaN codes)
    fin = torch.isfinite(table)
    w = (torch.randn(512, 300, generator=g) * torch.logspace(-4, 1, 300)).to(dev)   # columns of very different size
    w[:, 7] = 0; w[5, 9] = 0
    q, s = quantize_fp8(w)
    wq = dequantize_fp8(q, s)
    check("scales are powers of two", bool((torch.frexp(s)[0] == 0.5).all()))
    amax_q = (w.abs().amax(0) / s[0])
    check("column maximum in (224, 448]", bool(((amax_q > 224) & (amax_q <= 448))[w.abs().amax(0) > 0].all()))
    normal = fin & ((codes & 127 == 0) | (codes & 127 >= 8))               # the storable values: zero and the normals
    best = ((w / s).unsqueeze(-1) - table[normal]).abs().amin(-1)          # distance to the nearest of them
    check("nearest storable E4M3 value", bool(((wq / s - w / s).abs() <= best * (1 + 1e-6) + 1e-12).all()))
    rel = ((wq - w).abs() / w.abs().clamp(min=1e-30))[w.abs() > s * 2 ** -6]    # normal range
    check("relative error <= 1/16", float(rel.max()) <= 1 / 16 + 1e-6, f"(max {float(rel.max()):.4f}, rms {float(rel.pow(2).mean().sqrt()):.4f})")
    check("no -0 / NaN codes", not bool(((q == 0x80) | (q == 0x7F) | (q == 0xFF)).any()))
    q2, s2 = quantize_fp8(wq)
    check("FP8 weights are stored exactly", bool((dequantize_fp8(q2, s2) == wq).all()))
    f8 = (torch.randn(256, 64, generator=g).to(dev) * 3).to(torch.float8_e4m3fn)   # an FP8 checkpoint tensor
    q3, s3 = quantize_fp8(f8)
    check("float8_e4m3fn input is stored exactly", bool((dequantize_fp8(q3, s3) == f8.float()).all()))
    em = q & 127
    check("no subnormal codes are stored", not bool(((em > 0) & (em < 8)).any()))
    tiny = torch.tensor([[448.0], [2 ** -6], [7 * 2 ** -9], [4 * 2 ** -9], [3.9 * 2 ** -9], [-5 * 2 ** -9], [2 ** -12], [0.0]], device=dev)
    qt, st_ = quantize_fp8(tiny)
    want = torch.tensor([448.0, 2 ** -6, 2 ** -6, 2 ** -6, 0.0, -2 ** -6, 0.0, 0.0], device=dev)
    check("subnormals round to 0 or the smallest normal", bool((dequantize_fp8(qt, st_)[:, 0] == want).all()))
    # the kernel's decode of every stored byte: activations = identity rows -> output row k = value of code[k]
    fin = fin & ~((codes & 127 > 0) & (codes & 127 < 8)) & (codes != 0x80)
    qc = codes[fin].view(-1, 1).repeat(1, 4).contiguous()                  # row k holds the k-th storable code
    K = 256
    qpad = torch.zeros(K, 4, dtype=torch.uint8, device=dev); qpad[:qc.shape[0]] = qc
    eye = torch.eye(K, device=dev, dtype=torch.bfloat16)
    one = torch.ones(1, 4, device=dev)
    for ud in (False, True):
        out = fp8_matmul(eye, qpad, one, split_k=1, use_dot=ud).float()    # (K, 4)
        check(f"in-kernel decode of all byte values (use_dot={ud})", bool((out[:qc.shape[0], 0] == table[fin]).all()))

    # ---- 2. kernel vs reference --------------------------------------------------------------------------
    def case(M, K, N, B=1, Bq=1, split_k=None, use_dot=None):
        w = torch.randn(Bq, K, N, generator=g).to(dev) * 0.05
        x = torch.randn(B, M, K, generator=g).to(dev).bfloat16()
        q, s = quantize_fp8(w)
        ref = torch.bmm(x.float(), dequantize_fp8(q, s).expand(B, -1, -1))
        if B == 1 and Bq == 1:
            out = fp8_matmul(x[0], q[0], s[0], split_k, use_dot).float().unsqueeze(0)
        else:
            out = fp8_matmul(x, q, s, split_k, use_dot).float()
        err = float((out - ref).abs().max() / ref.abs().max())
        sk, ud = plan_fp8(M, N, K, B, dev)
        check(f"M={M} K={K} N={N} B={B} Bq={Bq} split={split_k if split_k is not None else sk} dot={use_dot if use_dot is not None else ud}",
              err < 2e-2, f"(max rel err {err:.2e})")                       # bf16 output rounding
    for M in (1, 2, 3, 4, 8, 16, 33, 64, 65, 128, 300):
        case(M, 1024, 2048)
    case(1, 1024, 2048, split_k=1, use_dot=False); case(1, 1024, 2048, split_k=8, use_dot=False)
    case(4, 1024, 2048, split_k=4, use_dot=True); case(4, 1024, 2048, split_k=1, use_dot=True)
    case(5, 2560, 640); case(1, 2560, 10240); case(7, 1000, 333, split_k=1); case(40, 1000, 333)
    case(2, 1024, 512, B=3, Bq=3); case(20, 1024, 512, B=3, Bq=3); case(1, 1024, 1000, B=3, Bq=1)
    case(1, 512, 65536); case(12, 512, 65536)

    # ---- 3. torch.compile path ---------------------------------------------------------------------------
    from rwkv_next.model import QW
    w = torch.randn(3, 1024, 768, generator=g).to(dev).bfloat16() * 0.05
    qw = QW(w, "fp8")
    x = torch.randn(3, 4, 1024, generator=g).to(dev).bfloat16()
    fn = torch.compile(lambda t: qw(t) * 2, dynamic=False)
    e = float((fn(x).float() - qw(x).float() * 2).abs().max())
    check("torch.compile (QW, batched) == eager", e == 0.0, f"(max diff {e:.1e})")
    check("QW.nbytes: 1 byte per weight + scales", qw.nbytes() == 3 * 1024 * 768 + 3 * 768 * 4)

    # ---- 3b. native FP8 GEMM (cuBLASLt), when this GPU has it ---------------------------------------------
    from rwkv_next.kernels import fp8_native as NV
    if not NV.available(dev):
        print("skip native FP8 GEMM: no E4M3 x E4M3 kernels on this GPU / cuBLASLt")
    else:
        xs = torch.cat([torch.randn(5, 4096, generator=g) * torch.tensor([[1e-6], [1.0], [300.0], [1e4], [0.0]]),
                        torch.tensor([[448.0, -448.0, 2 ** -6, 2 ** -9 * 3, 1.0625, 1.03125, -1.0626, 0.0] * 512])]).to(dev).bfloat16()
        c, sc = NV.encode_act(xs, 2)
        y = xs.float() / sc[:, None]
        v1, vr = c[:6].view(torch.float8_e4m3fn).float(), y.to(torch.float8_e4m3fn).float()
        tie = ((y - v1).abs() - (y - vr).abs()).abs() < 1e-7                # torch rounds ties to even, the kernel away from zero
        check("activation encode == torch's float8 cast (ties aside)", bool((v1 == vr)[~tie].all()))
        rec = (v1 + c[6:].view(torch.float8_e4m3fn).float() / 16) * sc[:, None]
        big = xs.float().abs() >= xs.float().abs().amax(-1, keepdim=True) * 2.0 ** -14      # above the subnormal range
        check("two FP8 terms hold a bf16 activation exactly (elements above 2^-14 of the row's largest)",
              bool((rec == xs.float())[big].all()), f"(all elements: rel err {float((rec - xs.float()).norm() / xs.float().norm()):.1e})")
        for M, K, N, Bq in ((1, 1024, 2048, 1), (7, 1000, 333, 1), (64, 2560, 640, 1), (300, 1024, 2048, 1), (40, 1024, 512, 3)):
            w = torch.randn(Bq, K, N, generator=g).to(dev) * 0.05
            x = (torch.randn(Bq, M, K, generator=g) * torch.rand(Bq, M, 1, generator=g) * 3).to(dev).bfloat16()
            q, s = quantize_fp8(w)
            ref = torch.bmm(x.float(), dequantize_fp8(q, s))
            for terms, tol in ((2, 6e-3), (1, 6e-2)):
                out = (NV.fp8_native_matmul(x[0], q[0], s[0], terms).unsqueeze(0) if Bq == 1 else NV.fp8_native_matmul(x, q, s, terms)).float()
                err = float((out - ref).norm() / ref.norm())
                check(f"native M={M} K={K} N={N} batch {Bq} terms={terms}", err < tol, f"(rel err {err:.1e})")
        os.environ["RWKV_FP8_NATIVE"] = "1"
        qn = QW(torch.randn(2, 1024, 512, generator=g).to(dev).bfloat16() * 0.05, "fp8")
        xn = torch.randn(2, 40, 1024, generator=g).to(dev).bfloat16()
        e1 = float((torch.compile(lambda t: qn(t) * 2, dynamic=False)(xn).float() - qn(xn).float() * 2).abs().max())
        buf = torch.empty(2, 40, 512, device=dev, dtype=torch.bfloat16)
        gph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gph):
            buf.copy_(qn(xn))
        x2 = torch.randn(2, 40, 1024, generator=g).to(dev).bfloat16(); want = qn(x2).float(); xn.copy_(x2); gph.replay()
        check("native path: torch.compile == eager, CUDA graph replay == eager", e1 == 0.0 and float((buf.float() - want).abs().max()) == 0.0)
        os.environ.pop("RWKV_FP8_NATIVE")

    # ---- 4. bench ----------------------------------------------------------------------------------------
    if a.bench:
        from rwkv_next.kernels.int8_gemm import quantize_int8, int8_matmul_op, plan_int8
        from rwkv_next.kernels.int6_gemm import quantize_int6, int6_matmul_op, plan_int6
        from rwkv_next.kernels.fp8_gemm import fp8_matmul_op
        C = a.c
        shapes = [("att rkv", C, C), ("ffn key", C, 4 * C), ("ffn value", 4 * C, C), ("head", C, 65536)]
        NW = a.nw

        def timed(fn, n=30):
            for _ in range(3):
                fn()
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / n * 1e3

        print(f"\nms per call, C={C}, {NW} weights per shape in turn ({torch.cuda.get_device_name(dev)})")
        print(f"{'shape':<10}{'M':>5}{'bf16':>9}{'int8':>9}{'fp8':>9}{'int6':>9}")
        for name, K, N in shapes:
            ws = [(torch.randn(K, N, generator=g) * 0.05).to(dev).bfloat16() for _ in range(NW)]
            q8 = [quantize_int8(w, 128) for w in ws]; q6 = [quantize_int6(w, 128) for w in ws]; qf = [quantize_fp8(w) for w in ws]
            for M in (1, 4, 16, 64, 512):
                x = torch.randn(M, K, generator=g).to(dev).bfloat16()
                p8, p6, pf = plan_int8(M, N, K, 1), plan_int6(M, N, K, 1, dev), plan_fp8(M, N, K, 1, dev)
                it = {"i": 0}

                def rot(f):
                    def run():
                        it["i"] += 1
                        return f(it["i"] % NW)
                    return run
                t = [timed(rot(lambda i: x @ ws[i])), timed(rot(lambda i: int8_matmul_op(x, q8[i][0], q8[i][1], q8[i][2], *p8))),
                     timed(rot(lambda i: fp8_matmul_op(x, qf[i][0], qf[i][1], *pf))),
                     timed(rot(lambda i: int6_matmul_op(x, q6[i][0], q6[i][1], q6[i][2], q6[i][3], *p6)))]
                print(f"{name:<10}{M:>5}" + "".join(f"{v:>9.3f}" for v in t), flush=True)
            del ws, q8, q6, qf
            torch.cuda.empty_cache()

    print("\nALL OK" if ok else "\nFAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
