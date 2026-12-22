"""Fixed assignment QMM diagnostics before any update, one projection at a time.

python -m examples.diagnose_qmm --cpu
python -m examples.diagnose_qmm --profile 1b
The 1b case uses actual 1536 x 6144 expert shapes but no decoder. Each
expert has its own weights. Both QMM calls read the same packed bytes.
The FP32 reference expands only one expert for validation. No training.
"""
import argparse
import gc
import math

import mlx.core as mx
import numpy as np

from examples.decoder_mlx import dimensions
from examples.fast_decoder import bind, panel_for, product
from examples.scale_mlx import emit
from examples.scale_runtime import Guard, estimate, memory
from mx6_mlx import MX6Linear


ASSIGNMENTS = [(32,32,32,32), (128,0,0,0), (0,0,128,0),
               (1,3,7,117), (0,65,0,63), (15,16,17,80)]
LIMITS = {"relative_l2":.015, "max_over_reference_peak":.02}


def compare(a, ref):
    diff = np.abs(a-ref)
    return dict(relative_l2=float(np.linalg.norm(diff)/max(np.linalg.norm(ref),1e-12)),
                max_over_reference_peak=float(diff.max()/max(abs(ref).max(),1e-12)),
                max_abs=float(diff.max()), n_different=int(np.count_nonzero(diff)))


def probe(cols, rows, name, guard):
    layers = []
    for i in range(4):
        layer = MX6Linear(cols, rows, compact_state=True, integrator=3, backend="packed", sr_seed=i)
        mx.eval(layer.state_dict())
        layers.append(layer)
        guard.check()
    panel = panel_for(layers, mx.zeros((4,)))
    mx.eval(panel)
    bind(layers,panel)
    mx.eval([l.state_dict() for l in layers])
    failures = []
    # Keep row count, distribution and token order fixed between implementations.
    for transpose in (True, False):
        op = "forward" if transpose else "dx"
        width = cols if transpose else rows
        x = mx.random.normal((128,width)).astype(mx.bfloat16)
        x[0,0] = 12.
        gate = mx.random.normal((4, rows if transpose else cols)) / math.sqrt(rows if transpose else cols)
        mx.eval(x,gate)
        for counts in ASSIGNMENTS:
            ids = mx.array(np.repeat(np.arange(4),counts),mx.uint32)
            grouped = product(x,panel,ids,transpose)
            mx.eval(grouped)
            regular, reference = [], []
            start = 0
            for e,count in enumerate(counts):
                if not count:
                    continue
                l = layers[e]
                active = x[start:start+count]
                regular.append(mx.quantized_matmul(active,mx.view(l._codes_packed,mx.uint32),
                               l.scale,transpose=transpose,group_size=32,bits=4,mode="mxfp4"))
                w = l.weight()
                reference.append(active.astype(mx.float32) @ (w.T if transpose else w))
                mx.eval(regular[-1],reference[-1])
                del w
                start += count
            qmm = mx.concatenate(regular,axis=0)
            truth = mx.concatenate(reference,axis=0)
            q, g, r = (np.asarray(z.astype(mx.float32)) for z in (qmm,grouped,truth))
            if not all(np.all(np.isfinite(t)) for t in (q,g,r)):
                raise FloatingPointError((name,op,counts))
            stats = dict(qmm_fp32=compare(q,r), gather_fp32=compare(g,r),
                         gather_qmm=compare(g,q), bf16_rounding=compare(
                         np.asarray(truth.astype(mx.bfloat16).astype(mx.float32)),r))
            # Check each live interval separately so a one-token expert cannot
            # hide behind a large well-behaved segment.
            worst = {k:0. for k in LIMITS}
            for start,end in zip(np.cumsum([0,*counts]),np.cumsum(counts)):
                if end > start:
                    for candidate in (q,g):
                        err = compare(candidate[start:end], r[start:end])
                        for key in worst:
                            worst[key] = max(worst[key],err[key])
            ok = all(worst[k] <= v for k,v in LIMITS.items())
            if not ok:
                failures.append((name,op,counts))
            # A separate synthetic downstream classifier, never used to
            # dispatch the measured products. This is a sensitivity indicator.
            score = np.asarray(qmm.astype(mx.float32) @ gate.T)
            alt = np.asarray(grouped.astype(mx.float32) @ gate.T)
            margin = -np.diff(np.sort(score,axis=1)[:, -2:][:, ::-1], axis=1).ravel()
            change = score.argmax(axis=1) != alt.argmax(axis=1)
            emit("fixed_qmm",projection=name, op=op, cols=cols,rows=rows,counts=counts,
                 worst_live_segment=worst,ok=ok,synthetic_changed=int(change.sum()),
                 max_changed_margin=float(margin[change].max()) if change.any() else None,
                 **stats, **memory())
            guard.check()
    return failures


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--profile",choices=("tiny","1b"),default="tiny")
    p.add_argument("--seed",type=int,default=7)
    a=p.parse_args()
    if a.cpu:
        if a.profile!="tiny":
            p.error("the CPU check is restricted to tiny")
        mx.set_default_device(mx.cpu)
    spec=dimensions("moe",a.profile)
    # Apply the full decoder budget even though only a single projection
    # and one dense validation matrix are allocated at once.
    guard=Guard(a.cpu,estimate(spec,128,128,1)["need_MiB"])
    emit("config",device=mx.device_info(),mlx=mx.__version__,guard=guard.report,
         thresholds=LIMITS,**vars(a))
    mx.random.seed(a.seed)
    failures=[]
    d=spec["width"]
    for name,cols,rows in (("up",d,4*d),("down",4*d,d)):
        gc.collect()
        mx.clear_cache()
        failures += probe(cols,rows,name,guard)
    emit("summary",cases=4*len(ASSIGNMENTS),failures=failures)
    if failures:
        raise SystemExit(1)


if __name__=="__main__":
    main()
