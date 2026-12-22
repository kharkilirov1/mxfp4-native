"""Runtime safety checks and step-boundary, sharded scale checkpoints."""
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

import mlx.core as mx

MiB = 1 << 20


def memory():
    return dict(peak_MiB=round(mx.get_peak_memory()/MiB, 2),
                active_MiB=round(mx.get_active_memory()/MiB, 2),
                cache_MiB=round(mx.get_cache_memory()/MiB, 2))


def host_stats():
    def read(*cmd):
        return subprocess.check_output(cmd, text=True, env=dict(os.environ, LC_ALL="C"))
    vm = read("/usr/bin/vm_stat")
    page = int(re.search(r"page size of (\d+)", vm)[1])
    pages = {k: int(v) for k, v in re.findall(r"^([^:\n]+):\s*(\d+)", vm, re.M)}
    # Speculative pages are included in free. Discount anonymous inactive pages.
    reclaim = min(pages["Pages inactive"], pages["File-backed pages"])
    swap = read("/usr/sbin/sysctl", "-n", "vm.swapusage")
    amount, unit = re.search(r"used\s*=\s*([0-9.]+)([KMGT])", swap).groups()
    return dict(available_MiB=int((pages["Pages free"] + reclaim)*page/MiB),
                swap_MiB=round(float(amount) * 1024**("KMGT".index(unit)-1), 2),
                swapouts=pages["Swapouts"])


def estimate(spec, tokens, context, group):
    d, n = spec["width"], spec["depth"]
    # State incl. aux Adam, row RMS and allocator padding. A second state is
    # budgeted even though outputs are drained in reverse groups.
    state = (spec["total_params"] - spec["adam_params"])*.80 + spec["adam_params"]*12
    proj = (36 if spec["banks"] else 12) * d*d
    work = group * proj * 2 + n*tokens*(d*80 + spec["heads"]*context*12)
    init = 4*d*d*56  # largest initializer including seven threshold comparisons
    return dict(state_est_MiB=round(state/MiB, 1),
                need_MiB=int(max(state + init, 2*state + work)/MiB) + 384)


class Guard:
    def __init__(self, cpu, need):
        self.cpu = cpu
        if cpu:
            self.report = dict(cpu=True)
            return
        if platform.system() != "Darwin" or platform.machine() != "arm64" or not mx.metal.is_available():
            raise RuntimeError("Requires native Apple silicon and MLX Metal. Use --cpu for tiny only.")
        mx.set_default_device(mx.gpu)
        self.start = host_stats()
        physical = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]))/MiB
        info = mx.device_info()
        rec = (info.get("max_recommended_working_set_size") or physical*MiB)/MiB
        self.limit = int(min(.70*physical, .90*rec, self.start["available_MiB"]-768))
        self.report = dict(physical_MiB=int(physical), recommended_MiB=int(rec),
                           limit_MiB=self.limit, **self.start)
        if need > self.limit:
            raise MemoryError(f"preflight refused {need} MiB with {self.report}")
        # MLX limits guide allocation. They do not enforce a hard OS quota.
        mx.set_memory_limit(self.limit*MiB)
        mx.set_cache_limit(128*MiB)

    def check(self, inspect_host=True):
        if self.cpu:
            return {}
        if mx.get_peak_memory() > self.limit*MiB:
            raise MemoryError(f"peak exceeded {self.limit} MiB")
        if not inspect_host:
            return {}
        now = host_stats()
        if (now["available_MiB"] < 640 or now["swapouts"] > self.start["swapouts"]
                or now["swap_MiB"] > self.start["swap_MiB"] + 8):
            raise MemoryError(f"memory pressure or new swap activity: {now}")
        return now


def shard(model, index):
    if index < 0:
        return {f"{field}.{k}": v for field in ("p", "m", "v")
                for k, v in getattr(model, field).items()}
    return {k+"."+name: v for k in model.blocks[index]
            for name, v in model.layers[k].state_dict().items() if v.size}


def save(model, root, guard):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"step-{model.step:08d}"
    if target.exists():
        raise FileExistsError(target)
    required = sum(l.persistent_bytes() for l in model.layers.values()) + 12*model.spec["adam_params"]
    if shutil.disk_usage(root).free < required + 512*MiB:
        raise OSError("insufficient checkpoint space")
    with tempfile.TemporaryDirectory(dir=root, prefix=".writing-") as tmp:
        for i in range(-1, model.n):
            guard.check(i % 5 == 0)
            mx.save_safetensors(str(Path(tmp)/f"{i}.safetensors"), shard(model, i))
        (Path(tmp)/"manifest.json").write_text(json.dumps(dict(
            version=1, config=model.cfg, step=model.step), sort_keys=True))
        os.rename(tmp, target)
    return target


def restore(model, path, guard):
    base = Path(path)
    meta = json.loads((base/"manifest.json").read_text())
    if (meta["version"] != 1 or meta["config"] != model.cfg
            or type(meta["step"]) is not int or meta["step"] < 1):
        raise ValueError("checkpoint configuration mismatch")
    for i in range(-1, model.n):
        guard.check(i % 5 == 0)
        arrays = mx.load(str(base/f"{i}.safetensors"))
        expected = shard(model, i)
        if arrays.keys() != expected.keys() or any(
                a.shape != expected[k].shape or a.dtype != expected[k].dtype for k, a in arrays.items()):
            raise ValueError(f"invalid checkpoint shard {i}")
        mx.eval(arrays)
        if i < 0:
            for k, a in arrays.items():
                field, key = k.split(".", 1)
                getattr(model, field)[key] = a
        else:
            for k in model.blocks[i]:
                layer = model.layers[k]
                layer.load_state_dict({name: arrays[k+"."+name] if v.size else v
                                       for name, v in layer.state_dict().items()})
        del expected, arrays
    model.step = meta["step"]
    model.check_finite()
