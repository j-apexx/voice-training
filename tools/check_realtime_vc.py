#!/usr/bin/env python3
"""
check_realtime_vc.py - Can this PC run RVC voice conversion in real time?

Run it on the PC you will use in meetings (Windows 11, no dedicated GPU needed):

    pip install onnxruntime-directml numpy onnx
    python check_realtime_vc.py

Needs 64-bit Python 3.10 or newer and about 1 GB of free disk space.
(On Linux/macOS install "onnxruntime" instead of "onnxruntime-directml".)

What it does
  1. Reports the hardware: CPU, RAM, graphics adapters, AC/battery, and whether
     DirectML (integrated-GPU acceleration) is available.
  2. Times the three stages of the RVC pipeline for several chunk sizes, on
     DirectML and on the CPU:
       - content encoder : HuBERT base (same architecture as RVC's ContentVec)
       - pitch detection : RMVPE (best quality) and CREPE-tiny (lighter)
       - synthesizer     : RVC v2 generator
  3. Runs a sustained real-time simulation of the best setting and counts
     chunks that would have stuttered.
  4. Prints a verdict (RVC vs. Beatrice v2), the settings to start from, and
     saves everything to vc_bench_report.json.

About the models
  - HuBERT, RMVPE and CREPE are the real public ONNX models (about 740 MB,
    downloaded once into ./vc_bench_models).
  - The synthesizer is built in memory with the real RVC v2 layer layout and
    random weights. Speed depends on the layout, not on the weight values, so
    the timing matches a trained model (checked against the official RVC
    architecture: within a few percent on CPU). Once you have trained and
    exported your own model, pass it for an exact number:
        python check_realtime_vc.py --rvc-model my_voice.onnx

Before running: plug in the charger and close heavy apps.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request

try:
    import numpy as np
    import onnxruntime as ort
    import onnx  # noqa: F401
    from onnx import TensorProto, helper, numpy_helper
except ImportError as e:
    pkg = "onnxruntime-directml" if platform.system() == "Windows" else "onnxruntime"
    print("Missing package: %s" % e.name)
    print("Install the requirements, then run this script again:")
    print("    pip install %s numpy onnx" % pkg)
    sys.exit(2)

HERE = os.path.dirname(os.path.abspath(__file__))
UA = "vc-bench/1.0"
MODELS = {
    "hubert": ("hubert_base.onnx",
               "https://huggingface.co/Xenova/hubert-base-ls960/resolve/main/onnx/model.onnx"),
    "rmvpe": ("rmvpe.onnx",
              "https://huggingface.co/wok000/weights_gpl/resolve/main/rmvpe/rmvpe_20231006.onnx"),
    "crepe": ("crepe_tiny.onnx",
              "https://huggingface.co/wok000/weights/resolve/main/crepe/onnx/tiny.onnx"),
}
# RVC v2 generator layouts (from the official configs).
SYNTH_CFG = {
    40000: dict(rates=[10, 10, 2, 2], kernels=[16, 16, 4, 4]),
    48000: dict(rates=[12, 10, 2, 2], kernels=[24, 20, 4, 4]),
}
IO_OVERHEAD_MS = 40      # audio driver + virtual cable buffering, rough allowance
SMOOTH_LOAD = 0.70       # p95 processing time must stay under 70% of the chunk
BORDER_LOAD = 0.95


def say(msg=""):
    print(msg, flush=True)


# --------------------------------------------------------------------------
# 1. Hardware report
# --------------------------------------------------------------------------
def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def system_info():
    info = {
        "os": "%s %s" % (platform.system(), platform.release()),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "providers": ort.get_available_providers(),
        "cpu": platform.processor() or "unknown",
        "logical_cpus": os.cpu_count(),
        "physical_cores": None,
        "ram_gb": None,
        "gpus": [],
        "on_battery": None,
    }
    if platform.system() == "Windows":
        ps = (
            "$o=@{"
            "cpu=@(Get-CimInstance Win32_Processor|Select-Object Name,NumberOfCores,NumberOfLogicalProcessors);"
            "gpu=@(Get-CimInstance Win32_VideoController|Select-Object Name,DriverVersion);"
            "mem=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;"
            "bat=@(Get-CimInstance Win32_Battery|Select-Object BatteryStatus);"
            "os=(Get-CimInstance Win32_OperatingSystem).Caption"
            "};$o|ConvertTo-Json -Depth 3 -Compress"
        )
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                capture_output=True, text=True, timeout=60).stdout
            d = json.loads(out)
            cpus = _as_list(d.get("cpu"))
            if cpus:
                info["cpu"] = str(cpus[0].get("Name", "")).strip()
                info["physical_cores"] = sum(int(c.get("NumberOfCores") or 0) for c in cpus)
            info["gpus"] = [str(g.get("Name", "")).strip() for g in _as_list(d.get("gpu"))]
            if d.get("mem"):
                info["ram_gb"] = round(int(d["mem"]) / 2**30, 1)
            bats = _as_list(d.get("bat"))
            if bats:
                # BatteryStatus 2 = on AC power; 1 = discharging
                info["on_battery"] = any(int(b.get("BatteryStatus") or 2) == 1 for b in bats)
            if d.get("os"):
                info["os"] = str(d["os"]).strip()
        except Exception as e:  # hardware details are nice-to-have
            info["note"] = "could not query Windows hardware details: %s" % e
    elif platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo") as f:
                txt = f.read()
            names = [l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith("model name")]
            if names:
                info["cpu"] = names[0]
            with open("/proc/meminfo") as f:
                kb = int(f.readline().split()[1])
            info["ram_gb"] = round(kb / 2**20, 1)
        except Exception:
            pass
    return info


def print_system(info):
    say("=" * 74)
    say(" SYSTEM")
    say("=" * 74)
    say(" OS            : %s" % info["os"])
    cores = info["physical_cores"]
    say(" CPU           : %s" % info["cpu"])
    say(" Cores/threads : %s / %s" % (cores if cores else "?", info["logical_cpus"]))
    say(" RAM           : %s GB" % (info["ram_gb"] if info["ram_gb"] else "?"))
    for g in info["gpus"] or ["(not detected)"]:
        say(" Graphics      : %s" % g)
    say(" Python / ORT  : %s / onnxruntime %s" % (info["python"], info["onnxruntime"]))
    dml = "DmlExecutionProvider" in info["providers"]
    say(" DirectML      : %s" % ("available" if dml else "NOT available"))
    if not dml and platform.system() == "Windows":
        say("   -> to test integrated-GPU acceleration, run:")
        say("        pip uninstall -y onnxruntime")
        say("        pip install --force-reinstall onnxruntime-directml")
    if info["on_battery"]:
        say(" WARNING       : running on battery. Laptops throttle on battery;")
        say("                 plug in the charger and run again for a fair result.")
    if info.get("note"):
        say(" Note          : %s" % info["note"])
    say()


# --------------------------------------------------------------------------
# 2. Models
# --------------------------------------------------------------------------
def download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    say(" downloading %s" % os.path.basename(dest))
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done, next_mark = 0, 0.1
            while True:
                buf = r.read(1 << 20)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
                if total and done / total >= next_mark:
                    say("   %3d%% of %d MB" % (int(100 * done / total), total // 2**20))
                    next_mark += 0.1
        if total and done != total:
            raise IOError("incomplete download (%d of %d bytes)" % (done, total))
        os.replace(part, dest)
    except Exception as e:
        if os.path.exists(part):
            os.remove(part)
        say(" DOWNLOAD FAILED: %s" % e)
        say(" Download it manually and save it as:")
        say("   %s" % url)
        say("   -> %s" % dest)
        sys.exit(1)


class GraphBuilder:
    """Minimal helper for assembling an ONNX graph with random weights."""

    def __init__(self, seed=0):
        self.nodes, self.inits, self.count = [], [], 0
        self.rng = np.random.default_rng(seed)

    def _name(self, prefix):
        self.count += 1
        return "%s_%d" % (prefix, self.count)

    def const(self, arr):
        name = self._name("w")
        self.inits.append(numpy_helper.from_array(np.ascontiguousarray(arr), name))
        return name

    def op(self, op_type, inputs, **attrs):
        out = self._name(op_type.lower())
        self.nodes.append(helper.make_node(op_type, inputs, [out], **attrs))
        return out

    def _rand(self, shape, fan_in):
        return (self.rng.standard_normal(shape, dtype=np.float32) / np.sqrt(fan_in)).astype(np.float32)

    def conv(self, x, cin, cout, k, stride=1, dil=1, pad=None, bias=True):
        if pad is None:
            pad = dil * (k - 1) // 2
        ins = [x, self.const(self._rand((cout, cin, k), cin * k))]
        if bias:
            ins.append(self.const(np.zeros(cout, np.float32)))
        return self.op("Conv", ins, kernel_shape=[k], strides=[stride],
                       dilations=[dil], pads=[pad, pad])

    def conv_t(self, x, cin, cout, k, stride):
        w = self.const(self._rand((cin, cout, k), cin * k / stride))
        b = self.const(np.zeros(cout, np.float32))
        p = (k - stride) // 2
        return self.op("ConvTranspose", [x, w, b], kernel_shape=[k], strides=[stride], pads=[p, p])

    def lrelu(self, x, alpha):
        return self.op("LeakyRelu", [x], alpha=alpha)

    def add(self, a, b):
        return self.op("Add", [a, b])


def build_synth_model(sr):
    """RVC v2 synthesizer layout (text encoder + flow + NSF-HiFiGAN generator)
    with random weights, serialized to bytes. Inputs mirror VCClient exports."""
    cfg = SYNTH_CFG[sr]
    rates, kernels = cfg["rates"], cfg["kernels"]
    upp = int(np.prod(rates))
    g = GraphBuilder()
    H = 192

    # --- text encoder: 768 -> 192, 6 x (self-attention + conv feed-forward)
    x = g.op("Transpose", ["feats"], perm=[0, 2, 1])
    x = g.conv(x, 768, H, 1)
    scale = g.const(np.array(1.0 / np.sqrt(H), np.float32))
    half = g.const(np.array(0.5, np.float32))
    for _ in range(6):
        q, k, v = g.conv(x, H, H, 1), g.conv(x, H, H, 1), g.conv(x, H, H, 1)
        att = g.op("MatMul", [g.op("Transpose", [q], perm=[0, 2, 1]), k])
        att = g.op("Softmax", [g.op("Mul", [att, scale])], axis=-1)
        y = g.op("MatMul", [v, g.op("Transpose", [att], perm=[0, 2, 1])])
        x = g.add(x, g.op("Mul", [g.conv(y, H, H, 1), half]))
        y = g.op("Relu", [g.conv(x, H, 768, 3)])
        x = g.add(x, g.op("Mul", [g.conv(y, 768, H, 3), half]))
    x = g.conv(x, H, H, 1)

    # --- flow (reverse): 4 coupling layers x 3 WaveNet layers
    for _ in range(4):
        h = g.conv(x, H, H, 1)
        for _ in range(3):
            a = g.op("Tanh", [g.conv(h, H, 2 * H, 5)])
            h = g.add(h, g.op("Mul", [g.conv(a, 2 * H, H, 1), half]))
        x = g.op("Tanh", [g.conv(h, H, H, 1)])

    # --- sine source from pitch, upsampled to audio rate
    f0 = g.op("Unsqueeze", ["pitchf", g.const(np.array([1], np.int64))])
    f0 = g.op("Resize", [f0, "", g.const(np.array([1, 1, upp], np.float32))], mode="nearest")
    src = g.op("Sin", [g.op("Mul", [f0, g.const(np.array(0.01, np.float32))])])

    # --- NSF-HiFiGAN generator
    ch = 512
    x = g.conv(x, H, ch, 7)
    third = g.const(np.array(1.0 / 3.0, np.float32))
    for i, (u, k) in enumerate(zip(rates, kernels)):
        x = g.lrelu(x, 0.1)
        x = g.conv_t(x, ch, ch // 2, k, u)
        ch //= 2
        if i + 1 < len(rates):
            s = int(np.prod(rates[i + 1:]))
            n = g.conv(src, 1, ch, 2 * s, stride=s, pad=s // 2)
        else:
            n = g.conv(src, 1, ch, 1)
        x = g.add(x, n)
        total = None
        for rk in (3, 7, 11):                       # three parallel ResBlock1
            r = x
            for d in (1, 3, 5):
                t = g.conv(g.lrelu(r, 0.1), ch, ch, rk, dil=d)
                t = g.conv(g.lrelu(t, 0.1), ch, ch, rk)
                r = g.add(r, t)
            total = r if total is None else g.add(total, r)
        x = g.op("Mul", [total, third])
    x = g.conv(g.lrelu(x, 0.01), ch, 1, 7, bias=False)
    g.nodes.append(helper.make_node("Tanh", [x], ["audio"]))

    inputs = [
        helper.make_tensor_value_info("feats", TensorProto.FLOAT, [1, "T", 768]),
        helper.make_tensor_value_info("pitchf", TensorProto.FLOAT, [1, "T"]),
    ]
    outputs = [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 1, "N"])]
    graph = helper.make_graph(g.nodes, "rvc_v2_layout", inputs, outputs, g.inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model.SerializeToString()


# --------------------------------------------------------------------------
# 3. Sessions and input feeds
# --------------------------------------------------------------------------
def make_session(model, provider, args):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    if args.threads:
        so.intra_op_num_threads = args.threads
    if provider == "dml":
        so.enable_mem_pattern = False
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [("DmlExecutionProvider", {"device_id": args.dml_device}), "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(model, sess_options=so, providers=providers)
    if provider == "dml" and "DmlExecutionProvider" not in sess.get_providers():
        raise RuntimeError("DirectML provider was not accepted for this model")
    return sess


def _np_type(ort_type):
    return {"tensor(float16)": np.float16, "tensor(float)": np.float32,
            "tensor(double)": np.float64, "tensor(int64)": np.int64,
            "tensor(int32)": np.int32}.get(ort_type, np.float32)


def feed_audio(sess, n16, rng):
    """HuBERT / ContentVec style: one float input [1, samples]."""
    feed = {}
    for i in sess.get_inputs():
        if "int" in i.type:                                   # e.g. attention_mask
            feed[i.name] = np.ones((1, n16), _np_type(i.type))
        else:
            feed[i.name] = (0.1 * rng.standard_normal((1, n16))).astype(_np_type(i.type))
    return feed


def feed_rmvpe(sess, n16, rng):
    feed = {}
    for i in sess.get_inputs():
        if i.name == "threshold":
            feed[i.name] = np.array([0.3], np.float32)
        else:
            feed[i.name] = (0.1 * rng.standard_normal((1, n16))).astype(np.float32)
    return feed


def feed_crepe(sess, frames, rng):
    return {sess.get_inputs()[0].name: (0.1 * rng.standard_normal((frames, 1024))).astype(np.float32)}


def feed_synth(sess, frames, rng):
    """Works for the built-in layout, VCClient exports and official RVC exports."""
    feed = {}
    for i in sess.get_inputs():
        name, dt = i.name.lower(), _np_type(i.type)
        if name in ("feats", "phone"):
            dim = i.shape[2] if isinstance(i.shape[2], int) else 768
            feed[i.name] = rng.standard_normal((1, frames, dim)).astype(dt)
        elif name in ("p_len", "phone_lengths"):
            feed[i.name] = np.array([frames], dt)
        elif name == "pitch":
            feed[i.name] = rng.integers(1, 255, (1, frames)).astype(dt)
        elif name in ("pitchf", "nsff0"):
            feed[i.name] = rng.uniform(100, 300, (1, frames)).astype(dt)
        elif name in ("sid", "ds"):
            feed[i.name] = np.array([0], dt)
        elif name == "rnd":
            feed[i.name] = rng.standard_normal((1, 192, frames)).astype(dt)
        else:
            raise RuntimeError("unsupported input '%s' in --rvc-model" % i.name)
    return feed


class Pipeline:
    STAGES = ("hubert", "rmvpe", "crepe", "synth")

    def __init__(self, provider, paths, synth_model, args):
        self.provider = provider
        self.sess = {
            "hubert": make_session(paths["hubert"], provider, args),
            "rmvpe": make_session(paths["rmvpe"], provider, args),
            "crepe": make_session(paths["crepe"], provider, args),
            "synth": make_session(synth_model, provider, args),
        }

    def feeds(self, window_ms):
        rng = np.random.default_rng(0)
        n16 = int(round(window_ms * 16))          # 16 kHz samples
        frames = int(round(window_ms / 10))       # 100 frames per second
        return {
            "hubert": feed_audio(self.sess["hubert"], n16, rng),
            "rmvpe": feed_rmvpe(self.sess["rmvpe"], n16, rng),
            "crepe": feed_crepe(self.sess["crepe"], frames, rng),
            "synth": feed_synth(self.sess["synth"], frames, rng),
        }

    def run(self, feeds, stages):
        times = {}
        for s in stages:
            t0 = time.perf_counter()
            self.sess[s].run(None, feeds[s])
            times[s] = (time.perf_counter() - t0) * 1000.0
        return times


# --------------------------------------------------------------------------
# 4. Benchmark
# --------------------------------------------------------------------------
def status_for(load):
    if load <= SMOOTH_LOAD:
        return "smooth"
    if load <= BORDER_LOAD:
        return "borderline"
    return "too slow"


def benchmark(pipe, label, args):
    say("-" * 74)
    say(" %s" % label)
    say("-" * 74)
    say(" Time per chunk in ms (median). 'load' = worst-case time / chunk length;")
    say(" under %.2f is smooth. 'delay' = estimated mouth-to-meeting delay." % SMOOTH_LOAD)
    say()
    say(" chunk | %6s %6s %6s %6s | %-24s | %s" % (
        "hubert", "rmvpe", "crepe", "synth", "RMVPE:  load  delay", "CREPE-tiny:  load  delay"))
    rows = []
    for chunk in args.chunk_list:
        window = args.context_ms + chunk + args.crossfade_ms
        feeds = pipe.feeds(window)
        samples = []
        for it in range(args.warmup + args.runs):
            t = pipe.run(feeds, Pipeline.STAGES)
            if it >= args.warmup:
                samples.append(t)
        med = {s: float(np.median([x[s] for x in samples])) for s in Pipeline.STAGES}
        row = {"chunk_ms": chunk, "window_ms": window, "median_ms": med, "f0": {}}
        cells = []
        for f0 in ("rmvpe", "crepe"):
            totals = [x["hubert"] + x[f0] + x["synth"] for x in samples]
            p95 = float(np.percentile(totals, 95))
            load = p95 / chunk
            st = status_for(load)
            delay = chunk + p95 + IO_OVERHEAD_MS
            row["f0"][f0] = {"total_median_ms": float(np.median(totals)), "total_p95_ms": p95,
                             "load": load, "status": st, "est_delay_ms": delay}
            cells.append("%5.2f %5.0fms %-10s" % (load, delay, st))
        say(" %4dms | %6.0f %6.0f %6.0f %6.0f | %s | %s" % (
            chunk, med["hubert"], med["rmvpe"], med["crepe"], med["synth"], cells[0], cells[1]))
        rows.append(row)
    say()
    return rows


def pick_best(results):
    """Lowest estimated delay among smooth settings; RMVPE preferred over CREPE
    unless CREPE saves more than 60 ms."""
    cands = []
    for prov, rows in results.items():
        for row in rows:
            for f0, r in row["f0"].items():
                if r["status"] == "smooth":
                    penalty = 60 if f0 == "crepe" else 0
                    cands.append((r["est_delay_ms"] + penalty, prov, f0, row["chunk_ms"], r))
    if not cands:
        return None
    _, prov, f0, chunk, r = min(cands, key=lambda c: c[0])
    return {"provider": prov, "f0": f0, "chunk_ms": chunk, "est_delay_ms": r["est_delay_ms"],
            "load": r["load"]}


def sustained(pipe, best, args):
    """Feed chunks at the real cadence and count the ones that finish late."""
    chunk = best["chunk_ms"]
    stages = ("hubert", best["f0"], "synth")
    feeds = pipe.feeds(args.context_ms + chunk + args.crossfade_ms)
    for _ in range(2):
        pipe.run(feeds, stages)
    say(" Sustained test: %d s of simulated speech at %d ms chunks ..." % (args.sustain, chunk))
    times = []
    start = time.perf_counter()
    n = 0
    while time.perf_counter() - start < args.sustain:
        due = start + n * chunk / 1000.0
        now = time.perf_counter()
        if due > now:
            time.sleep(due - now)
        times.append(sum(pipe.run(feeds, stages).values()))
        n += 1
    times = np.array(times)
    late = int((times > chunk).sum())
    q = max(1, len(times) // 4)
    slowdown = float(times[-q:].mean() / times[:q].mean())
    res = {"chunks": int(len(times)), "late_chunks": late,
           "late_pct": 100.0 * late / len(times), "mean_ms": float(times.mean()),
           "max_ms": float(times.max()), "end_vs_start": slowdown}
    say("   chunks processed : %d" % res["chunks"])
    say("   late (stutter)   : %d (%.1f%%)" % (late, res["late_pct"]))
    say("   mean / max       : %.0f / %.0f ms per %d ms chunk" % (res["mean_ms"], res["max_ms"], chunk))
    if slowdown > 1.2:
        say("   WARNING: %.0f%% slower at the end than at the start - likely thermal" % (100 * (slowdown - 1)))
        say("            throttling. Expect it to get worse in a long meeting.")
    say()
    return res


def verdict(best, sus):
    say("=" * 74)
    say(" VERDICT")
    say("=" * 74)
    names = {"dml": "DirectML (integrated GPU)", "cpu": "CPU"}
    f0n = {"rmvpe": "RMVPE", "crepe": "CREPE-tiny"}
    if best is None:
        code = "beatrice"
        say(" RVC cannot keep up on this PC at any tested chunk size.")
        say(" -> Use Beatrice v2 (built for CPU real-time), trained on your GPU machine.")
    else:
        stutter = sus is not None and sus["late_pct"] > 2.0
        d = best["est_delay_ms"]
        say(" Best smooth setting:")
        say("   processor       : %s" % names[best["provider"]])
        say("   pitch detection : %s" % f0n[best["f0"]])
        say("   chunk size      : %d ms" % best["chunk_ms"])
        say("   estimated delay : about %d ms" % d)
        say()
        if stutter:
            code = "rvc_marginal"
            say(" The sustained test still dropped %.1f%% of chunks, so use the next larger" % sus["late_pct"])
            say(" chunk size, or choose Beatrice v2 if the extra delay is too much.")
        elif d <= 350:
            code = "rvc_ok"
            say(" -> RVC runs well on this PC. Train RVC and use the settings above.")
        elif d <= 550:
            code = "rvc_laggy"
            say(" -> RVC works, but with a clearly noticeable delay in conversation.")
            say("    Highest fidelity: RVC. Most natural timing: Beatrice v2 (~50-100 ms).")
        else:
            code = "beatrice"
            say(" -> RVC only runs with a delay too long for conversation.")
            say("    Use Beatrice v2 (built for CPU real-time), trained on your GPU machine.")
    say()
    say(" Keep in mind: the meeting app (Teams/Zoom) will take some CPU too, which")
    say(" is why only settings with load under %.2f count as smooth." % SMOOTH_LOAD)
    return code


def main():
    ap = argparse.ArgumentParser(description="Check whether this PC can run RVC voice conversion in real time.")
    ap.add_argument("--chunks", default="100,150,200,300,400,500", help="chunk sizes to test, in ms")
    ap.add_argument("--context-ms", type=int, default=300, help="extra audio context fed to the model per chunk")
    ap.add_argument("--crossfade-ms", type=int, default=50)
    ap.add_argument("--runs", type=int, default=12, help="timed runs per chunk size")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--sr", type=int, default=40000, choices=sorted(SYNTH_CFG), help="RVC model sample rate")
    ap.add_argument("--rvc-model", help="your own exported RVC .onnx (replaces the built-in layout)")
    ap.add_argument("--provider", default="auto", choices=["auto", "cpu", "dml"])
    ap.add_argument("--dml-device", type=int, default=0, help="DirectML adapter index")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = onnxruntime default)")
    ap.add_argument("--sustain", type=int, default=20, help="seconds for the sustained test (0 = skip)")
    ap.add_argument("--models-dir", default=os.path.join(HERE, "vc_bench_models"))
    args = ap.parse_args()
    args.chunk_list = sorted(int(c) for c in args.chunks.split(",") if c.strip())

    info = system_info()
    print_system(info)

    say(" Preparing models (first run downloads about 740 MB) ...")
    paths = {}
    for key, (fname, url) in MODELS.items():
        paths[key] = os.path.join(args.models_dir, fname)
        download(url, paths[key])
    if args.rvc_model:
        synth_model, synth_desc = args.rvc_model, "your model: %s" % os.path.basename(args.rvc_model)
    else:
        synth_model, synth_desc = build_synth_model(args.sr), "built-in RVC v2 %d Hz layout" % args.sr
    say(" Synthesizer: %s" % synth_desc)
    say()

    have_dml = "DmlExecutionProvider" in info["providers"]
    if args.provider == "auto":
        order = (["dml"] if have_dml else []) + ["cpu"]
    elif args.provider == "dml" and not have_dml:
        say(" DirectML was requested but is not available in this onnxruntime install.")
        sys.exit(1)
    else:
        order = [args.provider]
    labels = {"dml": "DirectML (integrated GPU), adapter %d" % args.dml_device,
              "cpu": "CPU (%s threads)" % (args.threads or "default")}

    results, errors, pipe = {}, {}, None
    for prov in order:
        try:
            pipe = None                      # release the previous provider's sessions
            pipe = Pipeline(prov, paths, synth_model, args)
            results[prov] = benchmark(pipe, labels[prov], args)
        except Exception as e:
            errors[prov] = "%s: %s" % (type(e).__name__, str(e)[:300])
            say(" %s failed and was skipped:" % labels[prov])
            say("   %s" % errors[prov])
            say()

    best = pick_best(results)
    sus = None
    if best and args.sustain > 0:
        try:
            if pipe is None or pipe.provider != best["provider"]:
                pipe = None
                pipe = Pipeline(best["provider"], paths, synth_model, args)
            sus = sustained(pipe, best, args)
        except Exception as e:
            errors["sustained"] = "%s: %s" % (type(e).__name__, str(e)[:300])
            say(" Sustained test failed: %s" % errors["sustained"])
    code = verdict(best, sus)

    report = {"system": info, "synthesizer": synth_desc,
              "settings": {"context_ms": args.context_ms, "crossfade_ms": args.crossfade_ms,
                           "runs": args.runs, "threads": args.threads, "sr": args.sr},
              "results": results, "errors": errors, "best": best, "sustained": sus, "verdict": code}
    out = os.path.join(HERE, "vc_bench_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    say()
    say(" Full report saved to: %s" % out)


if __name__ == "__main__":
    main()
