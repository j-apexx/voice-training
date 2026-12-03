#!/usr/bin/env python3
"""
train.py - train an RVC v2 voice model from the clips in training/datasets.

Run on the Ubuntu GPU machine, from anywhere:

    python training/train.py                  # everything, start to finish
    python training/train.py train export     # only these stages (e.g. to resume)
    python training/train.py --epochs 400     # continue an earlier run to 400
    python training/train.py --skip upload    # everything except the upload

Result, ready to load in the w-okada voice changer on the Windows PC:

    training/output/<name>/<name>.pth      the voice model
    training/output/<name>/<name>.index    the index file (improves likeness)

Hugging Face settings go in training/.env (copy training/.env.example):

    HF_TOKEN          access token with write permission
    HF_DATASET_REPO   private dataset repo holding the voice clips
    HF_MODEL_REPO     private model repo that receives the trained model

Stages (all run by default, in this order; finished ones are skipped):
    setup       download the trainer, create its Python environment, fetch
                the pitch and content models (about 10 GB, first run only)
    download    fetch the clips from HF_DATASET_REPO into training/datasets
                (skipped when HF_DATASET_REPO is not set)
    preprocess  resample the clips to mono and slice them into ~3 s segments
    extract     pitch (RMVPE) and content (ContentVec) features per segment
    train       fine-tune the pretrained RVC v2 base on the target voice
    index       build the retrieval index from the content features
    export      copy the final .pth and .index into training/output/<name>/
    upload      push that .pth and .index to HF_MODEL_REPO, which is created
                private if missing and refused if it is public
                (skipped when HF_MODEL_REPO is not set)

The model code, pretrained base weights and training loop are Applio's
(https://github.com/IAHispano/Applio, MIT), pinned to a fixed commit so a
run is reproducible. This script drives it without the web UI and checks
that every stage really produced its files.

Needs: git, uv (https://docs.astral.sh/uv/) and an NVIDIA GPU with a working
driver. Without a GPU it still runs, on the CPU, far too slowly for a real
training run. Only use recordings you have the right to use.
"""
import argparse
import os

import re
import shutil
import subprocess
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
APPLIO_DIR = os.path.join(HERE, ".applio")
APPLIO_REPO = "https://github.com/IAHispano/Applio.git"
APPLIO_COMMIT = "b04a24baec709cbfac1e4bb9e960dde730906b62"   # 2026-11-25
VENV_PYTHON = os.path.join(APPLIO_DIR, ".venv", "bin", "python")
SETUP_MARKER = os.path.join(APPLIO_DIR, ".setup_done")
RUNS_DIR = os.path.join(HERE, "runs")
OUTPUT_DIR = os.path.join(HERE, "output")
HUB_SCRIPT = os.path.join(HERE, "hub.py")
HUB_CACHE = os.path.join(HERE, ".hf_dataset")
ENV_FILES = [os.path.join(os.path.dirname(HERE), ".env"), os.path.join(HERE, ".env")]   # later wins
TORCH_INDEX = {"cu128": "https://download.pytorch.org/whl/cu128",
               "cpu": "https://download.pytorch.org/whl/cpu"}
STAGES = ["setup", "download", "preprocess", "extract", "train", "index", "export", "upload"]
HUB_SETTING = {"download": "HF_DATASET_REPO", "upload": "HF_MODEL_REPO"}
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")
MIN_MINUTES = 10


def say(msg=""):
    print(msg, flush=True)


def fail(msg):
    sys.exit("\nERROR: %s" % msg)


def run(cmd, cwd=None, env=None, what=None):
    """Run a command, streaming its output; stop the pipeline if it fails."""
    result = subprocess.run(cmd, cwd=cwd, env=env)
    if result.returncode != 0:
        fail("%s failed (exit code %d)." % (what or cmd[0], result.returncode))


def applio_env():
    env = dict(os.environ)
    env["APPLIO_LOGS_DIR"] = RUNS_DIR                               # work files stay in training/runs
    env["APPLIO_CONFIG_DIR"] = os.path.join(APPLIO_DIR, ".config")  # leave ~/.config alone
    return env


def applio(command, *options):
    """Run one Applio CLI command inside its own environment."""
    run([VENV_PYTHON, "core.py", command, *[str(o) for o in options]],
        cwd=APPLIO_DIR, env=applio_env(), what="Applio '%s'" % command)


def load_env():
    """Read KEY=VALUE lines from the .env files; real environment variables win."""
    values = {}
    for path in ENV_FILES:
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.replace("export ", "", 1).strip()
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                values[key] = value
    for key in ("HF_TOKEN", "HF_DATASET_REPO", "HF_MODEL_REPO"):
        if os.environ.get(key):
            values[key] = os.environ[key]
    return {k: v for k, v in values.items() if v}


def hub(args, action, *options):
    """Run one hub.py action in the trainer's environment; the token travels in the environment."""
    env = dict(os.environ, HF_TOKEN=args.env["HF_TOKEN"], HF_HUB_DISABLE_TELEMETRY="1")
    run([VENV_PYTHON, HUB_SCRIPT, action, *options], env=env, what="Hugging Face %s" % action)


def dataset_state(folder):
    if not os.path.isdir(folder):
        return {}
    return {n: (os.path.getsize(os.path.join(folder, n)), int(os.path.getmtime(os.path.join(folder, n))))
            for n in os.listdir(folder) if n.lower().endswith(AUDIO_EXTENSIONS)}


def files_in(folder, suffix):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.endswith(suffix))


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------
def stage_setup(args):
    if os.path.exists(SETUP_MARKER) and open(SETUP_MARKER).read().strip() == APPLIO_COMMIT:
        say("  already set up")
        return
    for tool in ("git", "uv"):
        if not shutil.which(tool):
            fail("'%s' is not installed. %s" % (tool, {
                "git": "Install it with: sudo apt install git",
                "uv": "Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"}[tool]))

    if not os.path.isdir(os.path.join(APPLIO_DIR, ".git")):
        os.makedirs(APPLIO_DIR, exist_ok=True)
        run(["git", "init", "-q"], cwd=APPLIO_DIR)
        run(["git", "remote", "add", "origin", APPLIO_REPO], cwd=APPLIO_DIR)
    say("  fetching the trainer (Applio %s)" % APPLIO_COMMIT[:8])
    run(["git", "fetch", "-q", "--depth", "1", "origin", APPLIO_COMMIT], cwd=APPLIO_DIR,
        what="Downloading the trainer")
    run(["git", "checkout", "-q", "--detach", "FETCH_HEAD"], cwd=APPLIO_DIR)

    torch_build = args.torch
    if torch_build == "auto":
        torch_build = "cu128" if shutil.which("nvidia-smi") else "cpu"
    if torch_build == "cpu":
        say("  WARNING: installing the CPU-only build of PyTorch (no NVIDIA driver found).")
    say("  creating the Python environment and installing packages (several GB)")
    env = dict(os.environ, UV_HTTP_TIMEOUT="300")
    run(["uv", "venv", "--python", "3.12", "--allow-existing", ".venv"], cwd=APPLIO_DIR, env=env,
        what="Creating the Python environment")
    run(["uv", "pip", "install", "--python", VENV_PYTHON, "-r", "requirements.txt",
         "--extra-index-url", TORCH_INDEX[torch_build], "--index-strategy", "unsafe-best-match"],
        cwd=APPLIO_DIR, env=env, what="Installing packages")

    say("  downloading the pitch and content models")
    applio("prerequisites", "--no-pretraineds-hifigan", "--models", "--no-exe")
    for needed in ("rvc/models/predictors/rmvpe.pt", "rvc/models/embedders/contentvec/pytorch_model.bin"):
        path = os.path.join(APPLIO_DIR, needed)
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            fail("Model download incomplete: %s is missing. Check the network and run again." % needed)
    with open(SETUP_MARKER, "w") as f:
        f.write(APPLIO_COMMIT + "\n")


def stage_download(args):
    before = dataset_state(args.dataset)
    hub(args, "download", args.env["HF_DATASET_REPO"], HUB_CACHE, args.dataset)
    if dataset_state(args.dataset) != before and files_in(os.path.join(args.run_dir, "sliced_audios"), ".wav"):
        say("  WARNING: the clips changed after '%s' was preprocessed. This run still uses the" % args.name)
        say("           old ones; add --fresh to retrain from the new dataset.")


def check_dataset(args):
    if not os.path.isdir(args.dataset):
        fail("Dataset folder not found: %s" % args.dataset)
    files = [f for f in sorted(os.listdir(args.dataset)) if f.lower().endswith(AUDIO_EXTENSIONS)]
    if not files:
        fail("No audio files (%s) in %s" % (" ".join(AUDIO_EXTENSIONS), args.dataset))
    seconds, unknown = 0.0, 0
    for name in files:
        try:
            with wave.open(os.path.join(args.dataset, name), "rb") as w:
                seconds += w.getnframes() / float(w.getframerate())
        except (wave.Error, EOFError):
            unknown += 1            # not a plain PCM .wav; the trainer can still read it
    note = " (+%d files of unknown length)" % unknown if unknown else ""
    say("  dataset: %d files, %.1f minutes%s" % (len(files), seconds / 60, note))
    if not unknown and seconds < MIN_MINUTES * 60:
        say("  WARNING: under %d minutes of audio. The voice will resemble him less;" % MIN_MINUTES)
        say("           20-30 minutes of clean speech is the target.")


def stage_preprocess(args):
    sliced = os.path.join(args.run_dir, "sliced_audios")
    if files_in(sliced, ".wav"):
        say("  already done (%d segments); use --fresh after changing the dataset" % len(files_in(sliced, ".wav")))
        return
    check_dataset(args)
    applio("preprocess", "--model-name", args.name, "--dataset-path", args.dataset,
           "--sample-rate", args.sample_rate, "--cpu-cores", args.cpu_cores,
           "--cut-preprocess", "Automatic", "--chunk-len", "3.0", "--overlap-len", "0.3",
           "--normalization-mode", "post")
    count = len(files_in(sliced, ".wav"))
    if count == 0:
        fail("Preprocessing produced no segments. See the messages above.")
    say("  %d segments written" % count)


def stage_extract(args):
    filelist = os.path.join(args.run_dir, "filelist.txt")
    if os.path.isfile(filelist) and os.path.getsize(filelist) > 0:
        say("  already done")
        return
    if not files_in(os.path.join(args.run_dir, "sliced_audios"), ".wav"):
        fail("Nothing to extract from. Run the 'preprocess' stage first.")
    applio("extract", "--model-name", args.name, "--f0-method", "rmvpe",
           "--cpu-cores", args.cpu_cores, "--gpu", args.gpu, "--sample-rate", args.sample_rate,
           "--embedder-model", "contentvec")
    if not os.path.isfile(filelist) or os.path.getsize(filelist) == 0:
        fail("Feature extraction did not finish. See the messages above.")
    with open(filelist) as f:
        say("  features ready for %d training items" % sum(1 for _ in f))


def weights(args):
    """Exported voice models in the run folder as [(epoch, path)], oldest first."""
    found = []
    for name in files_in(args.run_dir, ".pth"):
        m = re.fullmatch(re.escape(args.name) + r"_(\d+)e_\d+s\.pth", name)
        if m:
            found.append((int(m.group(1)), os.path.join(args.run_dir, name)))
    return sorted(found)


def stage_train(args):
    if not os.path.isfile(os.path.join(args.run_dir, "filelist.txt")):
        fail("No extracted features. Run the 'extract' stage first.")
    done = weights(args)
    if done and done[-1][0] >= args.epochs:
        say("  already trained to epoch %d; raise --epochs to continue" % done[-1][0])
        return
    if args.gpu == "-":
        say("  WARNING: no GPU in use. Training on the CPU takes days, not hours.")
    if files_in(args.run_dir, ".pth"):
        say("  resuming from the latest checkpoint")
    applio("train", "--model-name", args.name, "--vocoder", "HiFi-GAN",
           "--sample-rate", args.sample_rate, "--total-epoch", args.epochs,
           "--batch-size", args.batch_size, "--save-every-epoch", args.save_every,
           "--save-only-latest", "--gpu", args.gpu,   # keeping a model per save is the default;
           "--pretrained", "--index-algorithm", "Auto")  # passing --save-every-weights turns it off
    done = weights(args)
    if not done or done[-1][0] < args.epochs:
        fail("Training stopped before epoch %d. See the messages above; run the same "
             "command again to resume from the last checkpoint." % args.epochs)
    say("  trained to epoch %d" % done[-1][0])


def stage_index(args):
    index = os.path.join(args.run_dir, args.name + ".index")
    if not os.path.isfile(index):
        if not os.path.isdir(os.path.join(args.run_dir, "extracted")):
            fail("No extracted features. Run the 'extract' stage first.")
        applio("index", "--model-name", args.name, "--index-algorithm", "Auto")
    if not os.path.isfile(index) or os.path.getsize(index) == 0:
        fail("The index file was not created. See the messages above.")
    say("  index ready")


def stage_export(args):
    done = weights(args)
    index = os.path.join(args.run_dir, args.name + ".index")
    if not done:
        fail("No trained model found in %s. Run the 'train' stage first." % args.run_dir)
    if not os.path.isfile(index):
        fail("No index file found. Run the 'index' stage first.")
    epoch, model = done[-1]
    out = os.path.join(OUTPUT_DIR, args.name)
    os.makedirs(out, exist_ok=True)
    shutil.copy2(model, os.path.join(out, args.name + ".pth"))
    shutil.copy2(index, os.path.join(out, args.name + ".index"))
    say("  model (epoch %d): %s" % (epoch, os.path.join(out, args.name + ".pth")))
    say("  index           : %s" % os.path.join(out, args.name + ".index"))
    if len(done) > 1:
        say("  earlier epochs  : %s" % ", ".join(str(e) for e, _ in done[:-1]))
        say("                    (in %s, if the last one sounds overtrained)" % args.run_dir)


def stage_upload(args):
    done = weights(args)
    out = os.path.join(OUTPUT_DIR, args.name)
    for suffix in (".pth", ".index"):
        if not os.path.isfile(os.path.join(out, args.name + suffix)):
            fail("%s%s is missing from %s. Run the 'export' stage first." % (args.name, suffix, out))
    message = "Upload %s" % args.name + (" (epoch %d)" % done[-1][0] if done else "")
    hub(args, "upload", args.env["HF_MODEL_REPO"], out, message)


def detect_gpu():
    """'0' when PyTorch in the trainer's environment sees a CUDA GPU, else '-'."""
    out = subprocess.run([VENV_PYTHON, "-c", "import torch; print(int(torch.cuda.is_available()))"],
                         capture_output=True, text=True)
    return "0" if out.stdout.strip() == "1" else "-"


def main():
    ap = argparse.ArgumentParser(description="Train an RVC v2 voice model from training/datasets.")
    ap.add_argument("stages", nargs="*", metavar="stage",
                    help="stages to run, from: %s (default: all)" % " ".join(STAGES))
    ap.add_argument("--name", default="voice", help="model name (default: voice)")
    ap.add_argument("--dataset", default=os.path.join(HERE, "datasets"), help="folder with the voice clips")
    ap.add_argument("--sample-rate", type=int, default=40000, choices=[32000, 40000, 48000])
    ap.add_argument("--epochs", type=int, default=300, help="total training epochs (default: 300)")
    ap.add_argument("--batch-size", type=int, default=8, help="lower to 4 if the GPU runs out of memory")
    ap.add_argument("--save-every", type=int, default=25, help="save a usable model every N epochs")
    ap.add_argument("--gpu", default="auto", help="GPU id such as 0, or - for CPU (default: auto)")
    ap.add_argument("--cpu-cores", type=int, default=min(os.cpu_count() or 1, 32))
    ap.add_argument("--torch", default="auto", choices=["auto", "cu128", "cpu"],
                    help="PyTorch build installed by setup (default: cu128 when nvidia-smi exists)")
    ap.add_argument("--skip", nargs="+", default=[], metavar="stage", help="stages to leave out")
    ap.add_argument("--fresh", action="store_true",
                    help="delete this model's previous run (training/runs/<name>) and start over")
    args = ap.parse_args()

    unknown = [s for s in args.stages + args.skip if s not in STAGES]
    if unknown:
        ap.error("unknown stage: %s (choose from: %s)" % (" ".join(unknown), " ".join(STAGES)))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        ap.error("--name may only contain letters, digits, '-' and '_'")
    if not 1 <= args.save_every <= 100:
        ap.error("--save-every must be between 1 and 100")
    if not 1 <= args.batch_size <= 50:
        ap.error("--batch-size must be between 1 and 50")
    if args.epochs < 1:
        ap.error("--epochs must be at least 1")
    args.save_every = min(args.save_every, args.epochs)
    args.dataset = os.path.abspath(args.dataset)
    args.run_dir = os.path.join(RUNS_DIR, args.name)
    todo = [s for s in STAGES if (not args.stages or s in args.stages) and s not in args.skip]

    # Hugging Face stages: skipped when their repo is not configured, unless asked for by name.
    args.env = load_env()
    for stage, setting in HUB_SETTING.items():
        if stage in todo and setting not in args.env:
            if stage in args.stages:
                fail("%s is not set. Add it to %s (see .env.example)." % (setting, ENV_FILES[-1]))
            say("Note: %s is not set, so the '%s' stage is skipped." % (setting, stage))
            todo.remove(stage)
    if any(stage in todo for stage in HUB_SETTING) and "HF_TOKEN" not in args.env:
        fail("HF_TOKEN is not set. Add it to %s (see .env.example)." % ENV_FILES[-1])
    if not todo:
        fail("Nothing to do: every requested stage is skipped.")

    if args.fresh and os.path.isdir(args.run_dir):
        say("Removing the previous run: %s" % args.run_dir)
        shutil.rmtree(args.run_dir)

    functions = {"setup": stage_setup, "download": stage_download, "preprocess": stage_preprocess,
                 "extract": stage_extract, "train": stage_train, "index": stage_index,
                 "export": stage_export, "upload": stage_upload}
    upload_checked = "upload" not in todo
    for stage in todo:
        if stage != "setup":
            if not os.path.exists(SETUP_MARKER):
                fail("The trainer is not installed yet. Run the 'setup' stage first.")
            if not upload_checked:      # find token or permission problems now, not after training
                say("\nChecking the private model repo %s" % args.env["HF_MODEL_REPO"])
                hub(args, "prepare", args.env["HF_MODEL_REPO"])
                upload_checked = True
        say("\n[%d/%d] %s" % (todo.index(stage) + 1, len(todo), stage))
        if args.gpu == "auto" and stage in ("extract", "train"):
            args.gpu = detect_gpu()
        functions[stage](args)
    say("\nDone.")


if __name__ == "__main__":
    main()
