#!/usr/bin/env python3
"""
hub.py - Hugging Face Hub transfers for train.py.

train.py runs this inside the trainer's Python environment (which already has
huggingface_hub); it is not meant to be started by hand. The access token is
read from the HF_TOKEN environment variable and is never printed.

    hub.py download <dataset-repo> <cache-dir> <dataset-dir>
    hub.py prepare  <model-repo>
    hub.py upload   <model-repo> <folder> <commit message>
"""
import os
import shutil
import sys

AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg")


def fail(msg):
    sys.exit("ERROR: %s" % msg)


def download(repo, cache_dir, dest):
    """Fetch every audio file of a dataset repo and place it, flat, in dest."""
    from huggingface_hub import HfApi, snapshot_download

    patterns = ["*" + e for e in AUDIO_EXTENSIONS] + ["*" + e.upper() for e in AUDIO_EXTENSIONS]
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=cache_dir, allow_patterns=patterns)

    found = []
    for root, dirs, names in os.walk(cache_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]          # skip the hub's bookkeeping
        for name in names:
            if name.lower().endswith(AUDIO_EXTENSIONS):
                found.append(os.path.join(root, name))
    if not found:
        listing = HfApi().list_repo_files(repo, repo_type="dataset")
        shown = ", ".join(listing[:8]) + (" ..." if len(listing) > 8 else "")
        fail("No audio files (%s) in dataset %s. It contains: %s\n"
             "       Upload the clips as plain audio files, not as a Parquet dataset."
             % (" ".join(AUDIO_EXTENSIONS), repo, shown or "nothing"))

    # The trainer reads clips from one flat folder, so sub-folders become part of the name.
    os.makedirs(dest, exist_ok=True)
    changed = 0
    for src in sorted(found):
        flat = os.path.relpath(src, cache_dir).replace(os.sep, "__")
        target = os.path.join(dest, flat)
        if (os.path.isfile(target) and os.path.getsize(target) == os.path.getsize(src)
                and int(os.path.getmtime(target)) == int(os.path.getmtime(src))):
            continue
        shutil.copy2(src, target)
        changed += 1
    print("  %d audio files in %s, %d new or updated" % (len(found), repo, changed), flush=True)


def prepare(repo):
    """Make sure the model repo exists, is writable with this token, and is private."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="model").private:
        fail("Model repo %s is PUBLIC. Nothing was uploaded. Make it private in its settings "
             "on huggingface.co, or point HF_MODEL_REPO at a private repo." % repo)
    return api


def upload(repo, folder, message):
    api = prepare(repo)
    names = sorted(n for n in os.listdir(folder) if n.endswith((".pth", ".index")))
    if not names:
        fail("Nothing to upload in %s" % folder)
    api.upload_folder(repo_id=repo, repo_type="model", folder_path=folder,
                      allow_patterns=["*.pth", "*.index"], commit_message=message)
    print("  uploaded %s to https://huggingface.co/%s (private)" % (", ".join(names), repo), flush=True)


def main():
    actions = {"download": (download, 3), "prepare": (prepare, 1), "upload": (upload, 3)}
    if len(sys.argv) < 2 or sys.argv[1] not in actions or len(sys.argv) - 2 != actions[sys.argv[1]][1]:
        sys.exit(__doc__)
    if not os.environ.get("HF_TOKEN"):
        fail("HF_TOKEN is not set.")
    function = actions[sys.argv[1]][0]
    try:
        function(*sys.argv[2:])
    except SystemExit:
        raise
    except Exception as error:                      # network, auth, missing repo, no permission
        text = str(error).strip().splitlines()
        fail("%s: %s" % (type(error).__name__, text[0] if text else "no details"))


if __name__ == "__main__":
    main()
