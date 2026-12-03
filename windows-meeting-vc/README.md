# Use the trained voice model in Windows meetings

This folder helps stage this project's exported RVC model and connect it to a
Windows meeting app. It does not install third-party software or audio drivers.

## 1. Download the exported model

After training finishes, its upload stage sends both files to the Hugging Face
model repo configured by `HF_MODEL_REPO` in `training/.env`:

- `voice.pth`
- `voice.index`

On the Windows PC, set `HF_MODEL_REPO` and (for a private repo) `HF_TOKEN` in
the environment, or configure them in `training/.env`. The token needs read
access to the model repo. Then run from PowerShell at the repository root:

```powershell
.\windows-meeting-vc\Prepare-VoiceModel.ps1
```

The script downloads both files from the repo's `main` branch into
`windows-meeting-vc\model-files\`. Alternatively, specify a repo directly:

```powershell
.\windows-meeting-vc\Prepare-VoiceModel.ps1 -ModelRepository "your-username/your-model"
```

For a local copy of the exported files instead, pass its folder explicitly:

```powershell
.\windows-meeting-vc\Prepare-VoiceModel.ps1 -SourceDirectory "C:\Users\me\Downloads\voice"
```

An occupied destination is left untouched unless `-Force` is specified. The
script prints SHA-256 hashes for the staged files. The staging folder is
git-ignored.

## 2. Install a Windows RVC client

Use the official [w-okada VCClient model repository](https://huggingface.co/wok000/vcclient000/tree/main)
and [RVC setup guide](https://github.com/w-okada/voice-changer/blob/master/tutorials/tutorial_rvc_en_latest.md).
Download a Windows build that explicitly supports **RVC** and matches your
hardware:

- NVIDIA GPU: choose the Windows CUDA RVC build.
- AMD/Intel GPU: choose a Windows ONNX/DirectML RVC build if one is available
  for your client version.
- Do not choose a `std_win` / Beatrice-only build for this RVC model. Editions
  and supported models vary by version; check the current upstream edition
  table before downloading.

Extract the client to a simple path such as `C:\VCClient` (avoid non-ASCII
characters in the path), then run its `start_http.bat`. Open the local URL it
prints in a browser if the client does not open one itself. Keep this local
service private; do not expose it to the internet.

## 3. Import the model in VCClient

1. Open the model-slot editor and choose **Upload**.
2. Select the RVC model type and upload `voice.pth`. Upload `voice.index` too
   if the client presents a separate index-file field.
3. Save the slot, select it, and press **Start**.
4. Begin with pitch/tune at `0`. If the client exposes an index-rate control,
   start around `0.5` and adjust by listening; the index is optional but can
   improve similarity.

If a client build offers different import fields, follow that build's bundled
instructions rather than moving files into undocumented client folders.

## 4. Route converted audio to the meeting

The client needs a virtual audio cable so its output appears as a microphone
input to Teams, Zoom, Meet, or another meeting app. Install a cable only from
its official vendor, such as [VB-Audio Cable](https://vb-audio.com/Cable/),
following its driver-install instructions; a driver installation may require
administrator approval and a restart.

For VB-Audio Cable, use this routing:

| App/device | Select |
| --- | --- |
| VCClient input | Your physical microphone |
| VCClient output | `CABLE Input (VB-Audio Virtual Cable)` |
| Meeting app microphone | `CABLE Output (VB-Audio Virtual Cable)` |
| Meeting app speakers | Your headphones/headset |

Use headphones to prevent speaker audio from feeding back into the microphone.
In Windows and the meeting app, allow microphone access and select the cable
as the meeting microphone. Do not select the cable as both VCClient input and
output.

Test in the meeting app's microphone preview before joining a call. Start with
the client at a moderate chunk/buffer setting; increase the chunk size if
audio stutters, then check whether the extra delay is acceptable. Stop
conversion or select your normal microphone whenever you want to stop sending
the converted voice.

Use the model only with recordings and voices you have permission to use.
