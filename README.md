# Image Upscaler

A local browser app for upscaling one picture at a time — on your own NVIDIA GPU (free, private) or on fal.ai
(cloud). Upload a picture, pick the size and model, upscale, compare before/after with a slider or side by side,
and download.

While a local upscale runs, the page shows its progress tile by tile with an estimate of the time left, and
**Cancel** stops it after the current tile. Colour profiles embedded in the picture (Display P3 from a phone,
Adobe RGB from a camera) are carried into the result, so colours don't shift.

## Run it

```bash
git clone https://github.com/gtm12357/image-upscaler.git && cd image-upscaler
uv run image-upscaler            # opens http://127.0.0.1:8765 in your browser (the Windows one under WSL)
uv run image-upscaler --no-fal   # local GPU only; doesn't touch 1Password
```

It listens on this machine only (127.0.0.1) and answers only requests addressed to it.

## First-time setup

```bash
uv sync                                  # Python 3.12 + dependencies, incl. PyTorch for CUDA 12.8
uv run image-upscaler --fetch-models     # downloads the local models (~450 MB), checksum-verified
```

Models are stored in `~/.local/share/image-upscaler/models` (override with `IMAGE_UPSCALER_MODELS`), never in
the repo.

**fal (optional).** The fal key is read from 1Password (the `op` CLI) at start-up and kept only in memory. By
default it is `op://Private/FAL_KEY/credential`: an **API Credential** item **FAL_KEY** in your **Private**
vault, holding a key from your own fal account. Keep it elsewhere with
`IMAGE_UPSCALER_OP_REF="op://Vault/Item/field"`. Without a key the fal engine is simply off.

**Requirements:** Python 3.12 via [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU with a CUDA 12.8 driver
for the local engine (it falls back to the CPU, very slowly). Tested on Linux under WSL 2.

## Engines and models

| Engine | Model | Best for | Licence |
| --- | --- | --- | --- |
| This PC | **Photo — faithful (4xNomos2_hq_drct-l, DRCT-L)** — default | Clean originals (camera files): sharpest detail, faces, small text | CC BY 4.0, Philip Hofmann |
| This PC | **Photo — compressed / web (4xRealWebPhoto_v4_dat2, DAT2)** | Phone/web JPEGs, soft or compressed copies; in our test it misread the fewest letters in small text | CC BY 4.0, Philip Hofmann |
| This PC | Real-ESRGAN x4plus | Fast general upscale; previews, artwork, graphics | BSD-3-Clause |
| fal.ai | Real-ESRGAN (x4plus, anime, x2plus) | No GPU needed; ~$0.004–0.008 per image | — |

These are *faithful* upscalers: they add resolution without inventing content. Diffusion upscalers (SeedVR2,
SUPIR) look more dramatic but are known to change small text and alter faces, so they are not used here.

**Small text:** text that is readable in the original comes out clean. Text only a few pixels tall in the
original cannot be recovered by any model — it may come out crisp but with wrong letters. Always check names,
dates and numbers in the result before printing.

## Sizing

- **Scale factor** — 2x–8x on this PC (past 4x the model runs a second pass), 2x–4x on fal.
- **Target width / height** — exact pixels; the model upscales past the target and the result is resized down.
- **Print size + DPI** — e.g. 12×16 in at 300 DPI; fits inside the print without cropping and stamps the DPI.

## Save formats

- **PNG** — lossless, keeps transparency; archiving, editing, text and graphics.
- **JPEG** — much smaller, near-identical for photos; sharing and most print labs.
- **WebP** — smaller than JPEG, keeps transparency; websites.
- **SVG** — traces the upscaled picture into vector shapes (vtracer, MIT/Apache-2.0) with a *Logo*,
  *Illustration* or *Detailed* preset; for logos, line art, mascots and diagrams, not photos. Served with a
  script-blocking Content-Security-Policy.

Every dropdown in the page shows a one-line "good for" hint for the current choice.

## Tests

```bash
uv run pytest -q
```

Includes negative controls (refused uploads, off-host fal URLs, checksum mismatches, foreign Host headers, a
cross-site Cancel, a stale Cancel) and, when the model is downloaded, one test that runs Real-ESRGAN on the GPU.

## Windows Desktop shortcut

`scripts/make-windows-shortcut.ps1` puts an **Image Upscaler** shortcut on the Windows Desktop. Clicking it
starts the app in WSL (in a minimised window) and opens it in your browser; click the drop zone to browse
Windows folders for a picture. Clicking it again while the app runs just reopens the page; close the minimised
window to stop the app. Run it once from PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\make-windows-shortcut.ps1   # add -AppArgs "" once fal is set up
```

It finds the project from the script's own location and `uv` in your WSL distribution; pass `-Distro`,
`-Project` or `-Uv` to override.

## Licence

The code is [MIT](LICENSE). The model weights are downloaded from their authors and keep their own licences (see
the table above).
