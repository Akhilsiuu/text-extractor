# Math Notes

Scan handwritten math notes, convert them to LaTeX, edit the equations with a live preview, and export a clean PDF.

## Stack

- Backend: Python Flask
- Frontend: React (Vite)
- Local page OCR: Qwen3-VL-2B running on this PC through llama.cpp (no API key)
- Local formula fallback: [Pix2Text](https://github.com/breezedeus/Pix2Text)
- Preview: KaTeX
- PDF: server-side render of the edited LaTeX

The default scanner uses the same kind of setup as a cloud vision model: the photo and a transcription prompt go to a local vision-language model, which writes the LaTeX. Nothing is sent to Gemini, OpenAI, or any other API.

## Requirements

- Python 3.10+
- Node.js 18+
- About 4 GB of free disk space for the local vision model
- An NVIDIA GPU is recommended. This app uses the GTX 1650 when one is present.
- Network access on the first setup so the model files can download

## Setup

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r backend\requirements.txt
python backend\setup_local_vlm.py
cd frontend
npm install
npm run build
cd ..
```

On macOS or Linux, activate the virtualenv with `source .venv/bin/activate` and use `/` in paths. The setup script currently downloads the Windows llama.cpp runtime.

`setup_local_vlm.py` stores the runtime and weights in the `models` folder. That folder is gitignored.

The setup script picks the model size from your GPU's memory: Qwen3-VL-8B (8-bit, 8.7 GB) with 8 GB or more, 4B with 4 GB or more, otherwise 2B. To choose yourself, pass `--model 2b`, `--model 4b`, `--model 8b` or `--model 8b-q4`. On an 8 GB GPU the 8-bit 8B model does not fit completely, so llama.cpp keeps part of it on the CPU: it reads best but is slower. `--model 8b-q4` (5 GB) fits fully on 8 GB and is faster, with slightly lower accuracy. RTX 50-series GPUs get the CUDA 13 build of llama.cpp, which needs NVIDIA driver 580 or newer.

## Run

```powershell
.\.venv\Scripts\activate
python backend\app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). If that port is already taken, set `PORT` first, for example `$env:PORT = "5055"`.

The first conversion starts the local Qwen3-VL model. Later scans reuse that process.

## Use a stronger PC on your network

If another computer has a better GPU, it can run the model while you use the app here. Nothing leaves your own machines.

On the computer with the GPU (after copying the project and running the setup steps above):

```powershell
.\.venv\Scripts\activate
python backend\serve_vlm.py
```

It prints the lines to use on this computer, something like:

```powershell
$env:MATH_OCR_VLM_URL = "http://192.168.1.20:8765"
$env:MATH_OCR_VLM_KEY = "<the printed key>"
python backend\app.py
```

The key is created on the first run and kept in `models\vlm-server-key.txt` on the GPU computer. Windows may ask to allow `llama-server` through the firewall on the GPU computer; allow it on private networks only. If the two computers are not on the same network, install Tailscale on both and use the GPU computer's Tailscale address.

## Use

1. Upload a photo of handwritten math, use the camera, or try the sample note (`samples/handwritten-math.png`).
2. Convert the image to LaTeX.
3. Edit the LaTeX; the KaTeX preview updates as you type.
4. Export a PDF of the edited equations.

Uploads are limited to 8 MB and must be PNG, JPEG, WEBP, or GIF.

If Qwen3-VL cannot read a page, the app falls back to Pix2Text. You can also choose Pix2Text directly in the engine list.

## Limits

- The local Qwen3-VL model reads full handwritten pages on this PC. It can still confuse similar symbols such as λ and ω, so check the preview and edit the LaTeX before exporting.
- Small single-equation images are read with local formula OCR when that result is clearer.
- PDF export uses Matplotlib mathtext, which covers common school and undergraduate notation. Exotic TeX packages may render as source text in the PDF even if KaTeX can preview them.
- Camera capture needs browser permission and HTTPS or localhost.
