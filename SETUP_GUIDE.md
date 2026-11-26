# VoiceGit setup — Roman Hindi / Hinglish

VoiceGit scripts ko chhote segments mein generate aur stitch karta hai. Speech model Resemble AI ka Chatterbox Multilingual hai. Pehli baar dependencies aur model assets download karne ke liye internet chahiye. Apni voice ya permission wali recording use karein.

## 1. Python 3.11 environment

Project folder mein terminal kholein.

Windows:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 2. Matching dependencies

NVIDIA CUDA 12.4 on Windows/Linux:

```bash
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

CPU on Windows/Linux:

```bash
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Apple Silicon:

```bash
python -m pip install -r requirements.txt
```

Driver aur hardware matching ke liye [official PyTorch instructions](https://pytorch.org/get-started/previous-versions/) dekhein. MPS detect hona generation ki guarantee nahi hai. Initialization fail hone par app CPU try karta hai; generation errors phir bhi aa sakte hain.

WAV se start karein. MP3/M4A ke liye FFmpeg ki zaroorat ho sakti hai. Common installers: macOS `brew install ffmpeg`; Windows `winget install Gyan.FFmpeg`.

## 3. Start aur use

```bash
python app.py
```

Browser mein `http://127.0.0.1:7860` kholein. Port busy ho to doosri copy band karein, ya launch block ka `server_port` badlein. First model initialization required assets download karega; download/generation ka time hardware aur connection par depend karta hai.

1. Quiet reference recording upload karein. 6–10 seconds ek starting suggestion hai; natural delivery ke hisaab se test karein.
2. Segment text edit karein. Hindi Devanagari aur numbers ko words mein likhkar pronunciation check karein.
3. Mood aur numerical emotion/CFG settings choose karein. Delivery note sirf planning note hai, model instruction nahi.
4. Ek segment ya changed/missing segments generate karein, phir stitch karein. Synthesis inputs badalne par old take reuse nahi honi chahiye.
5. Final WAV download karein. Time ranges duration comparison hain, automatic video alignment nahi.

## 4. Saved audio aur cached offline mode

Recordings aur outputs `outputs/` mein rehte hain. UI reset se disk files delete nahi hote. Unwanted files app band karke manually remove karein. `outputs/` aur audio/model formats `.gitignore` mein hain.

Ek successful generation ke baad, agar saare assets cache mein hain:

```bash
# macOS / Linux
HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 python app.py
```

Windows PowerShell:

```powershell
$env:HF_HUB_OFFLINE="1"
$env:HF_HUB_DISABLE_TELEMETRY="1"
python app.py
```

Cache incomplete hua to error aayega. [Hugging Face docs](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline) mein variable ka exact scope diya hai.

## 5. Lightweight tests

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

Yeh audio math, timings aur stale-take detection test karte hain. Real speech quality aur full hardware setup alag se test karein.
