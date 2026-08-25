# Garud AI-1.0

A first local milestone for the Garud AI project: a terminal chat client using `Qwen/Qwen2.5-1.5B-Instruct` directly through Transformers.

## Setup

Use Python 3.10 or newer and install the Microsoft Visual C++ Redistributable x64 if PyTorch reports a `c10.dll` or `WinError 126` load error. Then create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

The first run downloads the model from Hugging Face and stores it in the local Hugging Face cache. Later runs reuse that local copy. No API key, FastAPI server, Streamlit app, or hosted inference endpoint is used.

## Run

```powershell
py garud_ai.py
```

Useful options:

```powershell
py garud_ai.py --max-new-tokens 256 --temperature 0.5
py garud_ai.py --model path\to\a\local\model
```

Commands inside the chat:

- `/reset` clears conversation history.
- `/help` shows commands.
- `/exit` or `/quit` closes the program.

## Hardware note

The script uses CUDA automatically when available and CPU otherwise. This first milestone loads the standard model weights. 4-bit QLoRA loading belongs to the later fine-tuning milestone and is intentionally not included yet.
