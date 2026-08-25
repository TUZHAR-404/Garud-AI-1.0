# GARUD AI-1.0

<p align="center">
	<img src="assets/garud-ai-robot.svg" alt="Garud AI robotic interface" width="100%">
</p>

<p align="center"><strong>A local terminal copilot with a machine-room pulse.</strong><br>Qwen 2.5 · Transformers · CUDA when available · no API key</p>

<p align="center">
	<a href="https://github.com/TUZHAR-404/Garud-AI-1.0/blob/main/garud_ai.py">Source</a> ·
	<a href="https://github.com/TUZHAR-404/Garud-AI-1.0/blob/main/garud_ai_1.0_project_plan.pdf">Project plan</a> ·
	<a href="#console-controls">Console controls</a>
</p>

## Mission control

Garud AI is a deliberately small local chat client. It loads `Qwen/Qwen2.5-1.5B-Instruct` through Hugging Face Transformers, keeps the conversation in memory, and answers directly in your terminal.

```mermaid
flowchart LR
		A[You] --> B[Terminal console]
		B --> C[Chat template]
		C --> D[Qwen 2.5 1.5B]
		D --> E[Garud response]
		F{CUDA available?} -->|yes| D
		F -->|no| D
```

<details>
<summary><strong>System readout</strong></summary>

| Module | Current behavior |
| --- | --- |
| Inference | Standard model weights through Transformers |
| Runtime | CUDA automatically, CPU fallback |
| Memory | Full conversation held in the current process |
| Network | Only the first model download needs the network |
| Interface | Python terminal chat client |
| Roadmap | QLoRA fine-tuning is planned for a later milestone |

</details>

## Boot sequence

Python 3.10+ is recommended. On Windows, install the Microsoft Visual C++ Redistributable x64 if PyTorch reports `c10.dll` or `WinError 126`.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py garud_ai.py
```

The first launch downloads the model into the local Hugging Face cache. Later launches reuse it.

## Tune the output

```powershell
# Shorter, more focused replies
py garud_ai.py --max-new-tokens 256 --temperature 0.5

# Use a local model directory
py garud_ai.py --model path\to\a\local\model
```

## Console controls

<details open>
<summary><strong>Open the command panel</strong></summary>

| Command | Action |
| --- | --- |
| `/help` | Show available commands |
| `/reset` | Clear the current conversation |
| `/exit` or `/quit` | Close Garud AI |

</details>

## Repository map

```text
GARUD-AI/
├── garud_ai.py                     # Model loading, generation, and chat loop
├── requirements.txt                # Minimal runtime dependencies
├── assets/garud-ai-robot.svg       # Repository interface artwork
└── garud_ai_1.0_project_plan.pdf   # Milestone plan
```

## Guardrails

This is an early milestone: standard weights only, no hosted inference endpoint, no FastAPI server, no Streamlit app, and no 4-bit QLoRA loading yet. Keep expectations proportional to a 1.5B parameter local model.

<p align="center"><sub>Built for curious terminals. Runs where you work.</sub></p>
