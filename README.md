# GARUD AI-1.0

<p align="center">
	<img src="https://raw.githubusercontent.com/TUZHAR-404/Garud-AI-1.0/main/assets/garud-ai-robot.svg" alt="Garud AI robotic interface with rotating neural rings and a 3D cube" width="100%">
</p>

<!--
	<title id="title">Garud AI robotic interface</title>
	<desc id="desc">A copper and cyan robot head with rotating neural network rings and a 3D cube.</desc>
	<defs>
		<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#101a22"/><stop offset="1" stop-color="#202f35"/></linearGradient>
		<linearGradient id="shell" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#f5ad58"/><stop offset="0.48" stop-color="#bc6837"/><stop offset="1" stop-color="#713a2d"/></linearGradient>
		<linearGradient id="side" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#5a302c"/><stop offset="1" stop-color="#9a5133"/></linearGradient>
		<linearGradient id="glass" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#183945"/><stop offset="1" stop-color="#07151c"/></linearGradient>
		<filter id="glow"><feGaussianBlur stdDeviation="8" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
		<pattern id="grid" width="48" height="48" patternUnits="userSpaceOnUse"><path d="M48 0H0V48" fill="none" stroke="#6ad4d4" stroke-opacity=".1"/></pattern>
	</defs>
	<rect width="1200" height="560" fill="url(#bg)"/><rect width="1200" height="560" fill="url(#grid)"/>
	<path d="M0 430H1200M0 470H1200M160 0V560M1040 0V560" stroke="#6ad4d4" stroke-opacity=".12"/>
	<g transform="translate(600 274)" fill="none" stroke="#79dada" stroke-width="3" opacity=".7">
		<ellipse rx="294" ry="92"><animateTransform attributeName="transform" type="rotate" from="-18 0 0" to="342 0 0" dur="12s" repeatCount="indefinite"/></ellipse>
		<ellipse rx="294" ry="92"><animateTransform attributeName="transform" type="rotate" from="72 0 0" to="432 0 0" dur="16s" repeatCount="indefinite"/></ellipse>
		<path d="M-188-30L-238-72M-238-72L-282-38M188 30L238 72M238 72L282 38" stroke-width="2"/>
		<g fill="#79dada" stroke="none"><circle cx="-238" cy="-72" r="6"><animate attributeName="opacity" values=".3;1;.3" dur="2s" repeatCount="indefinite"/></circle><circle cx="238" cy="72" r="6"><animate attributeName="opacity" values="1;.3;1" dur="2s" repeatCount="indefinite"/></circle></g>
	</g>
	<g transform="translate(1010 285)" fill="none" stroke="#f5ad58" stroke-width="4" opacity=".88">
		<path d="M-58-42L0-72L58-42L58 28L0 62L-58 28Z"/><path d="M-58-42L0-10L58-42M0-10V62" stroke="#79dada"/><path d="M-58 28L0 62L58 28" stroke-opacity=".45"/>
		<animateTransform attributeName="transform" type="rotate" from="0 1010 285" to="360 1010 285" dur="18s" repeatCount="indefinite"/>
	</g>
	<g opacity=".8" font-family="monospace" fill="#79dada" font-size="16"><text x="64" y="72">GARUD // LOCAL INFERENCE NODE</text><text x="64" y="101" fill="#f5ad58">STATUS: ONLINE</text><text x="910" y="72">QWEN 2.5 / 1.5B</text><text x="910" y="101">DEVICE: AUTO</text></g>
	<g transform="translate(600 274)">
		<path d="M-218 148L-168-170L-96-224L96-224L168-170L218 148Z" fill="url(#side)" stroke="#f5ad58" stroke-width="5"/><path d="M-168-170L-96-224L96-224L168-170L128 148L-128 148Z" fill="url(#shell)" stroke="#ffd080" stroke-width="5"/><path d="M-124-94L-82-157H82L124-94L105 76H-105Z" fill="url(#glass)" stroke="#79dada" stroke-width="6"/><path d="M-62-148L-38-181H72L94-148" fill="none" stroke="#ffe0a3" stroke-width="7" opacity=".8"/><path d="M-103 78H103L77 128H-77Z" fill="#472b2b" stroke="#f5ad58" stroke-width="4"/><path d="M-52 101H52" stroke="#79dada" stroke-width="8" stroke-linecap="round" filter="url(#glow)"/><circle cx="-55" cy="-18" r="22" fill="#79dada" filter="url(#glow)"/><circle cx="55" cy="-18" r="22" fill="#79dada" filter="url(#glow)"/><path d="M-80 57Q0 92 80 57" fill="none" stroke="#79dada" stroke-width="5"/><path d="M-218 18L-269 48M218 18L269 48" stroke="#f5ad58" stroke-width="9" stroke-linecap="round"/><circle cx="-278" cy="54" r="14" fill="#79dada"/><circle cx="278" cy="54" r="14" fill="#79dada"/>
	</g>
	<g font-family="monospace" font-size="15" fill="#f5ad58"><text x="66" y="505">[ TERMINAL CHAT / PYTHON / TRANSFORMERS ]</text><text x="930" y="505">v1.0.0</text></g>
</svg>
-->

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
├── assets/garud-ai-robot.svg       # Animated robot header artwork
└── garud_ai_1.0_project_plan.pdf   # Milestone plan
```

## Guardrails

This is an early milestone: standard weights only, no hosted inference endpoint, no FastAPI server, no Streamlit app, and no 4-bit QLoRA loading yet. Keep expectations proportional to a 1.5B parameter local model.

<p align="center"><sub>Built for curious terminals. Runs where you work.</sub></p>
