# Microhard Computer Use

A reinforcement learning gym for Windows OS. Train a vision-language model to perform generalist desktop tasks — opening apps, filling forms, navigating settings, managing files — through trial and error guided by reward signals.

Built on top of [computer-use-mcp](https://github.com/slothitude/computer-use-mcp) as the control layer.

## Architecture

Everything runs on a single machine (Lappy — RTX 3060 6GB):

```
┌─────────────────────────────────────────────┐
│  Host                                       │
│  ┌───────────────────────────────────────┐  │
│  │  Training Loop                         │  │
│  │  Qwen2.5-VL-3B 4-bit + LoRA (GRPO)   │  │
│  └──────────────┬────────────────────────┘  │
│  ┌──────────────▼────────────────────────┐  │
│  │  WindowsGymEnv (gymnasium.Env)         │  │
│  │  VM overlay snapshots, MCP bridge      │  │
│  └──────────────┬────────────────────────┘  │
│                 │ HTTP                         │
│  ┌──────────────▼────────────────────────┐  │
│  │  QEMU/KVM Windows 11 VM                │  │
│  │  computer-use-mcp server               │  │
│  └───────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
```

## Key Decisions

- **Model**: Qwen2.5-VL-3B in 4-bit quantization (fits 6GB VRAM)
- **Training**: GRPO via Unsloth (no critic network — half the memory of PPO)
- **Observation**: 224x224 screenshots during training, full-res for evaluation
- **VM Reset**: QEMU copy-on-write overlays (~5 second reset, no snapshot revert)
- **Reward**: Composable evaluator pipeline with dense shaping

## Quick Start

```bash
# Install (on Lappy)
pip install unsloth
pip install torch --index-url https://download.pytorch.org/whl/cu126

# Clone
git clone https://github.com/slothitude/microhard-computer-use.git
cd microhard-computer-use

# Phase 0: VRAM proof-of-concept
python scripts/test_vram.py

# Phase 1: Gym skeleton
python -m gym_env.windows_gym --task open_notepad

# Phase 2: Training
python scripts/train_grpo.py --task click_start --episodes 100
```

## Project Structure

```
microhard-computer-use/
├── ideas.md          # Original brainstorm and research
├── plan.md           # Implementation plan
├── todo.md           # Task checklist
├── gym_env/          # Gymnasium environment
│   ├── windows_gym.py       # WindowsGymEnv class
│   ├── vm_manager.py         # QEMU overlay snapshot manager
│   └── evaluators.py         # Reward evaluator pipeline
├── tasks/             # Task definitions (WAA-format YAML)
├── scripts/           # Training and evaluation scripts
│   ├── test_vram.py          # Phase 0: VRAM proof-of-concept
│   ├── train_grpo.py         # GRPO training loop
│   └── evaluate.py           # Held-out evaluation
└── computer-use-mcp/ # Cloned MCP server (runs inside VM)
```

## Roadmap

| Phase | Goal |
|-------|------|
| 0 | VRAM proof-of-concept — model loads, single forward pass fits 6GB |
| 1 | Gym skeleton — WindowsGymEnv, VM overlay reset, 5 hello-world tasks |
| 2 | First training — GRPO loop, 100 episodes, agent learns basic tasks |
| 3 | Task library — 20+ tasks with dense reward shaping |
| 4 | Curriculum + eval — multi-step tasks, benchmark scoring |

## References

- [computer-use-mcp](https://github.com/slothitude/computer-use-mcp) — the control layer
- [Unsloth](https://github.com/unslothai/unsloth) — memory-efficient VLM training
- [WindowsAgentArena](https://github.com/microsoft/UIA) — benchmark alignment
- [PC-Agent-E](https://arxiv.org/abs/2502.11669) — human demonstration data approach
