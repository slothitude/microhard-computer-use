# Windows RL Gym — Implementation Plan

## Overview

Build a reinforcement learning gym for Windows OS that wraps the `computer-use-mcp` server into a Gymnasium-compatible environment. An RL agent (Qwen2.5-VL-3B, trained with GRPO via Unsloth) learns to perform generalist Windows tasks — opening apps, filling forms, navigating settings, managing files — through trial and error guided by reward signals.

**Hard constraint**: 6 GB VRAM budget for training on Lappy's RTX 3060 12GB.

**Everything runs on Lappy** (192.168.0.33):
- **Training**: Unsloth GRPO + Qwen2.5-VL-3B in 4-bit on the GPU
- **VM**: QEMU/KVM Windows 11 VM — the agent's playground
- **MCP server**: Runs inside the Windows VM, controlled over virtual network

---

## Architecture

Four layers, all on Lappy:

```
┌─────────────────────────────────────────────────────┐
│  Lappy (Host)                                       │
│                                                      │
│  ┌───────────────────────────────────────────────┐  │
│  │  Training Loop (Unsloth GRPO)                 │  │
│  │  Qwen2.5-VL-3B 4-bit + LoRA  ← GPU          │  │
│  │  Generates actions from screenshot obs        │  │
│  └──────────────┬────────────────────────────────┘  │
│                 │                                     │
│  ┌──────────────▼────────────────────────────────┐  │
│  │  WindowsGymEnv (gymnasium.Env)                │  │
│  │  reset() → VM overlay snapshot revert          │  │
│  │  step() → MCP tool call → screenshot capture   │  │
│  │  reward → evaluator pipeline                    │  │
│  └──────────────┬────────────────────────────────┘  │
│                 │ HTTP (virtual network)              │
│  ┌──────────────▼────────────────────────────────┐  │
│  │  QEMU/KVM Windows 11 VM                       │  │
│  │  computer-use-mcp server (port 8000)          │  │
│  │  70+ tools: screenshot, click, type, OCR,     │  │
│  │  UIA tree, window mgmt, template matching     │  │
│  └───────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

### Layer 1: Environment (WindowsGymEnv)
`gymnasium.Env` subclass. Manages VM lifecycle, captures observations (screenshots resized to 224x224), translates action dicts to MCP tool calls, returns scalar rewards.

### Layer 2: Control (computer-use-mcp)
The "hands" of the agent. Already built — 70+ tools for screenshots, clicks, typing, scrolling, OCR, UIA tree access, window management, template matching, macros, workflows. Runs inside the Windows VM.

### Layer 3: Agent API (Gymnasium interface)
Bridge between training loop and environment. `reset()` reverts VM snapshot. `step(action)` → MCP call → settle delay → screenshot → reward computation.

### Layer 4: Reward & Evaluation
Task-specific evaluators injected at reset(). Each returns `(reward, done, info)`. Composable — chain multiple evaluators for dense reward shaping.

---

## Why GRPO over PPO

PPO requires a separate value network (critic) — roughly 2x model memory. GRPO computes relative rewards within a group of sampled actions, eliminating the critic. Same on-policy signal at half the memory cost. This makes sub-8GB training viable.

---

## Observation Space

**Training**: 224x224 RGB screenshot. Raw 1920x1080 is 6.2M floats — catastrophic at 6GB. Resized images keep activation memory manageable.

```python
MAX_PIXELS = 224 * 224  # hard cap during training
```

**Evaluation**: Full-resolution screenshots with OCR for reward verification.

**Phase 3 upgrade**: Concatenate screenshot with truncated JSON accessibility tree (~512 tokens). Model gets semantic structure + visual context. Faster convergence.

---

## Action Space

Dictionary-based, hierarchical:

| Field | Space | Description |
|-------|-------|-------------|
| `type` | Discrete(6) | click, type, key, scroll, wait, drag |
| `x` | Box(0, 1920) | Click target X |
| `y` | Box(0, 1080) | Click target Y |
| `text` | Text(256) | Text to type |
| `key_combo` | Text(32) | Key combination |
| `scroll_amount` | Box(0, 20) | Scroll pixels |
| `scroll_dir` | Discrete(2) | up/down |
| `wait_sec` | Box(0, 5) | Wait duration |

---

## VM Management — Overlay Snapshots

Training throughput hinges on reset latency. Target: <5 seconds.

**Strategy**: Copy-on-write overlays instead of snapshot revert.

```bash
# Create base image (one-time)
qemu-img create -f qcow2 win11-base.qcow2 60G

# Create overlay from base (per episode)
qemu-img create -f qcow2 -b win11-base.qcow2 -F qcow2 win11-overlay.qcow2

# Launch VM with overlay — all writes go to overlay
qemu-system-x86_64 -drive file=win11-overlay.qcow2,if=virtio \
  -m 4096 -smp 2 -accel kvm \
  -netdev user,id=net0,hostfwd=tcp::8000-:8000 \
  -device virtio-net-pci,netdev=net0
```

**Reset**: Kill VM → delete overlay → create fresh overlay → relaunch. No revert time. ~5 seconds.

**Windows VM prep**: Disable animations, set fixed 1920x1080, disable Windows Update, create autologon, install computer-use-mcp as a service.

---

## Reward Evaluators

Evaluators are callable classes that inspect the VM state via MCP and return `(reward, done, info)`.

| Task type | MCP tools used | Reward signal |
|-----------|---------------|---------------|
| Window opened | `window_list`, `accessibility_tree` | Binary +1.0, or partial for sub-goals |
| File operations | Shared folder `os.path.exists()` | Binary +/-1 |
| Form filling | `ui_get_value`, `accessibility_tree` | Dense, per-field |
| Text presence | `screen_ocr` | Partial credit |
| UI element visible | `find_on_screen`, `find_elements` | +0.5 per sub-goal |
| Efficiency penalty | Step counter | -0.01 per step |

**Dense reward shaping** is critical. Sparse reward (only terminal +1/-1) will kill training on complex tasks.

Example evaluator pattern:

```python
class WindowExistsEvaluator:
    def __init__(self, title_substring, reward=1.0, partial_rewards=None):
        self.title = title_substring
        self.reward = reward
        self.partials = partial_rewards or []

    def __call__(self, env):
        windows = env._call_mcp("window_list", {"title_filter": self.title})
        if windows:
            return self.reward, True, {"success": True, "method": "window_title"}

        # Check partial goals
        r = 0.0
        for eval_title, partial_r in self.partials:
            wins = env._call_mcp("window_list", {"title_filter": eval_title})
            if wins:
                r = max(r, partial_r)
        return r, False, {}
```

---

## Training Configuration

```python
from unsloth import FastVisionModel

model = FastVisionModel.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct",
    load_in_4bit=True,
    use_gradient_checkpointing="unsloth",
)

model = FastVisionModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
# Per-device batch=1, gradient_accumulation_steps=4
```

**VRAM budget breakdown (approximate)**:
- Qwen2.5-VL-3B 4-bit: ~2.5 GB
- LoRA adapters: ~0.2 GB
- Activations (224x224 input): ~1.5 GB
- Optimizer states (8-bit AdamW): ~0.8 GB
- Overhead: ~1.0 GB
- **Total: ~6.0 GB** — fits on 3060 with headroom

---

## Performance Optimizations

- **Gradient accumulation**: `per_device_train_batch_size=1`, `gradient_accumulation_steps=4` — simulates batch 4 without extra memory
- **Freeze vision tower**: After initial epochs, lock the vision encoder. Only train LLM + LoRA
- **`torch.cuda.empty_cache()`**: Call after every episode
- **`torch.compile()`**: On policy forward pass (Unsloth may do this automatically)
- **Image grid threshold**: Use processor's patch merging to reduce image tokens
- **Store observations as uint8**: Convert to float32 only when feeding the model

---

## Task Curriculum

### Phase 1 — Single-step, dense reward (hello world)
- Click the Start button
- Open Notepad
- Type "hello" in the active field
- Close a window
- Click a specific desktop icon

### Phase 2 — 2-3 step chains
- Save a new file named test.txt to Desktop
- Open Task Manager, go to Performance tab
- Open File Explorer, navigate to Documents
- Open Settings, go to System > Display

### Phase 3 — Multi-step with sub-goal shaping
- Full form filling (name, email, address)
- Search for a file by name, open it
- Change wallpaper via Settings
- Create a folder, copy a file into it
- Install an app from Microsoft Store (mock)

---

## Task Definition Format (WAA-aligned YAML)

```yaml
name: open_notepad
description: Open Notepad from the Start menu
initial_snapshot: clean_desktop
max_steps: 20
success_condition:
  type: window_title
  title: "Notepad"
reward_shaping:
  - type: window_opened
    title: "Start"
    reward: 0.2
  - type: window_opened
    title: "Notepad"
    reward: 1.0
    terminates: true
step_penalty: -0.01
```

---

## Phase Roadmap

| Phase | Goal | Key Deliverable |
|-------|------|-----------------|
| 0 | VRAM proof-of-concept | Qwen2.5-VL-3B loads + runs inference in 4-bit on Lappy GPU |
| 1 | Gym skeleton | WindowsGymEnv wraps MCP, QEMU overlay reset <5s, single-step tasks execute |
| 2 | First training | GRPO loop runs 100 episodes without OOM, loss curve is non-flat |
| 3 | Task library | 20+ tasks with dense reward, Phase 1-2 curriculum mastered, WAA-format YAML |
| 4 | Curriculum + eval | Phase 3 tasks, held-out eval scoring, LoRA adapter checkpointing |

---

## Pitfalls & Mitigations

| Pitfall | Mitigation |
|---------|-----------|
| VM reset takes 15+ seconds | Overlay snapshots (copy-on-write), disable Windows animations/startup services |
| Reward hacking | Strict conditions — require window title AND specific UI element |
| MCP over VM network is slow | Use virtio-net, guest agent channel, or Unix socket; MCP on localhost inside VM |
| VLM can't read text at 224x224 | Training at low res is fine for spatial learning; reward eval uses full-res + OCR |
| OOM after many steps | `torch.cuda.empty_cache()` per episode, monitor with `nvidia-smi` |
| Agent loops same action | Entropy bonus in loss, negative reward for repeated actions, "wait" action |
| Non-deterministic UI | Fixed resolution, disabled animations, consistent theme |

---

## Key MCP Tools Mapped to Actions

| Agent Action | MCP Tool Call |
|-------------|---------------|
| Click(x, y) | `computer_click` |
| Type(text) | `computer_type` |
| Key combo | `computer_type` with "ctrl+a" etc. |
| Scroll | `computer_scroll` |
| Drag | `computer_drag` |
| Wait | `time.sleep()` |
| Read screen | `computer_screenshot` + `screen_ocr` |
| Find element | `find_on_screen`, `find_on_screen_text`, `find_elements` |
| Check windows | `window_list`, `accessibility_tree` |
| Read UI values | `ui_get_value`, `ui_find` |

---

## Evaluation & Logging

- **Weights & Biases** or TensorBoard for live dashboards
- Log per episode: total_reward, steps, success_flag, task_name
- Periodic eval (every 50 episodes): fixed test tasks with deterministic actions (temperature=0)
- Track: success rate, average steps, reward curve, GPU utilization
