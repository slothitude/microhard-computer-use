# Windows RL Gym — Todo

## Phase 0: VRAM Proof-of-Concept (on Lappy)

- [ ] Clone `computer-use-mcp` to Lappy (`D:\` drive)
- [ ] Install Unsloth on Lappy (Python 3.11+ with CUDA)
- [ ] Install Qwen2.5-VL-3B-Instruct in 4-bit
- [ ] Run single forward pass: screenshot tensor → model → action prediction
- [ ] Confirm VRAM usage < 6 GB with `nvidia-smi`
- [ ] Verify LoRA wrapping works (`FastVisionModel.get_peft_model`)
- [ ] Benchmark inference latency (time per forward pass)

## Phase 1: Gym Skeleton

### VM Setup on Lappy
- [ ] Install QEMU/KVM on Lappy (Hyper-V may conflict — check)
- [ ] Create Windows 11 base qcow2 image (60GB, D: drive)
- [ ] Install Windows 11 in VM with KVM acceleration
- [ ] Disable animations, set 1920x1080 fixed resolution
- [ ] Set up autologon (skip login screen)
- [ ] Disable Windows Update, telemetry, startup bloat
- [ ] Install computer-use-mcp inside VM as a service (port 8000)
- [ ] Verify MCP tools work from host via VM IP (screenshot, click, type)
- [ ] Create "clean_desktop" base snapshot

### VM Overlay Manager
- [ ] Implement `VMOverlayManager` class (create overlay, launch, reset, teardown)
- [ ] Benchmark reset latency (target < 5 seconds)
- [ ] Add retry logic for VM boot readiness (poll for MCP response)

### WindowsGymEnv
- [ ] Implement `WindowsGymEnv.__init__()` with action/observation spaces
- [ ] Implement `reset()` — revert overlay, wait for ready, capture initial screenshot
- [ ] Implement `step()` — translate action dict → MCP call → settle → screenshot → reward
- [ ] Implement `_get_screenshot()` with 224x224 resize
- [ ] Implement `_call_mcp()` with timeout and error handling
- [ ] Implement `render()` for debugging (optional full-res screenshot save)
- [ ] Implement `close()` — cleanup VM process

### Evaluator Framework
- [ ] Define evaluator base class / protocol: `__call__(env) → (reward, done, info)`
- [ ] Implement `WindowExistsEvaluator` (window title check)
- [ ] Implement `TextOnScreenEvaluator` (OCR-based text detection)
- [ ] Implement `FileExistsEvaluator` (shared folder check)
- [ ] Implement `UIElementVisibleEvaluator` (find_on_screen)
- [ ] Implement `StepPenaltyEvaluator` (efficiency penalty)
- [ ] Implement `CompositeEvaluator` (chains multiple evaluators)

### Hello World Tasks
- [ ] Task: Click the Start button
- [ ] Task: Open Notepad
- [ ] Task: Type "hello" in active field
- [ ] Task: Close the active window
- [ ] Task: Open File Explorer
- [ ] Write task YAML for each
- [ ] Test each task end-to-end: reset → execute known good actions → evaluator confirms success

## Phase 2: First Training Run

### GRPO Training Script
- [ ] Implement prompt template (system + screenshot image → JSON action)
- [ ] Implement `generate_group_actions()` — K=4 candidates per state via temperature sampling
- [ ] Implement action parsing (model text output → action dict)
- [ ] Implement GRPO advantage computation (group-relative rewards)
- [ ] Implement policy loss (log_prob * advantage)
- [ ] Implement training loop with gradient accumulation
- [ ] Add `torch.cuda.empty_cache()` after every episode
- [ ] Add WandB/TensorBoard logging (reward, loss, success rate, GPU util)

### First Training Run
- [ ] Train on "Click Start" task for 100 episodes
- [ ] Verify: no OOM, loss curve is non-flat
- [ ] Evaluate: can agent click Start reliably (temperature=0)?
- [ ] Debug and tune if needed (learning rate, temperature, group size)
- [ ] Train on all Phase 1 tasks (curriculum: sequential or sampled)

## Phase 3: Task Library

### Task Expansion
- [ ] Define 20+ tasks across categories:
  - [ ] App launching (Notepad, Calculator, Paint, Task Manager)
  - [ ] File operations (create, rename, delete, copy, move)
  - [ ] Settings navigation (Display, Sound, Network, Bluetooth)
  - [ ] Form filling (Notepad text, File Explorer address bar)
  - [ ] Window management (minimize, maximize, close, switch)
  - [ ] Search (Start menu search, File Explorer search)
- [ ] Write WAA-format YAML for each task
- [ ] Implement dense reward shaping with sub-goals for each
- [ ] Test each task manually with scripted actions

### Advanced Evaluators
- [ ] Implement accessibility-tree-based evaluators (read field values, check states)
- [ ] Implement screenshot diff evaluator (compare against reference image)
- [ ] Implement form completion evaluator (verify all fields filled correctly)

## Phase 4: Curriculum & Evaluation

### Curriculum Learning
- [ ] Implement task sampler (easy → medium → hard progression)
- [ ] Define curriculum phases with task pools
- [ ] Implement automatic task promotion (graduate from easy pool)

### Evaluation
- [ ] Create held-out test set (5-10 tasks never seen in training)
- [ ] Implement eval script: deterministic actions (temperature=0), success rate tracking
- [ ] Run periodic eval (every 50 training episodes)
- [ ] Log eval metrics to WandB

### Checkpointing & Robustness
- [ ] Save LoRA adapter checkpoints every N episodes
- [ ] Implement checkpoint loading for resuming training
- [ ] Test on slightly varied VM states (different wallpaper, extra windows)
- [ ] Benchmark episodes-per-hour throughput

### Phase 3+ Upgrade: Vision + Accessibility Tree
- [ ] Modify observation space to include truncated UIA tree JSON (~512 tokens)
- [ ] Retrain with combined observation
- [ ] Compare convergence rate vs vision-only

## Infrastructure

- [ ] Set up project repo on Forgejo
- [ ] Write README with setup instructions
- [ ] Create `requirements.txt` / `pyproject.toml`
- [ ] Add CI check (syntax/lint only — no GPU in CI)
- [ ] Document VM setup steps for reproducibility
