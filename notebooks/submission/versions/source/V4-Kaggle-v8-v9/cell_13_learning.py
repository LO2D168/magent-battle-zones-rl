"""Uses §4's Kaggle-uploaded TorchScript H8 policy (lo2dcoder/heuristic/PyTorch/default/1)."""

from battle_zones.env import ATTACK_OFFSETS

_ATTACKS = np.asarray(ATTACK_OFFSETS, dtype=np.int64)
_ATTACK_X, _ATTACK_Y = _ATTACKS.T + 6


class KaggleHeuristicBot:
    """Delegates H8 scoring and opponent actions to §4's Kaggle heuristic_policy."""

    def __init__(self, seed=0):
        if heuristic_policy is None:
            raise RuntimeError(
                "Attach Kaggle model lo2dcoder/heuristic/PyTorch/default/1 or set HEURISTIC_POLICY_PATH."
            )
        self.rng = np.random.default_rng(seed)

    def score_actions(self, obs):
        batch = np.asarray(obs, dtype=np.float32)
        if batch.size == 0:
            return np.empty((0, 21), dtype=np.float32), np.empty((0, 21), dtype=bool)
        with torch.inference_mode():
            scores, legal = heuristic_policy.m.score_actions(torch.from_numpy(batch))
        return scores.numpy(), legal.numpy()

    def act(self, obs):
        scores, legal = self.score_actions(obs)
        if scores.size == 0:
            return np.empty((0,), dtype=np.int64)
        tie_break = self.rng.uniform(0.0, 1e-5, size=scores.shape)
        return np.where(legal, scores + tie_break, -np.inf).argmax(axis=1).astype(np.int64)


def advised_probabilities(scores, candidates, weight, temperature):
    """Blend a soft tactical preference with uniform over all course actions."""
    uniform = 1.0 / scores.shape[1]
    recommended = candidates & np.isfinite(scores)
    peak = np.where(recommended, scores, -np.inf).max(axis=1, keepdims=True)
    low = np.where(recommended, scores, np.inf).min(axis=1, keepdims=True)
    count = recommended.sum(axis=1)


    informative = (count == 1) | ((count > 1) & ((peak - low).ravel() > 1e-8))
    best = recommended & (scores == peak)
    probabilities = np.full(scores.shape, uniform, dtype=np.float64)
    active = informative & (weight > 0)
    if active.any():
        centered = np.where(recommended[active], scores[active] - peak[active], -np.inf)
        preference = np.exp(centered.astype(np.float64) / temperature)
        preference /= preference.sum(axis=1, keepdims=True)
        probabilities[active] = (1 - weight) * uniform + weight * preference
    return probabilities, best, active





import hashlib
import io
import zipfile
from pathlib import Path

TEACHER_SHA = "40e62e9dbfeb45b77c1e88d1bec640b6cddde38da14f12e9626f03bafcb85136"
BANK_PROTOCOL = "iql0f-h8-v4-bank-1"
SNAPSHOT_EPISODES = (1, 3, 7)
TEACHER_WEIGHT = {"v4": 0.0, "v5a": 0.5}[ALG_NAME]
MARGIN = 0.2
CONFIG = dict(gamma=0.99, lr=2e-4, batch_size=64, capacity=32768, warmup=2048,
              train_every=4, target_every=150, grad_clip=10.0, epsilon_end=0.08,
              epsilon_decay_steps=4500, log_every=500, guidance_weight=0.5,
              guidance_temperature=1.0)


def teacher_set(obs, scores, legal):

    valid = legal & np.isfinite(scores)
    ranked = np.where(valid, scores.astype(np.float64), -np.inf)
    peak = ranked.max(1, keepdims=True)
    possible = valid & (ranked > peak - 1e-5)
    counts = valid.sum(1)
    live = (obs[:, 6, 6, 1] > 0) | (obs[:, 6, 6, 2] > 0)
    informative = live & ((counts == 1) | (possible.sum(1) < counts))
    return possible & informative[:, None]


def masked_margin(q, teacher, margin=MARGIN):

    labeled = teacher.any(1)
    floor = torch.finfo(q.dtype).min
    top = q.masked_fill(~teacher, floor).amax(1)
    competitor = q.masked_fill(teacher, floor).amax(1)
    top = torch.where(labeled, top, 0.0)
    hinge = (competitor - top + margin).clamp_min(0)
    return hinge.masked_fill(~labeled, 0).sum() / labeled.sum().clamp_min(1)


def exploratory_actions(actions, explore, scores, legal, rng, cfg):
    idx = np.flatnonzero(explore)
    if not len(idx):
        return 0, 0, 0
    dist, best, active = advised_probabilities(scores[idx], legal[idx],
                                               cfg["guidance_weight"], cfg["guidance_temperature"])
    selected = idx[active]
    cdf = dist[active].cumsum(1)
    cdf[:, -1] = 1.0
    draw = (rng.random(len(selected))[:, None] >= cdf).sum(1)
    actions[selected] = draw
    return len(selected), int(best[active][np.arange(len(draw)), draw].sum()), int((best[active].sum(1) > 1).sum())


class DeviceReplay:
    def __init__(self, capacity, device):
        self.obs = torch.empty((capacity, 2, 13, 13, 7), dtype=torch.float16, device=device)
        self.meta = torch.empty((capacity, 3), dtype=torch.float32, device=device)
        self.labels = torch.empty((capacity, 21), dtype=torch.bool, device=device)
        self.capacity, self.size, self.cursor = capacity, 0, 0

    def add(self, obs, action, reward, following, terminal, labels):
        count = len(obs)
        indices = (torch.arange(count, device=self.obs.device) + self.cursor) % self.capacity
        images = np.stack((obs, following), axis=1).astype(np.float16)
        metadata = np.column_stack((action, reward, ~terminal)).astype(np.float32)
        for dest, source in ((self.obs, images), (self.meta, metadata), (self.labels, labels)):
            dest.index_copy_(0, indices, torch.from_numpy(source).to(dest.device))
        self.size = min(self.capacity, self.size + count)
        self.cursor = (self.cursor + count) % self.capacity

    def sample(self, size, rng):
        idx = torch.randint(self.size, (size,), device=self.obs.device, generator=rng)
        obs = self.obs[idx].float()
        meta = self.meta[idx]
        return obs[:, 0], meta[:, 0].long(), meta[:, 1], obs[:, 1], meta[:, 2], self.labels[idx]


def bank_path(setting):
    name = f"v4_h8_bank_{setting}.zip"
    override = os.environ.get("V4_BANK_DIR")
    if override:
        return Path(override) / name
    paths = list(Path("/kaggle/input").rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f"Attach one V4 output containing {name} as Kaggle Input, or set V4_BANK_DIR.")
    return paths[0]


class SnapshotBank:
    def __init__(self, setting, seed, control, device, cfg=CONFIG):
        self.control, self.device = control, device
        self.models, self.payloads, self.hashes = {}, {}, {}
        self.meta = dict(protocol=BANK_PROTOCOL, teacher=TEACHER_SHA, setting=setting, seed=seed,
                         snapshot_episodes=list(SNAPSHOT_EPISODES), learner_config=dict(cfg))
        if control:
            return
        with zipfile.ZipFile(bank_path(setting)) as z:
            manifest = json.loads(z.read("manifest.json"))
            if any(manifest.get(k) != v for k, v in self.meta.items()):
                raise ValueError("V4 bank belongs to a different setting, seed, teacher or protocol.")
            if not manifest["files"]:
                raise ValueError("V4 bank is empty. Use the output from a completed V4 run.")
            for ep, digest in manifest["files"].items():
                ep = int(ep)
                raw = z.read(f"{ep}.pt")
                if ep not in SNAPSHOT_EPISODES or hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError("Invalid V4 snapshot ID or SHA-256.")
                model = AgentQ()
                model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
                self.models[ep] = model.to(device).eval().requires_grad_(False)
                self.hashes[ep] = digest

    def begin_episode(self, ep, online):
        if self.control and ep in SNAPSHOT_EPISODES:
            model = deepcopy(online).eval().requires_grad_(False)
            self.models[ep] = model
            stream = io.BytesIO()
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, stream)
            self.payloads[ep] = stream.getvalue()
            self.hashes[ep] = hashlib.sha256(self.payloads[ep]).hexdigest()
        available = sorted(k for k in self.models if k <= ep)

        rng = np.random.default_rng([self.meta["seed"], ep, 519])
        slot = int(rng.integers(3))
        if slot == 2 and available:
            pick = int(rng.choice(available))
            return f"snapshot_{pick}", self.models[pick]
        return ("h8", None) if slot == 1 else ("random", None)

    def save(self):
        if self.control:
            path = Path(OUT_DIR) / ("v4_h8_bank_" + self.meta["setting"] + ".zip")
            temp = path.with_suffix(".tmp")
            with zipfile.ZipFile(temp, "w") as z:
                for ep, raw in self.payloads.items():
                    z.writestr(f"{ep}.pt", raw)
                z.writestr("manifest.json", json.dumps(dict(self.meta, files=self.hashes)))
            temp.replace(path)


@torch.no_grad()
def greedy_actions(model, obs, device):
    return model(torch.from_numpy(obs).to(device)).argmax(1).cpu().numpy()


def ddqn_return(next_online, next_target, rewards, bootstrap, gamma):
    future = next_target.gather(1, next_online.argmax(1, keepdim=True)).squeeze(1)
    return rewards + gamma * future.masked_fill(bootstrap == 0, 0)


def train_one_setting(setting, seed, budget_seconds, cfg=CONFIG):
    global TRAIN_OPPONENT_MODE
    if DEVICE.type != "cuda":
        raise RuntimeError("Enable GPU in Kaggle settings before running training.")
    mode = "random_h8_v4_snapshots"
    if TRAIN_OPPONENT_MODE not in ("random", "heuristic_random_2_1", mode):
        raise ValueError("Staff Base is for evaluation only. Use Random, team H8, or frozen V4 snapshots.")
    TRAIN_OPPONENT_MODE = mode
    start = time.monotonic()
    deadline = start + max(0, budget_seconds - 2)
    if ALG_NAME == "v5a" and setting == "easy":

        SnapshotBank("hard", TRAIN_SEEDS["hard"], False, torch.device("cpu"), cfg)
    bank = SnapshotBank(setting, seed, ALG_NAME == "v4", DEVICE, cfg)

    seed_everything(seed)
    online = AgentQ().to(device=DEVICE, memory_format=torch.channels_last)
    target = deepcopy(online).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"], fused=True)
    scaler = torch.amp.GradScaler("cuda")
    replay = DeviceReplay(cfg["capacity"], DEVICE)
    sampler = torch.Generator(device=DEVICE).manual_seed(seed + 2)
    exploration = np.random.default_rng(seed + 1)
    advice_rng = np.random.default_rng(seed + 4)
    teacher = KaggleHeuristicBot()
    env = bz.parallel_env(setting, max_cycles=500, seed=seed, step_reward=0.0,
                          dead_penalty=-1.0, attack_penalty=-0.02)
    steps = updates = transitions = explored = advised = followed = ties = labeled = 0
    history, episodes, opponent_steps = [], [], {}
    latest = None
    epsilon = 1.
    def begin(ep):
        kind, rival = bank.begin_episode(ep, online)
        action_seed = int(np.random.SeedSequence([seed, ep, 901]).generate_state(1)[0])
        return kind, rival, KaggleHeuristicBot(seed=action_seed), np.random.default_rng(action_seed)
    def log():
        td, imitation, loss = [float(v) for v in latest] if latest else [None] * 3
        recent = episodes[-10:]
        row = dict(env_steps=steps, updates=updates, transitions=transitions,
                   loss=loss, td_loss=td, teacher_loss=imitation, teacher_weight=TEACHER_WEIGHT,
                   labeled=labeled, explored=explored, advised=advised, followed=followed, ties=ties,
                   epsilon=epsilon, minutes=(time.monotonic()-start)/60, opponent_steps=dict(opponent_steps),
                   win=np.mean([e["winner"] == "red" for e in recent]).item() if recent else None,
                   death_pct=np.mean([100*e["red_deaths"]/e["n_red"] for e in recent]).item() if recent else None)
        history.append(row)
        print(f"[{ALG_NAME} {setting}] {row}")
    try:
        obs, _ = env.reset(seed=seed)
        kind, rival, blue_h8, blue_random = begin(0)
        while time.monotonic() < deadline:
            red = [n for n in env.agents if n.startswith("red_")]
            blue = [n for n in env.agents if n.startswith("blue_")]
            current = np.stack([obs[n] for n in red])
            scores, legal = teacher.score_actions(current)
            labels = teacher_set(current, scores, legal)
            labeled += int(labels.any(1).sum())
            remaining = max(0., 1 - steps/cfg["epsilon_decay_steps"])
            epsilon = cfg["epsilon_end"] + (1 - cfg["epsilon_end"])*remaining
            explore = exploration.random(len(red)) < epsilon
            actions = exploration.integers(bz.N_ACTIONS, size=len(red))
            n, f, t = exploratory_actions(actions, explore, scores, legal, advice_rng, cfg)
            explored += int(explore.sum())
            advised += n
            followed += f
            ties += t
            if (~explore).any():
                actions[~explore] = greedy_actions(online, current[~explore], DEVICE)
            if kind == "random":
                blue_action = blue_random.integers(bz.N_ACTIONS, size=len(blue))
            else:
                blue_obs = np.stack([obs[n] for n in blue])
                blue_action = blue_h8.act(blue_obs) if kind == "h8" else greedy_actions(rival, blue_obs, DEVICE)
            commands = dict(zip(red, actions.tolist()))
            commands.update(zip(blue, blue_action.tolist()))
            following, rewards, terms, truncs, _ = env.step(commands)
            opponent_steps[kind] = opponent_steps.get(kind, 0) + 1
            live = set(env.agents)
            ends = np.array([terms.get(n, False) or truncs.get(n, False) or n not in live or n not in following for n in red])
            next_obs = np.zeros_like(current)
            for i, name in enumerate(red):
                if not ends[i]:
                    next_obs[i] = following[name]
            reward = np.array([rewards[n] for n in red], dtype=np.float32)
            replay.add(current, actions, reward, next_obs, ends, labels)
            steps += 1
            transitions += len(red)
            if replay.size >= max(cfg["warmup"], cfg["batch_size"]) and steps % cfg["train_every"] == 0:
                states, action, reward, next_states, bootstrap, expert = replay.sample(cfg["batch_size"], sampler)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    q = online(states).float()
                    with torch.no_grad():
                        q_next = online(next_states).float()
                        target_next = target(next_states).float()
                expected = ddqn_return(q_next, target_next, reward, bootstrap, cfg["gamma"])
                td = F.smooth_l1_loss(q.gather(1, action[:, None]).squeeze(1), expected)
                imitation = masked_margin(q, expert)
                loss = td + TEACHER_WEIGHT * imitation
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(online.parameters(), cfg["grad_clip"])
                scaler.step(optimizer)
                scaler.update()
                updates += 1
                if updates % cfg["target_every"] == 0:
                    target.load_state_dict(online.state_dict())
                latest = td.detach(), imitation.detach(), loss.detach()
            obs = following
            if not live:
                episodes.append(dict(env.get_stats(), training_opponent=kind))
                if time.monotonic() < deadline:
                    obs, _ = env.reset(seed=seed + len(episodes))
                    kind, rival, blue_h8, blue_random = begin(len(episodes))
            if steps % cfg["log_every"] == 0:
                log()
    finally:
        env.close()
    if not history or history[-1]["env_steps"] != steps:
        log()
    bank.save()
    evidence = dict(version=ALG_NAME, setting=setting, seed=seed, teacher=TEACHER_SHA,
                    gpu=torch.cuda.get_device_name(DEVICE), config=cfg, margin=MARGIN,
                    teacher_weight=TEACHER_WEIGHT, snapshots=bank.hashes, history=history,
                    episode_opponents=[e["training_opponent"] for e in episodes])
    (Path(OUT_DIR) / f"{ALG_NAME}_{setting}_training.json").write_text(json.dumps(evidence), encoding="utf-8")
    return online.eval(), history, episodes



from collections import Counter, defaultdict


def flank_decisions(positions, observations, actions):


    near, striking = defaultdict(list), defaultdict(list)
    for row, target_col in np.argwhere(observations[:, _ATTACK_Y, _ATTACK_X, 3] > 0):
        direction = _ATTACKS[target_col]
        target = tuple(positions[row] + direction)
        near[target].append((int(row), direction))
        if actions[row] == 13 + target_col:
            striking[target].append((int(row), direction))

    def flank_members(entries):
        members = set()
        for i, (first, u) in enumerate(entries):
            for second, v in entries[i+1:]:
                if np.dot(u, v) <= 0:
                    members.update((first, second))
        return members

    involved = np.zeros(len(actions), dtype=bool)
    opportunities = coordinated = 0
    for target, entries in near.items():
        members = flank_members(entries)
        if members:
            opportunities += 1
            involved[list(members)] = True
            coordinated += int(bool(flank_members(striking[target])))
    return involved, Counter(engaged_target_frames=len(near), flank_opportunities=opportunities,
                             coordinated_strikes=coordinated)


def diagnostic_episode(setting, seed, actor, driver, other, device):


    bot = KaggleHeuristicBot(seed=seed + 1)
    counts = Counter()
    env = bz.parallel_env(setting, max_cycles=500)
    try:
        obs, _ = env.reset(seed=seed)
        while env.agents:
            red = [n for n in env.agents if n.startswith("red_")]
            blue = [n for n in env.agents if n.startswith("blue_")]
            x = np.stack([obs[n] for n in red])
            student = greedy_actions(actor, x, device)
            source_action = bot.act(x)
            played = source_action if driver == "h8" else student
            scores, legal = bot.score_actions(x)
            labels = teacher_set(x, scores, legal)
            live_label = labels.any(axis=1)
            agreed = labels[np.arange(len(red)), student]
            counts["red_decisions"] += len(red)
            counts["unlabeled"] += int((~live_label).sum())
            handle = env.handles[0]
            by_name = {env.possible_agents[int(i)]: p for i, p in
                       zip(env.env.get_agent_id(handle), env.env.get_pos(handle))}
            pos = np.stack([by_name[n] for n in red])
            flank, counters = flank_decisions(pos, x, played)
            counts.update(counters)
            alternative = student if driver == "h8" else source_action
            _, other_counts = flank_decisions(pos, x, alternative)
            actor_counts, h8_counts = ((other_counts, counters) if driver == "h8" else (counters, other_counts))
            counts["actor_strikes_same_states"] += actor_counts["coordinated_strikes"]
            counts["h8_strikes_same_states"] += h8_counts["coordinated_strikes"]
            contact = legal[:, 13:].any(1)
            visible = (x[..., 3] > 0).any(axis=(1, 2))
            for group, where in (("all", live_label), ("approach", visible & ~contact),
                                 ("in_range", contact), ("low_hp", x[:, 6, 6, 2] <= .35),
                                 ("flank", flank)):
                select = live_label & where
                counts[group + "_n"] += int(select.sum())
                counts[group + "_match"] += int((select & agreed).sum())
            commands = dict(zip(red, played.tolist()))
            blue_action = other.act(np.stack([obs[n] for n in blue]))
            commands.update(zip(blue, blue_action.tolist()))
            obs, *_ = env.step(commands)
        stats = env.get_stats()
    finally:
        env.close()
    result = dict(counts)
    for group in ("all", "approach", "in_range", "low_hp", "flank"):
        n = counts[group + "_n"]
        result[group + "_agreement"] = counts[group + "_match"]/n if n else None
    for metric, num, den in (("flank_creation_rate", "flank_opportunities", "engaged_target_frames"),
                             ("flank_execution_rate", "coordinated_strikes", "flank_opportunities")):
        result[metric] = counts[num]/counts[den] if counts[den] else None
    return dict(driver=driver, setting=setting, seed=seed, winner=stats["winner"],
                survivor_diff=int(stats["red_alive"]-stats["blue_alive"]), **result)


def run_h8_diagnostics(seeds=(731001, 731002, 731003)):
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Specify distinct held-out seeds.")
    rows = []
    hashes = {}
    for setting in ("easy", "hard"):
        path = Path(OUT_DIR) / f"{ALG_NAME}_{setting}.pt"
        hashes[setting] = hashlib.sha256(path.read_bytes()).hexdigest()
        actor = torch.jit.load(str(path), map_location=DEVICE).eval()

        bank_file = (Path(OUT_DIR) / f"v4_h8_bank_{setting}.zip") if ALG_NAME == "v4" else bank_path(setting)
        with zipfile.ZipFile(bank_file) as z:
            manifest = json.loads(z.read("manifest.json"))
            snapshot_ep = min((int(k) for k in manifest["files"]), default=None)
            if snapshot_ep is not None:
                raw = z.read(f"{snapshot_ep}.pt")
                if hashlib.sha256(raw).hexdigest() != manifest["files"][str(snapshot_ep)]:
                    raise ValueError("Diagnostic snapshot hash mismatch.")
                snapshot = AgentQ().to(DEVICE).eval()
                snapshot.load_state_dict(torch.load(io.BytesIO(raw), map_location=DEVICE, weights_only=True))
        names = ["random", "h8"] + ([f"snapshot_{snapshot_ep}"] if snapshot_ep is not None else [])
        if base_policy is not None:
            names.append("staff")
        for name in names:
            for seed in seeds:
                for driver in ("h8", "actor"):
                    seed_everything(seed)
                    if name == "random":
                        blue = RandomPolicy(seed=seed+2)
                    elif name == "h8":
                        blue = KaggleHeuristicBot(seed=seed+2)
                    elif name == "staff":
                        blue = base_policy
                    else:
                        blue = TorchPolicy(snapshot, device=DEVICE, deterministic=True)
                    row = diagnostic_episode(setting, seed, actor, driver, blue, DEVICE)
                    rows.append(dict(opponent=name, **row))
        print(f"{ALG_NAME}: finished {setting} diagnostics")
    out = Path(OUT_DIR) / f"{ALG_NAME}_h8_diagnostics.json"
    out.write_text(json.dumps(dict(teacher=TEACHER_SHA, actor_sha256=hashes, seeds=list(seeds),
                                   staff_attached=base_policy is not None, rows=rows),
                              indent=2, allow_nan=False), encoding="utf-8")
    print(out)
    print("setting / opponent / red | wins-draws-losses | mean survivors (red-blue) | "
          "agreement in flank | flanks/engaged | executed/flanks")
    for group in sorted({(r["setting"], r["opponent"], r["driver"]) for r in rows}):
        part = [r for r in rows if (r["setting"], r["opponent"], r["driver"]) == group]
        winners = Counter(r["winner"] for r in part)
        def ratio(num, den):
            hits, total = sum(r[num] for r in part), sum(r[den] for r in part)
            return f"{hits}/{total} ({hits/total:.1%})" if total else "0/0 (n/a)"
        print(*group, f"{winners['red']}-{winners['draw']}-{winners['blue']}",
              f"{np.mean([r['survivor_diff'] for r in part]):+.1f}", ratio("flank_match","flank_n"),
              ratio("flank_opportunities","engaged_target_frames"),
              ratio("coordinated_strikes","flank_opportunities"), sep=" | ")
    return rows
