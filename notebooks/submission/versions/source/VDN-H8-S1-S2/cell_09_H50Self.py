# === STUDENT-EDITABLE CONFIGURATION ===
import hashlib

SMOKE_TEST = False           # first test: True (short), real run: False
EASY_MINUTES = 25.0
HARD_MINUTES = 30.0
assert EASY_MINUTES + HARD_MINUTES <= 55.0, 'Leave a buffer under the 60-minute training limit'
TRAINING_LIMIT_SECONDS = 60 * 60

TRAIN_SEEDS = {'easy': 123, 'hard': 456}
TRAINING_CONFIGURATION = 'H50Self'
TRAIN_OPPONENT_MODE, HEURISTIC_RATIO, SELF_PLAY_RATIO, RANDOM_RATIO = {
    'H50Self': ('ht50self', 0.5, 0.3, 0.2),
    'H100': ('heuristic_only', 1.0, 0.0, 0.0),
    'H50': ('heuristic_random_1_1', 0.5, 0.0, 0.5),
}[TRAINING_CONFIGURATION]
print(f'Training configuration: {TRAINING_CONFIGURATION} '
      f'| H8={HEURISTIC_RATIO:.0%} | self-play={SELF_PLAY_RATIO:.0%} | Random={RANDOM_RATIO:.0%}')

# Staff Base policy: strictly for §9 official evaluation (NEVER used in training).
BASE_POLICY_PATH = os.environ.get('BASE_POLICY_PATH', '')
if not BASE_POLICY_PATH and Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').exists():
    found = list(Path('/kaggle/input/models/kimanh2002/base-policy/pytorch/state3/1').rglob('base_policy_hard.pt'))
    if found:
        BASE_POLICY_PATH = str(found[0])

base_policy = load_policy(BASE_POLICY_PATH) if BASE_POLICY_PATH and Path(BASE_POLICY_PATH).is_file() else None
print('Staff base policy:', BASE_POLICY_PATH if base_policy is not None else 'not attached (pending evaluations)')

# Uploaded team heuristic bot: lo2dcoder/heuristic/PyTorch/default/1 (CPU for zero GPU sync overhead).
HEURISTIC_SHA256 = 'f0a727980b3236db01d4edf1a2a513478caae4e33ebd7eccde5453d380ba0a7c'
HEURISTIC_POLICY_PATH = os.environ.get('HEURISTIC_POLICY_PATH', '')
if not HEURISTIC_POLICY_PATH:
    for root in (
        Path('/kaggle/input/models/lo2dcoder/heuristic/pytorch/default/1'),
        Path('/kaggle/input/models/lo2dcoder/heuristic'),
        Path('/kaggle/input/heuristic'),
        Path('opponents/heuristic'),
    ):
        if root.exists():
            found = sorted(root.rglob('heuristic_policy.pt'))
            if found:
                HEURISTIC_POLICY_PATH = str(found[0])
                break

if HEURISTIC_POLICY_PATH and Path(HEURISTIC_POLICY_PATH).is_file():
    actual_sha = hashlib.sha256(Path(HEURISTIC_POLICY_PATH).read_bytes()).hexdigest()
    assert actual_sha == HEURISTIC_SHA256, f'Unexpected heuristic_policy.pt SHA-256: {actual_sha}'
    heuristic_policy = TorchPolicy(
        torch.jit.load(HEURISTIC_POLICY_PATH, map_location='cpu'),
        device=torch.device('cpu'),
    )
else:
    heuristic_policy = None
print('Heuristic policy:', HEURISTIC_POLICY_PATH if heuristic_policy is not None else 'NOT ATTACHED')


def make_opponent_sampler(seed):
    if heuristic_policy is None:
        raise RuntimeError('Attach Kaggle model lo2dcoder/heuristic/PyTorch/default/1 or set HEURISTIC_POLICY_PATH.')
    if HEURISTIC_RATIO == 1.0:
        return lambda: ('heuristic', heuristic_policy)

    rng = np.random.default_rng(seed + 900)
    random_policy = RandomPolicy(seed=seed + 901)

    def sample():
        draw = rng.random()
        if draw < HEURISTIC_RATIO:
            return 'heuristic', heuristic_policy
        if draw < HEURISTIC_RATIO + SELF_PLAY_RATIO:
            return 'self_play', None
        return 'random', random_policy

    return sample


# WALL-CLOCK BUDGET: only the train functions count, NOT the evaluation cells.
train_seconds_used = 0.0


def allowed_training_seconds(requested_minutes):
    left = TRAINING_LIMIT_SECONDS - train_seconds_used
    if left <= 0:
        raise RuntimeError('60-minute combined training budget exhausted')
    return min(requested_minutes * 60, left)
