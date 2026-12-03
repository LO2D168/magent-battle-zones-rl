"""Run a two-stage league with the original Battle-Zones episode runner."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import zipfile

from battle_rl.course import sha256, starter_namespace, verify


ROOT = Path(__file__).resolve().parent
QUALIFIER_SEEDS = tuple(range(895001, 895011))
FINAL_SEEDS = tuple(range(896001, 896011))
STATS = ('winner', 'frames', 'n_red', 'n_blue', 'red_alive', 'blue_alive',
         'red_kills', 'blue_kills', 'red_deaths', 'blue_deaths')


def init_worker(paths, setting):
    global kit, env, actor_paths, actors
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    kit = starter_namespace(ROOT / 'starter_kit.ipynb', device='cpu')
    env = kit['bz'].parallel_env(setting, max_cycles=500)
    actor_paths = paths
    actors = {}


def actor(tag):
    if tag not in actors:
        actors[tag] = kit['load_policy'](str(ROOT / actor_paths[tag]))
    return actors[tag]


def play(game):
    stage, seed, red, blue = game
    red_actor, blue_actor = actor(red), actor(blue)
    kit['seed_everything'](seed)
    raw, _ = kit['run_episode'](env, red_actor, blue_actor, seed)
    stats = {key: raw[key] if key == 'winner' else int(raw[key]) for key in STATS}
    expected = 'draw'
    if stats['red_alive'] > stats['blue_alive']:
        expected = 'red'
    elif stats['red_alive'] < stats['blue_alive']:
        expected = 'blue'
    if (stats['winner'] != expected or not 0 < stats['frames'] <= 500
            or stats['red_kills'] != stats['blue_deaths']
            or stats['blue_kills'] != stats['red_deaths']
            or stats['n_red'] != 81 or stats['n_blue'] != 81):
        raise ValueError(f'Unexpected episode statistics for {game}: {stats}')
    return dict(stage=stage, seed=seed, red=red, blue=blue, **stats)


def games(stage, teams, seeds):
    return [(stage, seed, red, blue) for seed in seeds for a, b in combinations(teams, 2)
            for red, blue in ((a, b), (b, a))]


def game_key(row):
    return row['stage'], row['seed'], row['red'], row['blue']


def run_stage(executor, scheduled, filename):
    started = monotonic()
    path = ROOT / filename
    archive = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
    done = {game_key(row): row for row in archive}
    if len(done) != len(archive) or not set(done).issubset(scheduled):
        raise ValueError(f'Game cache differs from the tournament schedule: {filename}')
    pending = [game for game in scheduled if game not in done]
    with path.open('a', encoding='utf-8', buffering=1) as stream:
        for result in executor.map(play, pending):
            stream.write(json.dumps(result) + '\n')
            done[game_key(result)] = result
            if len(done) % 20 == 0 or len(done) == len(scheduled):
                print(f'{filename}: {len(done)}/{len(scheduled)} games ({monotonic() - started:.1f}s)', flush=True)
    return [done[game] for game in scheduled]


def standings(teams, results):
    tally = {tag: dict(team=tag, played=0, win=0, draw=0, loss=0, kill=0, death=0, points=0) for tag in teams}
    for r in results:
        for side in ('red', 'blue'):
            totals = tally[r[side]]
            outcome = 'draw' if r['winner'] == 'draw' else 'win' if r['winner'] == side else 'loss'
            totals[outcome] += 1
            totals['played'] += 1
            totals['kill'] += r[f'{side}_kills']
            totals['death'] += r[f'{side}_deaths']
            totals['points'] += {'win': 3, 'draw': 1, 'loss': 0}[outcome]
    for t in tally.values():
        t['difference'] = t['kill'] - t['death']
    return sorted(tally.values(), key=lambda t: (-t['points'], -t['difference'], -t['kill'], t['team']))


def write_json(name, value):
    path = ROOT / name
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def validate_runtime(roster):
    import battle_zones
    import torch

    package = Path(battle_zones.__file__).parent
    archive = ROOT / 'battle_zones.zip'
    archive_hash = verify(archive, 'battle_zones.zip')
    prefix = 'battle_zones/battle_zones/'
    with zipfile.ZipFile(archive) as z:
        sources = [name for name in z.namelist() if name.startswith(prefix) and name.endswith('.py')]
        for name in sources:
            if (package / name.removeprefix(prefix)).read_bytes() != z.read(name):
                raise ValueError(f'Installed course source differs: {name}')
    for model in roster:
        if sha256(ROOT / model['path']) != model['sha256']:
            raise ValueError(f'Actor hash differs for {model["id"]}')
    return {'battle_zones': battle_zones.__version__, 'torch': torch.__version__, 'device': 'cpu',
            'battle_zones_zip_sha256': archive_hash,
            'starter_kit_sha256': verify(ROOT / 'starter_kit.ipynb', 'starter_kit.ipynb')}


def main():
    global ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workdir', type=Path, default=ROOT)
    parser.add_argument('--setting', choices=('easy', 'hard'), default='hard')
    args = parser.parse_args()
    ROOT = args.workdir.resolve()
    roster = json.loads((ROOT / 'roster.json').read_text(encoding='utf-8'))
    if any(not m['path'].endswith(f'_{args.setting}.pt') for m in roster):
        raise ValueError(f'Expected actors trained on {args.setting}')
    paths = {m['id']: m['path'] for m in roster}
    runtime = validate_runtime(roster)
    if args.smoke:
        started = monotonic()
        init_worker(paths, args.setting)
        for tag in paths:
            import torch
            with torch.inference_mode():
                logits = actor(tag).m(torch.zeros((81, 13, 13, 7)))
            if tuple(logits.shape) != (81, 21) or not torch.isfinite(logits).all():
                raise ValueError(f'Invalid actor output: {tag}')
        opponent = 'Survival-v1' if 'Survival-v1' in paths else 'v33'
        for game in games('smoke', ['v27', opponent], [894001]):
            print(play(game), flush=True)
        print(f'All {len(paths)} actors reloaded. Two-game smoke: {monotonic() - started:.2f}s')
        return
    league = {name: [m['id'] for m in roster if m['family'] == name] for name in ('VDN', 'QMIX')}
    result = {'setting': args.setting, 'runtime': runtime, 'qualifier_seeds': list(QUALIFIER_SEEDS), 'final_seeds': list(FINAL_SEEDS),
              'roster': roster, 'points': {'win': 3, 'draw': 1, 'loss': 0}, 'stages': {}}
    manifest = {key: value for key, value in result.items() if key != 'stages'}
    path = ROOT / 'league-input.json'
    if path.exists():
        prior = json.loads(path.read_text(encoding='utf-8'))
        prior.setdefault('setting', 'hard')
        current_hashes = {m['id']: m['sha256'] for m in roster}
        previous_hashes = {m['id']: m['sha256'] for m in prior['roster']}
        same_rules = all(prior.get(key) == value for key, value in manifest.items() if key != 'roster')
        extends_roster = all(current_hashes.get(tag) == digest for tag, digest in previous_hashes.items())
        has_finals = (ROOT / 'final.jsonl').exists()
        if not same_rules or not extends_roster or (has_finals and previous_hashes != current_hashes):
            raise ValueError('Existing game cache belongs to a different run')
    write_json(path.name, manifest)
    qualification = [game for family, teams in league.items() for game in games(family, teams, QUALIFIER_SEEDS)]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('fork'),
                             initializer=init_worker, initargs=(paths, args.setting)) as executor:
        raw = run_stage(executor, qualification, 'qualifiers.jsonl')
        finalists = []
        for name, teams in league.items():
            group = [row for row in raw if row['stage'] == name]
            table = standings(teams, group)
            finalists.extend(t['team'] for t in table[:3])
            result['stages'][name] = {'standings': table, 'games': len(group)}
        write_json('standings.json', result)
        print('Qualified:', ' '.join(finalists), flush=True)
        raw = run_stage(executor, games('final', finalists, FINAL_SEEDS), 'final.jsonl')
        result['stages']['final'] = {'standings': standings(finalists, raw), 'games': len(raw)}
        write_json('standings.json', result)


if __name__ == '__main__':
    main()
