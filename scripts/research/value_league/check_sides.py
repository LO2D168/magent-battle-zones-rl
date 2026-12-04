"""Check side outcomes in fresh environments with the same actor on both sides."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import run_league as league


def play_fresh(game):
    setting, *fixture = game
    league.env.close()
    league.env = league.kit['bz'].parallel_env(setting, max_cycles=500)
    return league.play(fixture)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workdir', type=Path, default=league.ROOT)
    parser.add_argument('--setting', choices=('easy', 'hard'), default='hard')
    args = parser.parse_args()
    league.ROOT = args.workdir.resolve()
    roster = json.loads((league.ROOT / 'roster.json').read_text(encoding='utf-8'))
    paths = {r['id']: r['path'] for r in roster}
    self_matches = [(args.setting, 'side-check', seed, tag, tag) for tag in ('v15', 'v27', 'v33')
                    for seed in league.FINAL_SEEDS[:4]]
    with ProcessPoolExecutor(max_workers=8, mp_context=get_context('fork'), initializer=league.init_worker,
                             initargs=(paths, args.setting)) as pool:
        results = list(pool.map(play_fresh, self_matches))
    league.write_json('side-check.json', results)
    for row in results:
        print(row['red'], row['seed'], row['winner'], row['red_alive'], row['blue_alive'])


if __name__ == '__main__':
    main()
