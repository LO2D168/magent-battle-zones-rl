import argparse
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "build_h8_only.py"))
ROOT, SOURCE, SUBMISSION = (BASE[name] for name in ("ROOT", "SOURCE", "SUBMISSION"))
read_base = BASE["read_base"]
replace_once = BASE["replace_once"]
VERSION = "QMIX-H8-V2-PE"
OUTPUT = ROOT / "local/versions/V2-PE/kaggle"
PROTOCOL_OUTPUT = OUTPUT.parent / "training-configs"
PROTOCOLS = ("heuristic_random_2_1", "H100", "HT50Self", "H50Self50")
CONTROL_VERSIONS = {
    "heuristic_random_2_1": 377128338,
    "H100": 377409055,
    "HT50Self": 377409821,
    "H50Self50": 377431938,
}


def network_cell(source):
    start = source.index("class QMixMixer(")
    end = source.index("class QMixNet(", start)
    mixer = (HERE / "context_mixer.py").read_text(encoding="utf-8").rstrip()
    source = source[:start] + mixer + "\n\n\n" + source[end:]
    for old, new in (
        ("# Section 5 (V17 · QMIX-H8): Local action-aware Q23 + training-only monotone QMixMixer (V2)",
         "# Section 5 (V2-PE): Local Q23 with a training-only context-weighted mixer"),
        ('ALG_NAME = "qmix_h8"', 'ALG_NAME = "qmix_h8_v2_pe"'),
        ('MIXER_ARCHITECTURE = "qmix_hypernet_v2"', 'MIXER_ARCHITECTURE = "qmix_context_weights_v2_pe"'),
        ("self.mixer = QMixMixer(n_agents=n_agents)", "self.mixer = ContextWeightsMixer(n_agents=n_agents)"),
        ("    def mix(self, chosen_q, alive, state, context):\n"
         "        return self.mixer(chosen_q, alive, state, context)",
         "    def mix(self, chosen_q, alive, state, context, observations):\n"
         "        return self.mixer(chosen_q, alive, state, context, observations)"),
    ):
        source = replace_once(source, old, new)
    return source


def learning_cell(source):
    for old, new in (
        ("# Section 6 (shared by V15 · VDN-H8-S and V17 · QMIX-H8):",
         "# Section 6 (V2-PE):"),
        ("online.mix(chosen_q, alive, state_now, ctx_now)",
         "online.mix(chosen_q, alive, state_now, ctx_now, obs)"),
        ("target.mix(next_chosen, bootstrap, state_next, ctx_next)",
         "target.mix(next_chosen, bootstrap, state_next, ctx_next, following)"),
        ("                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),",
         '                    parent_script_version_id=377128338, agent_context="local_features_10",\n'
         "                    config=cfg, gpu=torch.cuda.get_device_name(DEVICE),"),
    ):
        source = replace_once(source, old, new)
    return source


def protocol_config(source, protocol):
    if protocol == "H100":
        source = BASE["h8_only_config"](source)
    elif protocol in ("HT50Self", "H50Self50"):
        source = BASE["ht50self_config"](source, include_random=protocol == "HT50Self")
    if protocol in ("heuristic_random_2_1", "H100"):
        random_ratio = "1.0 / 3.0" if protocol == "heuristic_random_2_1" else "0.0"
        source = replace_once(source, "\nTRAIN_OPPONENT_MODE = ",
                              f"\nSELF_PLAY_RATIO = 0.0\nRANDOM_RATIO = {random_ratio}\nTRAIN_OPPONENT_MODE = ")
    return replace_once(source, "\n# Staff Base policy:",
                        f"\nTRAINING_VERSION = {f'{VERSION}-{protocol}'!r}\n"
                        f"V2_PE_CONTROL_ID = {CONTROL_VERSIONS[protocol]}\n"
                        "print('Training version:', TRAINING_VERSION)\n\n# Staff Base policy:")


def build(out, protocol=None):
    if protocol is not None and protocol not in PROTOCOLS:
        raise ValueError(f"Unknown training configuration: {protocol}")
    notebook = json.loads(read_base(f"{SUBMISSION}/A_value_based.ipynb"))
    parent = f"{SOURCE}/QMIX-H8"
    config = "".join(notebook["cells"][9]["source"])
    if config.strip() != read_base(f"{parent}/cell_09_config.py").strip():
        raise ValueError("The template and QMIX-H8 must use the same opponent configuration.")
    version = VERSION if protocol is None else f"{VERSION}-{protocol}"
    network = network_cell(read_base(f"{parent}/cell_11_network.py"))
    learning = learning_cell(read_base(f"{parent}/cell_13_learning.py"))
    if protocol is not None:
        config = protocol_config(config, protocol)
        notebook["cells"][9]["source"] = config.splitlines(keepends=True)
        network = replace_once(network, 'ALG_NAME = "qmix_h8_v2_pe"',
                               'ALG_NAME = TRAINING_VERSION.lower().replace("-", "_")')
        learning = BASE["ht50self_learning"](learning)
        learning = replace_once(learning, 'parent_script_version_id=377128338, agent_context="local_features_10",',
                                'parent_script_version_id=377128338, control_script_version_id=V2_PE_CONTROL_ID,\n'
                                '                    agent_context="local_features_10",')
    out.mkdir(parents=True, exist_ok=True)
    for index, name, code in ((9, "config", config), (11, "network", network), (13, "learning", learning)):
        filename = f"cell_{index:02d}_{name}.py"
        compile(code, filename, "exec")
        if index != 9:
            notebook["cells"][index]["source"] = code.splitlines(keepends=True)
        (out / filename).write_text(code, encoding="utf-8", newline="\n")
    path = out / f"A_value_based_{version}.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build V2-PE with a matched QMIX-H8 training configuration.")
    parser.add_argument("--protocol", choices=PROTOCOLS, action="append")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.protocol:
        for protocol in args.protocol:
            directory = (args.out or PROTOCOL_OUTPUT) / f"{VERSION}-{protocol}"
            print(build(directory, protocol))
    else:
        print(build(args.out or OUTPUT))
