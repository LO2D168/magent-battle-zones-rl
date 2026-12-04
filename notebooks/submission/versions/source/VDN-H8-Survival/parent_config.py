PARENT_SCRIPT_VERSION_ID = 376688372
PARENT_STATES = {
    "easy": ("vdn_h8_easy_state.pt", "b7381e8c9484d0c2add3d21d04f5bedbc3bfa59c818296faeb4f4865924dc770"),
    "hard": ("vdn_h8_hard_state.pt", "661d5399e89ec70d7ad20bc0621ea4de4c82762012e406366db6d53d52b8ebb0"),
}


def resolve_parent_path(root, filename, expected_sha):
    for path in sorted(root.rglob(filename)):
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected_sha:
            return path
    raise FileNotFoundError(f"Attach {filename} from VDN-H8 v11 (scriptVersionId={PARENT_SCRIPT_VERSION_ID}).")


parent_dir = Path(os.environ.get("VDN_V11_DIR") or "/kaggle/input")
PARENT_STATE_PATHS = {setting: resolve_parent_path(parent_dir, *artifact)
                      for setting, artifact in PARENT_STATES.items()}
print("VDN-H8 v11 Easy and Hard learner weights verified.")
