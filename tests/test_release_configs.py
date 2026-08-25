import re
import subprocess
from pathlib import Path


def test_model_configs_do_not_reference_removed_optional_heads():
    for config in Path("configs/model").glob("*.yaml"):
        text = config.read_text(encoding="utf-8")
        assert "contrastive_head" not in text
        assert "reconstruction_head" not in text


def test_public_release_text_is_english_and_portable():
    tracked = subprocess.run(
        ["git", "ls-files", "-z"], check=True, capture_output=True
    ).stdout.split(b"\0")
    cjk = re.compile(r"[\u3400-\u9fff]")
    private_fragments = (
        "/ba" + "sk/",
        "/data/long_" + "term_data/",
        "shi" + "xiao",
        "sxw" + "1238",
    )
    findings = []

    for raw_path in filter(None, tracked):
        path = Path(raw_path.decode())
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if cjk.search(text) or any(fragment in text for fragment in private_fragments):
            findings.append(str(path))

    assert not findings, f"Non-public text found in: {', '.join(findings)}"
