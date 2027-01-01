"""Refresh the README layout tables from the Rust architecture registry."""
from pathlib import Path
import re
import sys

root = Path(__file__).resolve().parents[1]
src = root / "crates/llama/src"
names = dict(re.findall(r'(?m)^(\w+)=>"([^"]+)"', (src / "arch.rs").read_text()))
active = set(re.findall(r"Arch::(\w+) => Ok\(CpuGraph::build\)", (src / "dispatch.rs").read_text()))
assert len(names) == 188 and active <= names.keys()
enc = {key for key in active if "BERT" in key or key in {"GEMMA_EMBEDDING","LLAMA_EMBED"}}
heads = {"VLLM_DECISION2"}
diffusion = {"DREAM", "LLADA", "LLADA_MOE", "RND1"}
dec = active - enc - heads - diffusion
pending = names.keys() - active


def table(keys):
    values = sorted(names[k] for k in keys)
    rows = ["| Initial | GGUF architecture names |", "| :---: | :--- |"]
    for initial in sorted({v[0] for v in values}):
        cells = [f"`{v}`" for v in values if v.startswith(initial)]
        rows.append(f"| **{initial.upper()}** | " + " · ".join(cells) + " |")
    return "\n".join(rows)


blocks = []
for title, keys in [("CPU decoders", dec), ("Encoders", enc), ("Option scoring", heads), ("Diffusion", diffusion),
                    ("Recognized names without an execution graph", pending)]:
    blocks.append(f"<details>\n<summary><strong>{title}</strong> · {len(keys)}</summary>\n\n{table(keys)}\n\n</details>")
path = root / "README.md"
text = path.read_text()
start, end = "<!-- layouts -->", "<!-- /layouts -->"
before, rest = text.split(start)
after = rest.split(end)[1]
updated = before + start + "\n" + "\n\n".join(blocks) + "\n" + end + after
for pattern, value in [(r"\d+ decoder layouts", f"{len(dec)} decoder layouts"),
                       (r"\d+ encoder layouts", f"{len(enc)} encoder layouts"),
                       (r"\d+ of \d+", f"{len(active)} of {len(names)}")]:
    updated = re.sub(pattern, value, updated, count=1)
if "--check" in sys.argv:
    if text != updated:
        raise SystemExit("Run python3 xtask/readme.py")
else:
    path.write_text(updated)
