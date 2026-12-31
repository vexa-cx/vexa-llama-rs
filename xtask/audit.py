"""Compare the source map and executable architecture fixture lists."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
llama = root / "crates/llama"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def paths(markdown):
    rows = re.findall(r"^\| `([^`]+)` \|", markdown, re.M)
    require(rows and len(rows) == len(set(rows)), "Empty or duplicate map entries")
    return set(rows)


def fixtures(file, function):
    text = (llama / "tests" / file).read_text()
    return text.split("fn " + function + "()", 1)[1].split(" in [", 1)[1].split("] {", 1)[0]


if len(sys.argv) != 2:
    raise SystemExit("usage: python3 xtask/audit.py ../llama.cpp-1.2.0")
fresh = subprocess.check_output(
    ["cargo", "run", "--locked", "--offline", "--quiet", "-p", "vexa-xtask", "--",
     str(Path(sys.argv[1]).resolve())], cwd=root, text=True)
mapped = paths((root / "MAP.md").read_text())
delta = mapped ^ paths(fresh)
require(not delta, f"Source map differs: {sorted(delta)}")
dispatch = (llama / "src/dispatch.rs").read_text()
active = re.findall(r"Arch::(\w+) => Ok\(CpuGraph::build\)", dispatch)
pending = re.findall(r'Arch::(\w+) => Err\(Error::Arch\("graph not ported: \1"', dispatch)
require(len(set(active + pending)) == len(active + pending) == 188, "Check dispatch arms")
dec = re.findall(r"\b[A-Z][A-Z_0-9]+\b", fixtures("layouts.rs", "grouped_query_forward"))
enc = re.findall(r'\(([A-Z][A-Z_0-9]+), "', fixtures("encoders.rs", "encoder_layouts"))
layouts = (llama / "tests/layouts.rs").read_text().split("fn dense_variants()", 1)[1]
if "(GEMMA_EMBEDDING," in layouts and "c.encode(&b)?" in layouts:
    enc.append("GEMMA_EMBEDDING")
if "(LLAMA_EMBED," in layouts and "c.encode(&b)?" in layouts:
    enc.append("LLAMA_EMBED")
decision = layouts.split("fn decision_head()", 1)[1].split("#[test]", 1)[0]
heads = ["VLLM_DECISION2"] if "VLLM_DECISION2" in decision and ".decision_scores(" in decision else []
diffusion = re.findall(r"\b[A-Z][A-Z_0-9]+\b", fixtures("layouts.rs", "diffusion_forward"))
require(Counter(active) == Counter(dec + enc + heads + diffusion),
        f"Check duplicate or missing fixtures: {sorted(set(active) ^ set(dec + enc + heads + diffusion))}")
print(f"{len(mapped)} source paths, {len(dec)} decoders, {len(enc)} encoders, scoring heads {len(heads)}, diffusion {len(diffusion)}, "
      f"{len(pending)} pending graphs")
