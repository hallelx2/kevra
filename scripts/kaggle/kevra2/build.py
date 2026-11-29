"""Write a pushable copy of the stage 2 kernel with its settings written in (a Kaggle script can't be given
environment variables).

    python scripts/kaggle/kevra2/build.py ~/kevra2_grpo grpo [KEVRA_LIMIT=2000 ...]
    kaggle kernels push -p ~/kevra2_grpo

The kernel is <KAGGLE_USERNAME>/sdm-kevra-s2-<variant>, private, 2 x T4, reading the private datasets sdm-kevra-s2
(the export with interest) and sdm-kevra-w1 (stage 1's weights). Extra KEY=VALUE arguments go into RUN, except
MACHINE=NvidiaTeslaP100 (or another shape the Kaggle CLI knows), which picks the machine instead of 2 x T4. A P100
can't run the flash-linear-attention kernels (the trainer checks and falls back to the pure-torch path), so it is
slower: there the time budget may stop training before one epoch, and the report says so.
"""
import json
import os
import sys

USER = os.environ.get("KAGGLE_USERNAME", "oludelehalleluyah")   # whose Kaggle account runs the kernel

here = os.path.dirname(os.path.abspath(__file__))
out, variant, extra = os.path.expanduser(sys.argv[1]), sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
machine = extra.pop("MACHINE", "NvidiaTeslaT4")
if variant not in ("grpo", "exact"):
    raise SystemExit("variant must be grpo or exact")
os.makedirs(out, exist_ok=True)
src = open(os.path.join(here, "train_kevra2.py")).read()
assert src.count("RUN = {}") == 1
src = src.replace("RUN = {}", f"RUN = {json.dumps({'KEVRA_VARIANT': variant, **extra})}", 1)
open(os.path.join(out, "train_kevra2.py"), "w").write(src)
slug = f"sdm-kevra-s2-{variant}"
json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": "train_kevra2.py", "language": "python",
           "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
           "enable_internet": "true", "machine_shape": machine,
           "dataset_sources": [f"{USER}/sdm-kevra-s2", f"{USER}/sdm-kevra-w1"],
           "competition_sources": [], "kernel_sources": [], "model_sources": []},
          open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
print(f"{slug} written to {out} for {machine} with RUN {{'KEVRA_VARIANT': {variant!r}, **{extra}}}")
