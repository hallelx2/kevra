# Running on Kaggle through the API

The browser notebook drops its session after about forty minutes without input. Batch jobs pushed through the Kaggle CLI run for up to twelve hours with nobody connected, so every run in this project goes through the API, and the laptop can close while it trains.

The CLI needs a token from kaggle.com → Settings → API, saved where `kaggle` reads it (`~/.kaggle/`, mode 600) on the machine that pushes. On the data machine, remove it when the work is done.

## The loop

1. **Data up, private.** A dataset is a folder with a `dataset-metadata.json` (`{"title", "id": "<user>/<slug>", "licenses": [{"name": "other"}]}`).
   ```bash
   kaggle datasets create -p ~/data/kaggle/sdm-kevra -q          # first time
   kaggle datasets version -p ~/data/kaggle/sdm-kevra -m "why" -q  # after a rebuild
   kaggle datasets status <user>/sdm-kevra                         # ready before pushing a kernel that reads it
   ```
   New datasets are private by default. Keep them that way whenever they hold mailbox rows.
2. **Script up.** A kernel folder holds the script and `kernel-metadata.json` (id, `code_file`, `kernel_type: script`, `is_private`, `enable_gpu`, `machine_shape`, `dataset_sources`). `kaggle kernels push -p <folder>` starts a new version. The scripts pip-install what Kaggle's image lacks and pull model weights over Kaggle's own connection.
3. **Watch.** `kaggle kernels status <user>/<slug>` reports queued, running, complete or error. Poll it from a background loop every few minutes, and Kaggle also emails when a run ends.
4. **Results down.** `kaggle kernels output <user>/<slug> -p ~/<run>_out` fetches everything the script wrote to `/kaggle/working`: predictions, `metrics.json`, `report.md`, weights, the log.
5. **Clean up.** Once outputs are saved, `kaggle kernels delete` the versions that read mailbox rows and `kaggle datasets delete` the datasets.

## Limits that bite

- **Two batch GPU sessions at once**, and a queued push counts. A third push fails with "Maximum batch GPU session count of 2 reached".
- **No cancel.** Deleting the kernel stops it and discards its output.
- **The log is empty until the run ends.** The trainers write progress into their output files, so a finished run explains itself.
- **The machine shape is a request.** Pushes that asked for a P100 have run on 2 x T4, so read the GPU from the run's own report.
- **Session time ends the run, saved or not.** The trainers measure scoring speed after a warm-up and stop training with that time plus 30% left (`KEVRA_HOURS`), checkpoint every 45 minutes, and resume from a checkpoint attached as a dataset (`KEVRA_RESUME`).
- **No environment variables.** Settings are written into the script before the push (`scripts/kaggle/kevra2/build.py`, `scripts/kaggle/xgb_holdout/build.py`).
- **T4s report bf16 support they only emulate.** The trainers use fp16 with loss scaling below compute capability 8.0.
- **Weekly GPU quota.** A full Kevra run is four to six and a half hours of it, so probe with `KEVRA_LIMIT` first and size the run from the measured rows per second.
