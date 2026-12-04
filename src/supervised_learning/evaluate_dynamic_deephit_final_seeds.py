"""
Functions for evaluate_dynamic_deephit_final_seeds.ipynb.

Runs inference and analysis for the 5 final Dynamic-DeepHit seeds, for both
variants (actions included in the input / actions omitted). Heavy lifting
(health score, entropy, plotting) is reused from predict.py, and inference
windows are built with the training DynamicDeepHitTransformerDataset;
this module handles inference, a corrected bootstrap, cross-seed reward
agreement, the seed-averaged health score and the vaso-onset event study.

Run discovery, configuration and model loading come from the shared analysis
framework in src/rl/analysis, where dynamic_deephit is a built-in family
(runs.py: discovery and data identity; models.py: loader; data.py: prediction
file names and the ensemble reader):

  study  = make_ddh_study({"with_actions": dir_a, "without_actions": dir_b})
  models = load_ddh_models(study)          # {variant: {seed: LoadedModel}}
  m = models["with_actions"][0]
  m.network               the TransformerDeepHitMulti network (eval mode)
  m.config_manager        the run's config, prepared for this machine, experiment_dir = run folder
  m.record.hyperparams    saved hyperparameters (results.json); m.seed from the same place

Every function below that takes `models` accepts one variant's {seed: LoadedModel}
dict (or a list of LoadedModels).

Place in src/supervised_learning/ (next to predict.py).
"""
import os
import gc
import json
import time
from datetime import datetime
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy import stats

from ..data.data_processor_for_shards import ShardProcessor
from .training import create_processor_from_shards
from ..rl.replay_buffer import DynamicDeepHitTransformerDataset
from . import predict as ddh_predict
from ..rl.analysis.runs import DDH_FAMILY, Study, make_study
from ..rl.analysis import model_locations as loc
from ..rl.analysis.models import LoadedModel, load_study_models
from ..rl.analysis.data import (  # noqa: F401  (re-exported for the notebook)
    ddh_prediction_path as prediction_path, is_ensemble_file, load_ensemble_health_score,
    ddh_dataset_path as dataset_filepath, load_ddh_dataset as load_dataset, load_ddh_datasets as load_datasets,
)
from .dynamic_deephit_evaluation import (
    calculate_c_index, calculate_c_index_fast, calculate_brier_score, calculate_roc_and_prc, calculate_all_bin_ece,
)

VARIANTS = {"with_actions": True, "without_actions": False}


def _as_bool(x):
    return str(x).strip().lower() == "true"


def make_ddh_study(variant_dirs, name="ddh", strict=True) -> Study:
    """
    Study of DDH runs grouped by variant. variant_dirs: {"with_actions": dir, "without_actions": dir};
    each dir is searched recursively for run folders. Checks (printed): seeds unique, same
    seed set in both variants, hyperparameters identical within a variant, and only
    include_actions_in_state differing between variants. Each group's label must agree
    with its runs' include_actions_in_state.
    """
    study = make_study(variant_dirs, family=DDH_FAMILY, name=name)
    for (variant,), seed, rec in study.items():
        if variant in VARIANTS and _as_bool(rec.hyperparams.get("include_actions_in_state")) != VARIANTS[variant]:
            raise ValueError(f"{rec.label}: in group {variant!r} but include_actions_in_state="
                             f"{rec.hyperparams.get('include_actions_in_state')!r}")
    # actions_shift may also differ between variants: it only controls final-row masking of the
    # action columns, which the training Dataset removes entirely when include_actions_in_state
    # is 'False', so it has no effect on the action-free runs. It is still checked within each variant.
    study.check(expected_between=("_group", "include_actions_in_state", "actions_shift"), strict=strict)
    return study


def load_ddh_models(study: Study, device=None, verbose=True):
    """{variant: {seed: LoadedModel}} for every run in a study from make_ddh_study."""
    return {key[0]: seeds for key, seeds in load_study_models(study, device=device, verbose=verbose).items()}


def _seed_models(models):
    """[(seed, LoadedModel)] sorted by seed, from {seed: LoadedModel} or a list of LoadedModels."""
    items = list(models.items()) if isinstance(models, dict) else [(m.seed, m) for m in models]
    seeds = [s for s, _ in items]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds: {seeds}")
    for s, m in items:
        if m.seed != s:
            raise ValueError(f"model keyed as seed {s} records seed {m.seed} ({m.record.run_dir})")
    return sorted(items, key=lambda kv: kv[0])


def _net(m: LoadedModel):
    if m.network is None:
        raise ValueError(f"{m.record.label} is not a Dynamic-DeepHit model")
    return m.network


# ----------------------------------------------------------------------------
# Inference inputs: reuse the training Dataset so preprocessing is identical
# ----------------------------------------------------------------------------
_REQUIRED_KEYS = ("trajectories", "feature_names", "stay_ids", "event", "index_ptr",
                  "time_to_event", "time_to_event_raw", "physiological_feature_ind",
                  "physiological_feature_type", "response_zero_ind", "carry_forward_ind")
_EXCLUDE_ON_SAVE = ["trajectories", "time_to_event_raw", "time_to_event"]


def _dataset_dict(data):
    """Accept either a processor (with .dynamic_deephit_dataset) or the dict itself."""
    ddd = data.dynamic_deephit_dataset if hasattr(data, "dynamic_deephit_dataset") else data
    missing = [k for k in _REQUIRED_KEYS if k not in ddd]
    if missing:
        raise KeyError(f"Loaded data is missing keys the training Dataset needs: {missing}")
    return ddd


def build_inference_dataset(config_manager, data, split):
    """DynamicDeepHitTransformerDataset over already-loaded data, in deterministic order.

    data: the loaded split (from load_dataset, or a processor). It is not
    modified. Reusing the training Dataset guarantees inference windows are
    built exactly as in training: action columns removed when
    include_actions_in_state is 'False', final-row masking governed by
    actions_shift, first-step padding and the local-time feature. The Dataset
    normally samples random window ends each epoch; here every row is used once,
    in order, so item i is the window ending at row i.
    """
    if not hasattr(config_manager, "include_actions_in_state"):
        raise AttributeError("config_manager has no include_actions_in_state attribute; "
                             "the training Dataset needs it to decide whether to drop actions.")
    wrapper = SimpleNamespace(dynamic_deephit_dataset=_dataset_dict(data), split=split)
    dataset = DynamicDeepHitTransformerDataset(wrapper, config_manager)
    dataset.window_end_indices = torch.arange(dataset.n_windows)
    dataset.n_samples = dataset.n_windows
    return dataset


def check_inputs(model, config_manager, dataset, action_names=None):
    """Input width must match the model; action features absent iff include_actions_in_state == 'False'."""
    n_inputs = len(dataset.feature_names) + 1          # + local-time feature
    if n_inputs != model.feature_dim:
        raise ValueError(f"Dataset gives {n_inputs} input features but the model expects {model.feature_dim}")
    actions_in_state = str(config_manager.include_actions_in_state).strip().lower() == "true"
    if action_names is None:
        action_names = config_manager.training_config.get("actions") or []
    found = [f for f in dataset.feature_names if any(f.startswith(a) for a in action_names)]
    if actions_in_state and not found:
        raise ValueError("include_actions_in_state is True but no action features are in the inputs")
    if not actions_in_state and found:
        raise ValueError(f"include_actions_in_state is False but action features remain: {found}")
    return found


def check_action_features(m: LoadedModel, data, split="test"):
    """Standalone input check for one LoadedModel, printing what the model actually receives."""
    config_manager = m.config_manager
    dataset = build_inference_dataset(config_manager, data, split)
    found = check_inputs(_net(m), config_manager, dataset)
    print(f"include_actions_in_state={config_manager.include_actions_in_state!r}, "
          f"actions_shift={dataset.actions_shift}, inputs={len(dataset.feature_names) + 1}, "
          f"action-derived features: {found}")
    del dataset
    gc.collect()
    return found


def _input_settings(config_manager):
    tc = config_manager.training_config
    return (str(config_manager.include_actions_in_state), tc.get("actions_shift", False),
            tc["window_length"], str(tc.get("actions")), tc.get("shuffle_inputs", False))


# ----------------------------------------------------------------------------
# Predictions (using the already-loaded models and data)
# ----------------------------------------------------------------------------
def _row_starts(dataset, device):
    """For every row, the row index where its stay starts."""
    index_ptr = dataset.index_ptr
    lengths = index_ptr[1:] - index_ptr[:-1]
    return torch.repeat_interleave(index_ptr[:-1], lengths).to(device)


def build_windows(dataset, trajectories, row_starts, ends):
    """Vectorised equivalent of DynamicDeepHitTransformerDataset.__getitem__ for a batch of window ends.

    Padding by repeating a stay's first timestep is the same as clamping each
    window's row indices to the stay start, so a whole batch is one gather.
    Applies the same final-row masking (only when actions_shift is False) and
    the same local-time feature as the Dataset.

    trajectories: dataset.trajectories (actions already dropped if applicable), on the target device.
    row_starts:   from _row_starts, same device. ends: (B,) long tensor of window-end rows.
    Returns (B, window_length, n_features + 1).
    """
    W = dataset.window_length
    device = trajectories.device
    k = torch.arange(W, device=device)
    starts = row_starts[ends]
    idx = torch.maximum(ends[:, None] - (W - 1) + k[None, :], starts[:, None])   # (B, W)
    x = trajectories[idx]                                                       # (B, W, F), a new tensor

    if not dataset.actions_shift:
        zero_ind = list(dataset.response_zero_ind)
        cf_ind = list(dataset.carry_forward_ind)
        if len(zero_ind) > 0:
            x[:, -1, zero_ind] = 0.0
        if len(cf_ind) > 0:
            x[:, -1, cf_ind] = x[:, -2, cf_ind]

    pad = (W - (ends - starts + 1)).clamp(min=0)                                # padded steps per window
    local_time = torch.maximum(k[None, :], pad[:, None]).float() / (W - 1)       # (B, W)
    return torch.cat([x, local_time.unsqueeze(-1)], dim=-1)


def verify_windows(dataset, trajectories, row_starts, n_check=256, rng_seed=0):
    """Check build_windows against the Dataset's own __getitem__ on a sample of rows.

    Samples include each checked stay's first rows (where padding applies) and
    random rows. Raises if any window differs.
    """
    rng = np.random.default_rng(rng_seed)
    index_ptr = dataset.index_ptr.numpy()
    stays = rng.choice(len(index_ptr) - 1, size=min(n_check // 4, len(index_ptr) - 1), replace=False)
    first_rows = np.concatenate([np.arange(index_ptr[i], min(index_ptr[i] + 3, index_ptr[i + 1])) for i in stays])
    random_rows = rng.choice(dataset.n_windows, size=n_check, replace=False)
    rows = np.unique(np.concatenate([first_rows, random_rows]))

    ends = torch.as_tensor(rows, dtype=torch.long, device=trajectories.device)
    fast = build_windows(dataset, trajectories, row_starts, ends).cpu()
    for j, r in enumerate(rows):
        ref = dataset[int(r)]["features"]          # window_end_indices = arange, so item r ends at row r
        if not torch.allclose(fast[j], ref, atol=1e-6):
            raise AssertionError(f"Vectorised window differs from Dataset.__getitem__ at row {r}")
    print(f"  verified {len(rows)} windows against Dataset.__getitem__")


@torch.no_grad()
def _predict_dataset(model, dataset, trajectories, row_starts, batch_size):
    """Final-timestep risk logits (N, n_risks, n_bins) and latents (N, d_model) for every window."""
    device = trajectories.device
    model.eval()
    n = dataset.n_windows
    logits_out = np.empty((n, model.num_targets, model.num_time_bins), dtype=np.float32)
    latents_out = np.empty((n, model.d_model), dtype=np.float32)
    for pos in range(0, n, batch_size):
        ends = torch.arange(pos, min(pos + batch_size, n), device=device)
        features = build_windows(dataset, trajectories, row_starts, ends)
        risk_logits, _, output = model(features, padding_mask=None)
        logits = torch.stack([l[:, -1, :] for l in risk_logits], dim=1)
        if torch.isnan(logits).any() or torch.isnan(output).any():
            raise ValueError(f"NaNs in model outputs for rows {pos}-{pos + len(ends)}")
        logits_out[pos:pos + len(ends)] = logits.float().cpu().numpy()
        latents_out[pos:pos + len(ends)] = output.float().cpu().numpy()
    return logits_out, latents_out


def _save_predictions(data, path, logits, latents):
    """Save in the same h5 format as predict.inference_loop, without touching the loaded data."""
    ddd = _dataset_dict(data)
    to_save = {k: v for k, v in ddd.items() if k not in _EXCLUDE_ON_SAVE}   # shallow copy
    logits_t = torch.from_numpy(logits)
    to_save["predictions"] = logits
    to_save["entropy"] = ddh_predict.calculate_prediction_entropy(logits_t).cpu().numpy()
    to_save["health_score"] = ddh_predict.calculate_comprehensive_health_score(logits_t).cpu().numpy()
    to_save["model_outputs"] = latents
    ShardProcessor.dynamic_deephit_dataset_to_h5(
        SimpleNamespace(dynamic_deephit_dataset=to_save), path, keys_to_exclude=_EXCLUDE_ON_SAVE)


def run_predictions(models, data_by_split, splits=("train", "val", "test"),
                    batch_size=1024, overwrite=False, n_verify=256):
    """Predict every split for every loaded model, using data that is already in memory.

    models: ONE variant's {seed: LoadedModel}.
    data_by_split: {split: loaded data} (e.g. from load_datasets).

    For each split, the training Dataset is built once (its constructor handles
    action removal and masking settings) and shared by all seeds, which must have
    identical input settings. Windows are then built in vectorised batches on the
    model's device and checked against Dataset.__getitem__ on a sample of rows.
    Each seed's predictions are written to <run folder>/<split>_predictions.h5
    and freed. The loaded data is not modified. Existing files are skipped
    unless overwrite=True.
    """
    items = _seed_models(models)
    settings = {_input_settings(m.config_manager) for _, m in items}
    if len(settings) != 1:
        raise ValueError(f"Seeds have different input settings, cannot share a Dataset: {settings}")
    device = next(_net(items[0][1]).parameters()).device

    for split in splits:
        todo = [(s, m) for s, m in items
                if overwrite or not os.path.exists(prediction_path(m.config_manager.experiment_dir, split))]
        if not todo:
            print(f"{split}: all seeds already done, skipping")
            continue
        dataset = build_inference_dataset(todo[0][1].config_manager, data_by_split[split], split)
        trajectories = dataset.trajectories.to(device)
        row_starts = _row_starts(dataset, device)
        print(f"{split}: {dataset.n_windows} windows, {len(dataset.feature_names) + 1} inputs, "
              f"actions_shift={dataset.actions_shift}")
        if n_verify:
            verify_windows(dataset, trajectories, row_starts, n_check=n_verify)

        for seed, m in todo:
            config_manager = m.config_manager
            check_inputs(_net(m), config_manager, dataset)
            logits, latents = _predict_dataset(_net(m), dataset, trajectories, row_starts, batch_size)
            path = prediction_path(config_manager.experiment_dir, split)
            _save_predictions(data_by_split[split], path, logits, latents)
            print(f"  seed {seed}: saved to {path}")
            del logits, latents
            gc.collect()

        del dataset, trajectories, row_starts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_test_predictions(models, keys_to_exclude=("compressed_latents", "model_outputs")):
    """Load each seed's saved test predictions: {seed: predictions_dict}.

    Latents ('model_outputs') are excluded by default since the analyses only
    need the risk logits and health score; pass keys_to_exclude=("compressed_latents",)
    to keep them (e.g. for latent probes).
    """
    out = {}
    for seed, m in _seed_models(models):
        path = prediction_path(m.config_manager.experiment_dir, "test")
        if not os.path.exists(path):
            raise FileNotFoundError(f"No test predictions for seed {seed}: {path} (run run_predictions first)")
        out[seed] = ShardProcessor.load_dynamic_deephit_predictions_from_h5(
            path, keys_to_exclude=list(keys_to_exclude))
    return out


def check_alignment(predictions, dataset):
    if not np.array_equal(predictions["index_ptr"], dataset["index_ptr"]):
        raise ValueError("index_ptr of predictions and dataset differ.")
    if predictions["predictions"].shape[0] != dataset["trajectories"].shape[0]:
        raise ValueError("Row counts of predictions and dataset differ.")


# ----------------------------------------------------------------------------
# Bootstrap (corrected version of predict.bootstrap_evaluation)
# ----------------------------------------------------------------------------
def _to_py(results):
    return {k: v.item() if isinstance(v, torch.Tensor) and v.numel() == 1
            else (v.cpu().numpy() if isinstance(v, torch.Tensor) else v)
            for k, v in results.items()}


def bootstrap_evaluation_all_samples(predictions, dataset, n_bootstrap_samples=100,
                                     resample_unit="stay", c_index_max_rows=10000,
                                     rng_seed=0, save_dir=None, overwrite=False,
                                     metrics=("c_index", "brier_score", "roc_prc", "ece"),
                                     progress=True, desc=None, fast_c_index=True, max_rows=None):
    """Bootstrap that keeps every sample.

    Differences from predict.bootstrap_evaluation:
      - all samples are returned/saved (the original saves only the last one);
      - the C-index is computed on the bootstrap sample (the original drew its
        C-index rows from the full set, independent of the bootstrap sample);
      - resample_unit="stay" resamples whole stays, since hourly rows within a
        stay are strongly correlated; "timestep" reproduces the original scheme;
      - time_to_event/event come from the dataset file, because they are
        excluded when predictions are saved to h5.
    metrics selects which of c_index, brier_score, roc_prc, ece to compute (each is cached in its own
    file); progress shows a bar with the time spent per metric, to see which one dominates.
    fast_c_index=True uses calculate_c_index_fast (exact, same value as calculate_c_index on the same rows,
    about 1000x faster) on ALL rows of the bootstrap sample; False reproduces the original, which compares
    every pair among at most c_index_max_rows randomly drawn rows (about 2.5 s per sample at 10k rows).
    max_rows: after resampling stays, keep a random subset of this many rows (without replacement) and compute
    every metric on it. Cost is roughly proportional to the rows, so this is what makes a bootstrap over a
    million-row test set feasible. The rows are a uniform draw from the resampled rows, so pooled metrics
    stay unbiased; the bootstrap interval is slightly wider because it now also includes this row-sampling
    noise. None keeps every row.
    """
    names = list(metrics)
    paths = {n: os.path.join(save_dir, f"{n}_bootstrap_samples_{resample_unit}.json")
             for n in names} if save_dir else {}
    if paths and not overwrite and all(os.path.exists(p) for p in paths.values()):
        return {n: json.load(open(paths[n])) for n in names}

    check_alignment(predictions, dataset)
    logits = torch.from_numpy(np.asarray(predictions["predictions"]))
    index_ptr = np.asarray(dataset["index_ptr"])
    lengths = np.diff(index_ptr)
    time_to_event = torch.from_numpy(np.asarray(dataset["time_to_event"]))
    event_label = torch.from_numpy(np.repeat(np.asarray(dataset["event"]), lengths).astype(np.int32))
    stay_rows = [np.arange(index_ptr[i], index_ptr[i + 1]) for i in range(len(lengths))]

    rng = np.random.default_rng(rng_seed)
    samples = {n: [] for n in names}
    spent = {n: 0.0 for n in names}
    calls = {
        "c_index": (lambda lg, tt, ev, rw, cr: calculate_c_index_fast(lg[rw], tt[rw], ev[rw])) if fast_c_index
        else (lambda lg, tt, ev, rw, cr: calculate_c_index(lg[cr], tt[cr], ev[cr], random_sample=True)),
        "brier_score": lambda lg, tt, ev, rw, cr: calculate_brier_score(lg[rw], tt[rw], ev[rw]),
        "roc_prc": lambda lg, tt, ev, rw, cr: calculate_roc_and_prc(lg[rw], tt[rw], ev[rw]),
        "ece": lambda lg, tt, ev, rw, cr: calculate_all_bin_ece(lg[rw].numpy(), tt[rw].numpy(), ev[rw].numpy()),
    }
    unknown = set(names) - set(calls)
    if unknown:
        raise ValueError(f"unknown metrics {sorted(unknown)}")
    bar = tqdm(range(n_bootstrap_samples), desc=desc or "bootstrap", disable=not progress, leave=False)
    for _ in bar:
        if resample_unit == "stay":
            stays = rng.choice(len(stay_rows), size=len(stay_rows), replace=True)
            rows = np.concatenate([stay_rows[s] for s in stays])
        elif resample_unit == "timestep":
            rows = rng.choice(logits.shape[0], size=logits.shape[0], replace=True)
        else:
            raise ValueError(resample_unit)
        if max_rows and len(rows) > max_rows:
            rows = rows[rng.choice(len(rows), max_rows, replace=False)]
        c_rows = rows if len(rows) <= c_index_max_rows else rng.choice(rows, c_index_max_rows, replace=False)
        for n in names:
            t0 = time.perf_counter()
            samples[n].append(_to_py(calls[n](logits, time_to_event, event_label, rows, c_rows)))
            spent[n] += time.perf_counter() - t0
        bar.set_postfix({n: f"{t:.0f}s" for n, t in spent.items()})
    if progress:
        print(f"{desc or 'bootstrap'}: seconds per sample " + ", ".join(f"{n} {t / n_bootstrap_samples:.2f}" for n, t in spent.items()))

    samples = {n: ddh_predict._to_jsonable(v) for n, v in samples.items()}
    for n, p in paths.items():
        with open(p, "w") as f:
            json.dump(samples[n], f, indent=2)
    return samples


def _flatten_scalars(d, prefix=""):
    """Yield (key_path, float) for every scalar in a nested dict; arrays are skipped."""
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from _flatten_scalars(v, prefix=f"{key}.")
        elif isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
            yield key, float(v)
        elif isinstance(v, (list, np.ndarray)) and np.size(v) == 1:
            yield key, float(np.asarray(v).ravel()[0])


def summarise_bootstrap(boot_by_model):
    """boot_by_model: {(variant, seed): samples}. Returns (long_df, summary_df).

    summary_df per variant/metric: mean and SD of the per-seed means (between-seed
    spread) and the 2.5/97.5 percentiles of all pooled samples.
    """
    rows = []
    for (variant, seed), samples in boot_by_model.items():
        for metric, sample_list in samples.items():
            for i, sample in enumerate(sample_list):
                for key, value in _flatten_scalars(sample):
                    rows.append(dict(variant=variant, seed=seed, metric=f"{metric}.{key}",
                                     sample=i, value=value))
    long_df = pd.DataFrame(rows)
    per_seed = long_df.groupby(["variant", "metric", "seed"])["value"].mean().reset_index()
    between = per_seed.groupby(["variant", "metric"])["value"].agg(
        seed_mean="mean", seed_sd="std", n_seeds="count")
    pooled = long_df.groupby(["variant", "metric"])["value"].quantile([0.025, 0.975]).unstack()
    pooled.columns = ["pooled_ci_low", "pooled_ci_high"]
    return long_df, between.join(pooled).reset_index()


# ----------------------------------------------------------------------------
# Health score / reward across seeds
# ----------------------------------------------------------------------------
def within_stay_reward(health_score, index_ptr):
    """r_t = HS_{t+1} - HS_t within stays (boundary differences removed)."""
    diffs = np.diff(health_score)
    valid = np.ones(len(diffs), dtype=bool)
    valid[np.asarray(index_ptr)[1:-1] - 1] = False
    return diffs[valid]


def pairwise_agreement(series_by_model):
    """Pearson and Spearman correlation matrices between models' series."""
    keys = list(series_by_model)
    labels = [f"{k[0]}:{k[1]}" if isinstance(k, tuple) else str(k) for k in keys]
    n = len(keys)
    pearson, spearman = np.eye(n), np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = series_by_model[keys[i]], series_by_model[keys[j]]
            pearson[i, j] = pearson[j, i] = stats.pearsonr(a, b)[0]
            spearman[i, j] = spearman[j, i] = stats.spearmanr(a, b)[0]
    return (pd.DataFrame(pearson, index=labels, columns=labels),
            pd.DataFrame(spearman, index=labels, columns=labels))


def plot_agreement(corr_df, title, save_path=None):
    fig, ax = plt.subplots(figsize=(0.6 * len(corr_df) + 3, 0.6 * len(corr_df) + 2))
    im = ax.imshow(corr_df.values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(corr_df)), corr_df.columns, rotation=90)
    ax.set_yticks(range(len(corr_df)), corr_df.index)
    for i in range(len(corr_df)):
        for j in range(len(corr_df)):
            ax.text(j, i, f"{corr_df.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if corr_df.values[i, j] < 0.6 else "black", fontsize=7)
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


# ----------------------------------------------------------------------------
# Agreement across seeds and the seed-averaged (ensemble) health score
# ----------------------------------------------------------------------------
_HS_ONLY_EXCLUDE = ("compressed_latents", "model_outputs", "predictions", "entropy")


def load_health_scores(models, split):
    """Health score of every seed for one split, loading nothing heavy.

    models: ONE variant's {seed: LoadedModel}.
    Returns (hs_by_seed {seed: (N,) array}, meta) where meta is the first seed's
    loaded dict minus the per-model keys (stay_ids, index_ptr, event, ...).
    Raises if stays or row counts differ between seeds.
    """
    hs_by_seed, meta = {}, None
    for seed, m in _seed_models(models):
        path = prediction_path(m.config_manager.experiment_dir, split)
        preds = ShardProcessor.load_dynamic_deephit_predictions_from_h5(
            path, keys_to_exclude=list(_HS_ONLY_EXCLUDE))
        if meta is None:
            meta = {k: v for k, v in preds.items() if k != "health_score"}
        else:
            for key in ("index_ptr", "stay_ids"):
                if not np.array_equal(np.asarray(preds[key]), np.asarray(meta[key])):
                    raise ValueError(f"{key} differs between seeds ({split}, seed {seed})")
        hs_by_seed[seed] = np.asarray(preds["health_score"], dtype=np.float64)
        del preds
    return dict(sorted(hs_by_seed.items())), meta


def _demean_within_stays(x, index_ptr):
    lengths = np.diff(index_ptr)
    stay_means = np.add.reduceat(x, index_ptr[:-1]) / lengths
    return x - np.repeat(stay_means, lengths)


def _mean_offdiag(m):
    m = np.asarray(m)
    return m[~np.eye(len(m), dtype=bool)].mean()


def seed_agreement_summary(hs_by_seed, index_ptr):
    """How similar the seeds' health scores and rewards are.

    Pooled health-score correlation is dominated by differences between
    patients; the within-stay and reward rows measure agreement on the
    hour-to-hour changes the RL agent actually receives.
    Returns a one-column DataFrame of metrics.
    """
    index_ptr = np.asarray(index_ptr)
    seeds = list(hs_by_seed)
    hs = np.stack([hs_by_seed[s] for s in seeds])                    # (S, N)
    rewards = np.stack([within_stay_reward(h, index_ptr) for h in hs])
    hs_within = np.stack([_demean_within_stays(h, index_ptr) for h in hs])

    across_seed_sd = hs.std(axis=0, ddof=1)
    nonzero = np.all(rewards != 0, axis=0)
    signs = np.sign(rewards[:, nonzero])
    all_same_sign = np.mean(np.all(signs == signs[0], axis=0))

    # each seed's reward vs the mean of the OTHER seeds (avoids self-inflation)
    loo = [stats.pearsonr(rewards[i], np.delete(rewards, i, axis=0).mean(axis=0))[0]
           for i in range(len(seeds))]

    out = {
        "n_seeds": len(seeds),
        "n_rows": hs.shape[1],
        "health_score_pearson_mean": _mean_offdiag(np.corrcoef(hs)),
        "health_score_pearson_min": np.corrcoef(hs)[~np.eye(len(seeds), dtype=bool)].min(),
        "health_score_within_stay_pearson_mean": _mean_offdiag(np.corrcoef(hs_within)),
        "reward_pearson_mean": _mean_offdiag(np.corrcoef(rewards)),
        "reward_pearson_min": np.corrcoef(rewards)[~np.eye(len(seeds), dtype=bool)].min(),
        "reward_vs_other_seeds_mean_pearson": float(np.mean(loo)),
        "reward_all_seeds_same_sign": float(all_same_sign),
        "health_score_sd_between_rows": hs.mean(axis=0).std(),
        "health_score_mean_across_seed_sd": across_seed_sd.mean(),
        "health_score_p95_across_seed_sd": np.percentile(across_seed_sd, 95),
        "share_of_variance_from_seed": (hs.var(axis=0, ddof=1).mean()
                                        / hs.reshape(-1).var(ddof=1)),
        "reward_sd_single_seed_mean": rewards.std(axis=1).mean(),
        "reward_sd_ensemble": rewards.mean(axis=0).std(),
    }
    return pd.DataFrame.from_dict(out, orient="index", columns=["value"])


def plot_seed_trajectories(hs_by_seed, meta, dataset=None, ensemble=None, n_stays=6, rng_seed=0, save_path=None):
    """Health score of every seed, plus the seed mean, for a few random stays.

    Outcomes come from `dataset` (e.g. datasets["test"]), since prediction
    files don't store them; its stay_ids must match the predictions. Without a
    dataset, stays are sampled without regard to outcome.

    ensemble: optional dict from load_ensemble_health_score. If given, the saved
    seed-averaged score (with a +/-1 SD band) is drawn instead of a mean computed
    here, after checking it matches the seeds' own scores.
    """
    rng = np.random.default_rng(rng_seed)
    index_ptr = np.asarray(meta["index_ptr"])
    n_total = len(index_ptr) - 1

    events = None
    if dataset is not None:
        ddd = _dataset_dict(dataset)
        if not np.array_equal(np.asarray(ddd["stay_ids"]), np.asarray(meta["stay_ids"])):
            raise ValueError("stay_ids of the dataset and the predictions differ")
        events = np.asarray(ddd["event"])
    elif "event" in meta:
        events = np.asarray(meta["event"])

    if ensemble is not None:
        if not np.array_equal(np.asarray(ensemble["stay_ids"]), np.asarray(meta["stay_ids"])):
            raise ValueError("stay_ids of the ensemble file and the predictions differ")
        ens_seeds = list(ensemble["seeds"])
        if sorted(ens_seeds) != sorted(hs_by_seed):
            raise ValueError(f"Ensemble averaged seeds {ens_seeds}, predictions have {list(hs_by_seed)}")
        recomputed = np.mean([hs_by_seed[s] for s in ens_seeds], axis=0)
        if not np.allclose(recomputed, ensemble["health_score"], atol=1e-3):
            raise ValueError("Saved ensemble health_score does not match the mean of the seeds' scores")

    if events is not None:
        deaths, survivors = np.flatnonzero(events == 1), np.flatnonzero(events == 0)
        k = n_stays // 2
        stays = np.concatenate([rng.choice(deaths, min(k, len(deaths)), replace=False),
                                rng.choice(survivors, min(n_stays - k, len(survivors)), replace=False)])
    else:
        stays = rng.choice(n_total, size=min(n_stays, n_total), replace=False)

    ncols = 3
    nrows = int(np.ceil(len(stays) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.2 * nrows), squeeze=False)
    for ax, stay in zip(axes.ravel(), stays):
        a, b = index_ptr[stay], index_ptr[stay + 1]
        hours = np.arange(b - a)
        seed_curves = np.stack([hs[a:b] for hs in hs_by_seed.values()])
        for seed, curve in zip(hs_by_seed, seed_curves):
            ax.plot(hours, curve, lw=0.8, alpha=0.6, label=f"seed {seed}")
        if ensemble is not None:
            ens_mean = np.asarray(ensemble["health_score"][a:b])
            ens_sd = np.asarray(ensemble["health_score_sd"][a:b])
            ax.fill_between(hours, ens_mean - ens_sd, ens_mean + ens_sd, color="k", alpha=0.15, lw=0)
            ax.plot(hours, ens_mean, color="k", lw=2, label="ensemble (saved)")
        else:
            ax.plot(hours, seed_curves.mean(axis=0), color="k", lw=2, label="mean")
        outcome = "" if events is None else (" (died)" if events[stay] == 1 else " (survived)")
        ax.set_title(f"stay {meta['stay_ids'][stay]}{outcome}")
        ax.set_xlabel("Hour of stay")
        ax.set_ylabel("Health score")
    for ax in axes.ravel()[len(stays):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def ensemble_dir(models):
    """The job folder holding all seeds' run folders (and config_manager.pkl).

    Raises if the seeds do not all sit in the same parent folder.
    """
    parents = {os.path.dirname(os.path.normpath(m.record.run_dir)) for _, m in _seed_models(models)}
    if len(parents) != 1:
        raise ValueError(f"Seeds are not in a single job folder: {sorted(parents)}")
    return parents.pop()


def build_ensemble_health_score(models, split, data, out_dir=None, overwrite=False):
    """Average the seeds' health scores for one split and save for RL training.

    data: the loaded dataset for this split (e.g. datasets[split]); supplies
    feature_names and event, which prediction files do not return.

    Written with h5py to <out_dir>/<split>_predictions.h5 using the same dataset
    names/dtypes as ShardProcessor.dynamic_deephit_dataset_to_h5 for the shared
    keys (feature_names, stay_ids, index_ptr, carry_forward_ind, response_zero_ind),
    plus event and:
      health_score        mean across seeds  -> the shared reward source
      health_score_sd     across-seed SD
      health_score_seeds  (N, n_seeds) per-seed scores, columns in the order of the 'seeds' attribute
    No latents are included: RL states still come from each seed's own file.
    The format is documented in src/rl/analysis/data.py, whose load_ensemble_health_score
    (used by analysis and RL training) reads the file back as a check.
    ensemble_info.json records which runs were averaged.

    out_dir defaults to the job folder that holds the seeds' run folders and
    config_manager.pkl (see ensemble_dir).
    """
    if out_dir is None:
        out_dir = ensemble_dir(models)
    os.makedirs(out_dir, exist_ok=True)
    path = prediction_path(out_dir, split)
    if os.path.exists(path) and not overwrite:
        if is_ensemble_file(path):
            print(f"{split}: ensemble exists, skipping ({path})")
            return path
        print(f"{split}: existing file is incomplete, rebuilding ({path})")

    first = _seed_models(models)[0][1]
    hs_by_seed, meta = load_health_scores(models, split)
    ddd = _dataset_dict(data)
    for key in ("stay_ids", "index_ptr"):
        if not np.array_equal(np.asarray(ddd[key]), np.asarray(meta[key])):
            raise ValueError(f"{key} of the loaded {split} dataset and the predictions differ")

    seeds = list(hs_by_seed)
    stacked = np.stack([hs_by_seed[s] for s in seeds], axis=1)        # (N, S)
    mean_hs = stacked.mean(axis=1).astype(np.float32)

    with h5py.File(path, "w") as f:
        f.create_dataset("feature_names",
                         data=np.array([n.encode("utf-8") for n in ddd["feature_names"]], dtype="S"))
        f.create_dataset("stay_ids", data=np.asarray(meta["stay_ids"]), dtype=np.int32)
        f.create_dataset("index_ptr", data=np.asarray(meta["index_ptr"]), dtype=np.int32)
        for key in ("carry_forward_ind", "response_zero_ind"):
            if key in meta:
                f.create_dataset(key, data=np.asarray(meta[key]))
        f.create_dataset("event", data=np.asarray(ddd["event"]))
        f.create_dataset("health_score", data=mean_hs)
        f.create_dataset("health_score_sd", data=stacked.std(axis=1, ddof=1).astype(np.float32))
        f.create_dataset("health_score_seeds", data=stacked.astype(np.float32))
        f.attrs["seeds"] = np.asarray(seeds, dtype=np.int32)
        f.attrs["include_actions_in_state"] = str(first.config_manager.include_actions_in_state)

    # round trip through the shared reader used by analysis and RL training
    back = load_ensemble_health_score(path, keys=("health_score", "stay_ids", "index_ptr"))
    if not (np.allclose(back["health_score"], mean_hs) and back["seeds"] == seeds
            and np.array_equal(back["index_ptr"], np.asarray(meta["index_ptr"]))):
        raise RuntimeError(f"{path}: file read back does not match what was written")

    info_path = os.path.join(out_dir, "ensemble_info.json")
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    info.update({
        "seeds": seeds,
        "run_dirs": {str(seed): m.record.run_dir for seed, m in _seed_models(models)},
        "include_actions_in_state": str(first.config_manager.include_actions_in_state),
        "splits_written": sorted(set(info.get("splits_written", [])) | {split}),
        "created": datetime.now().isoformat(timespec="seconds"),
    })
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"{split}: ensemble of seeds {seeds} saved to {path}")
    return path


# ----------------------------------------------------------------------------
# Vaso-onset event study
# ----------------------------------------------------------------------------
def find_vaso_onsets(dataset, vaso_feature, min_pre_hours=12, zero_tol=1e-6):
    """Absolute row index of the first nonzero vaso hour per stay.

    Zero dose is taken to be the column minimum of the (normalised) vaso feature;
    check the printed firing fraction is plausible before trusting the onsets.
    Stays whose first vaso hour is < min_pre_hours after admission are excluded.
    """
    names = list(dataset["feature_names"])
    col = np.asarray(dataset["trajectories"])[:, names.index(vaso_feature)]
    zero_value = col.min()
    nonzero = col > zero_value + zero_tol
    print(f"'{vaso_feature}': zero-dose value={zero_value:.4f}, "
          f"nonzero fraction={nonzero.mean():.3%} of rows")

    index_ptr = np.asarray(dataset["index_ptr"])
    onsets, n_with_vaso = [], 0
    for i in range(len(index_ptr) - 1):
        start, end = index_ptr[i], index_ptr[i + 1]
        hits = np.flatnonzero(nonzero[start:end])
        if hits.size:
            n_with_vaso += 1
            if hits[0] >= min_pre_hours:
                onsets.append((i, start + hits[0]))
    print(f"{n_with_vaso} stays received vaso; {len(onsets)} onsets with >= {min_pre_hours}h before")
    return onsets


def event_study_matrix(health_score, index_ptr, onsets, pre=12, post=24):
    """(n_onsets, pre+post+1) health scores aligned on onset; NaN outside the stay."""
    out = np.full((len(onsets), pre + post + 1), np.nan)
    for r, (stay, row) in enumerate(onsets):
        start, end = index_ptr[stay], index_ptr[stay + 1]
        for c, offset in enumerate(range(-pre, post + 1)):
            if start <= row + offset < end:
                out[r, c] = health_score[row + offset]
    return out


def plot_event_study(hs_by_model, index_ptr, onsets, pre=12, post=24, save_path=None):
    """Two panels: HS change from the hour before onset, and mean hourly reward.

    Hour 0 = first vaso hour. Whether an action-aware model sees that dose at
    hour 0 or +1 depends on actions_shift; a step at onset that is absent from
    the action-free model is the input-leak signature.
    """
    hours = np.arange(-pre, post + 1)
    colours = {"with_actions": "tab:red", "without_actions": "tab:blue"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for variant in colours:
        seed_curves_hs, seed_curves_r = [], []
        for (v, seed), hs in hs_by_model.items():
            if v != variant:
                continue
            m = event_study_matrix(hs, index_ptr, onsets, pre, post)
            delta = m - m[:, [pre - 1]]
            curve_hs = np.nanmean(delta, axis=0)
            curve_r = np.nanmean(np.diff(m, axis=1), axis=0)
            seed_curves_hs.append(curve_hs)
            seed_curves_r.append(curve_r)
            axes[0].plot(hours, curve_hs, color=colours[variant], alpha=0.25, lw=1)
            axes[1].plot(hours[1:], curve_r, color=colours[variant], alpha=0.25, lw=1)
        if seed_curves_hs:
            axes[0].plot(hours, np.mean(seed_curves_hs, axis=0), color=colours[variant], lw=2.5, label=variant)
            axes[1].plot(hours[1:], np.mean(seed_curves_r, axis=0), color=colours[variant], lw=2.5, label=variant)
    for ax in axes:
        ax.axvline(0, color="k", ls="--", lw=1)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("Hours relative to vaso onset")
        ax.legend()
    axes[0].set_ylabel("Health score change from hour -1")
    axes[1].set_ylabel("Mean reward  HS(t) - HS(t-1)")
    axes[0].set_title(f"Health score around vaso onset (n={len(onsets)} onsets; thin = seeds)")
    axes[1].set_title("Hourly reward around vaso onset")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


# ----------------------------------------------------------------------------
# Figure 1: does the health score behave? (health score by outcome, aligned on the end of the stay)
# ----------------------------------------------------------------------------
# Okabe-Ito blue / vermillion: pass the dataviz palette checks (CVD dE 22, contrast >= 3:1 on white)
OUTCOME_COLOURS = {"discharge": "#0072B2", "death": "#D55E00"}


def health_score_before_outcome(health_score, index_ptr, event, hours=72, died_value=1, min_stay_hours=1):
    """
    Health score over the last `hours` hours of every stay, one row per stay, split by outcome.

    health_score : (N,) per-row health score (e.g. the seed-averaged one)
    index_ptr    : (S+1,) row where each stay starts
    event        : (S,) per-stay outcome; `died_value` marks death, anything else is discharge
    Column -1 is the stay's final hour, column -k the k-th hour before it. Stays shorter than `hours`
    are padded with NaN at the front, so use the returned counts (non-NaN per column) to see how many
    stays contribute at each distance from the end. min_stay_hours drops very short stays.
    Returns {"discharge": (n, hours) array, "death": (n, hours) array}.
    """
    hs = np.asarray(health_score, dtype=float)
    ptr = np.asarray(index_ptr)
    event = np.asarray(event)
    if len(event) != len(ptr) - 1:
        raise ValueError(f"event has {len(event)} stays but index_ptr describes {len(ptr) - 1}")
    out = {"discharge": [], "death": []}
    for i in range(len(ptr) - 1):
        a, b = ptr[i], ptr[i + 1]
        if b - a < min_stay_hours:
            continue
        row = np.full(hours, np.nan)
        seg = hs[max(a, b - hours):b]
        row[hours - len(seg):] = seg
        out["death" if event[i] == died_value else "discharge"].append(row)
    return {k: np.vstack(v) if v else np.empty((0, hours)) for k, v in out.items()}


def bootstrap_mean_curve(matrix, n_boot=500, ci=95, rng_seed=0, min_stays=20):
    """
    Column-wise mean over stays (NaN ignored) with a stay-level bootstrap interval.
    Columns with fewer than `min_stays` stays are returned as NaN. Returns (mean, lo, hi, n_per_column).
    """
    m = np.asarray(matrix, dtype=float)
    n_per_col = (~np.isnan(m)).sum(axis=0)
    mean = np.where(n_per_col >= min_stays, np.nanmean(m, axis=0), np.nan)
    rng = np.random.default_rng(rng_seed)
    boots = np.empty((n_boot, m.shape[1]))
    for b in range(n_boot):
        boots[b] = np.nanmean(m[rng.integers(0, len(m), len(m))], axis=0)
    tail = (100 - ci) / 2
    lo, hi = np.nanpercentile(boots, [tail, 100 - tail], axis=0)
    keep = n_per_col >= min_stays
    return mean, np.where(keep, lo, np.nan), np.where(keep, hi, np.nan), n_per_col


def plot_hs_before_outcome(ax, aligned, title=None, n_boot=500, rng_seed=0):
    """
    Two outcome curves on `ax`: mean health score against hours before the stay ended (0 = last hour),
    with a bootstrap band over stays, each curve labelled directly with its outcome and n stays.
    aligned: output of health_score_before_outcome. Returns {outcome: (mean, lo, hi, n_per_column)}.
    """
    results = {}
    for outcome, matrix in aligned.items():
        if len(matrix) == 0:
            continue
        mean, lo, hi, n = bootstrap_mean_curve(matrix, n_boot=n_boot, rng_seed=rng_seed)
        hours_before = np.arange(matrix.shape[1])[::-1]          # last column = 0 hours before the end
        colour = OUTCOME_COLOURS[outcome]
        ax.fill_between(hours_before, lo, hi, color=colour, alpha=0.18, lw=0)
        ax.plot(hours_before, mean, color=colour, lw=2, label=f"{outcome} (n={len(matrix)})")
        results[outcome] = (mean, lo, hi, n)
    ax.invert_xaxis()                                            # time runs left to right, ending at 0
    ax.set_xlabel("Hours before end of stay")
    ax.set_ylabel("Health score")
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.legend(frameon=False, fontsize=8)
    return results


# ----------------------------------------------------------------------------
# Figure 1 panel data: reward model (main figure) vs state model (appendix)
# ----------------------------------------------------------------------------

def check_regenerated_matches_ensemble(models, split, ensemble, atol=1e-3):
    """
    Check that per-seed predictions regenerated with run_predictions reproduce the saved ensemble.

    models   : ONE variant's {seed: LoadedModel} (the reward models)
    ensemble : dict from load_ensemble_health_score with keys health_score, health_score_seeds, seeds
    Compares each seed's regenerated health score with its column of health_score_seeds, and the
    seed mean with health_score. Raises if the largest absolute difference exceeds atol.
    Returns (hs_by_seed, meta) as load_health_scores does.
    """
    hs_by_seed, meta = load_health_scores(models, split)
    if list(hs_by_seed) != list(ensemble["seeds"]):
        raise ValueError(f"seeds differ: regenerated {list(hs_by_seed)} vs ensemble {list(ensemble['seeds'])}")
    if not np.array_equal(np.asarray(meta["index_ptr"]), np.asarray(ensemble["index_ptr"])):
        raise ValueError("index_ptr differs between regenerated predictions and the ensemble file")
    saved = np.asarray(ensemble["health_score_seeds"])
    worst_seed = max(np.abs(hs_by_seed[s] - saved[:, i]).max() for i, s in enumerate(hs_by_seed))
    worst_mean = np.abs(np.mean(list(hs_by_seed.values()), axis=0) - np.asarray(ensemble["health_score"])).max()
    print(f"max |regenerated - saved|: per seed {worst_seed:.2e}, seed mean {worst_mean:.2e} (atol {atol})")
    if max(worst_seed, worst_mean) > atol:
        raise RuntimeError("regenerated predictions do not match the saved ensemble")
    return hs_by_seed, meta


def ensemble_seed_scores(ensemble):
    """{seed: (N,) health score} from a loaded ensemble file (columns of health_score_seeds)."""
    return {s: np.asarray(ensemble["health_score_seeds"])[:, i] for i, s in enumerate(ensemble["seeds"])}


def compare_reward_and_state_models(reward_hs, state_hs_by_seed, index_ptr):
    """
    How close the reward model's health score and reward are to the state model's.

    reward_hs        : (N,) seed-averaged health score of the reward model
    state_hs_by_seed : {seed: (N,)} health score of each state-model seed (averaged here)
    Health-score agreement is pooled and within-stay; reward agreement is on the hour-to-hour change,
    which is what the RL agent receives. Returns a one-column DataFrame.
    """
    index_ptr = np.asarray(index_ptr)
    state_hs = np.mean(list(state_hs_by_seed.values()), axis=0)
    r_rew, r_st = within_stay_reward(reward_hs, index_ptr), within_stay_reward(state_hs, index_ptr)
    nz = (r_rew != 0) & (r_st != 0)
    out = {
        "health_score_pearson": stats.pearsonr(reward_hs, state_hs)[0],
        "health_score_within_stay_pearson": stats.pearsonr(_demean_within_stays(reward_hs, index_ptr),
                                                           _demean_within_stays(state_hs, index_ptr))[0],
        "health_score_mean_abs_diff": np.abs(reward_hs - state_hs).mean(),
        "reward_pearson": stats.pearsonr(r_rew, r_st)[0],
        "reward_same_sign": float(np.mean(np.sign(r_rew[nz]) == np.sign(r_st[nz]))),
    }
    return pd.DataFrame.from_dict(out, orient="index", columns=["value"])


def paired_bootstrap_difference(boot_a, boot_b, metrics=None):
    """
    Difference (a - b) in bootstrap metrics between two model sets evaluated on the same stays.

    boot_a, boot_b : {seed: samples} from bootstrap_evaluation_all_samples, run with the same rng_seed and
    n_bootstrap_samples so that sample i resamples the same stays in both. Each sample's value is
    averaged over seeds first, so the difference compares the seed-averaged performance.
    Returns a DataFrame: metric, mean difference, 2.5 and 97.5 percentiles over bootstrap samples.
    """
    if metrics is None:
        metrics = list(next(iter(boot_a.values())))
    def per_sample(boot):
        by_key = {}
        for samples in boot.values():
            for metric in metrics:
                for i, sample in enumerate(samples[metric]):
                    for key, value in _flatten_scalars(sample):
                        by_key.setdefault(f"{metric}.{key}" if key else metric, {}).setdefault(i, []).append(value)
        return {k: np.array([np.mean(v[i]) for i in sorted(v)]) for k, v in by_key.items()}

    a, b = per_sample(boot_a), per_sample(boot_b)
    rows = []
    for key in a:
        d = a[key] - b[key]
        rows.append(dict(metric=key, mean_diff=d.mean(), ci_low=np.percentile(d, 2.5),
                         ci_high=np.percentile(d, 97.5)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figure 1: loading every model kind of a hospital with a few calls
# ----------------------------------------------------------------------------
# Three kinds of Dynamic-DeepHit model per hospital (five seeds each):
#   reward     with_actions/for_rewards   last timestep's action masked; its seed-AVERAGED health score
#                                         (the saved ensemble) is the RL reward -> main figure
#   state      with_actions/for_states    each seed's own latents are the RL states for the matching RL seed;
#                                         health scores stay per seed                  -> appendix
#   no_actions without_actions            no actions at all (shows the policy is not recovering the action
#                                         from the reward); health score is averaged, states are not -> appendix
# "scores" says where a kind's health score comes from: the saved ensemble file (seed average used downstream)
# or the individual seeds' prediction files.
FIGURE_MODEL_KINDS = {
    "reward": dict(action_inclusion="with_actions", purpose="for_rewards", scores="ensemble"),
    "state": dict(action_inclusion="with_actions", purpose="for_states", scores="seeds"),
    "no_actions": dict(action_inclusion="without_actions", purpose=None, scores="ensemble"),
}


def load_figure_hospital(hospital, models_root, splits=("test",), kinds=tuple(FIGURE_MODEL_KINDS)):
    """
    Load every model kind of one hospital and the data they share.

    Returns a namespace with .hospital, .models ({kind: {seed: LoadedModel}}), .data ({split: processor})
    and empty caches .scores, .boot and .boot_summary that the functions below fill. All kinds are assumed
    to use the same data (as the earlier notebook did when it shared one set of processors between variants);
    the datasets are loaded once, through the first kind.
    """
    models = {}
    for kind in kinds:
        spec = FIGURE_MODEL_KINDS[kind]
        variant = spec["action_inclusion"]
        d = loc.sweep_dir(models_root, "dynamic_deephit", hospital, action_inclusion=variant,
                          purpose=spec["purpose"], five_seeds=True)
        study = make_ddh_study({variant: d}, name=f"{hospital}_{kind}")
        models[kind] = load_ddh_models(study)[variant]
    first = kinds[0]
    data = load_datasets({FIGURE_MODEL_KINDS[first]["action_inclusion"]: models[first]}, splits=splits)
    return SimpleNamespace(hospital=hospital, models=models, data=data, scores={}, boot={}, boot_summary={})


def _load_kind_ensemble(h, kind, split):
    path = prediction_path(ensemble_dir(h.models[kind]), split)
    return load_ensemble_health_score(
        path, keys=("health_score", "health_score_seeds", "stay_ids", "index_ptr"))


def prepare_predictions(h, split="test", kinds=None, atol=1e-3):
    """
    Make sure every kind has per-seed predictions for `split` (existing files are skipped), and for the kinds
    whose health score is a saved ensemble, check that the regenerated per-seed scores reproduce it.
    """
    for kind in kinds or h.models:
        print(f"-- {h.hospital} / {kind}")
        run_predictions(h.models[kind], h.data, splits=(split,))
        if FIGURE_MODEL_KINDS[kind]["scores"] == "ensemble":
            check_regenerated_matches_ensemble(h.models[kind], split, _load_kind_ensemble(h, kind, split), atol=atol)


def kind_scores(h, kind, split="test"):
    """
    Health scores of one kind: .hs_by_seed {seed: (N,)}, .hs_mean (N,) (the saved ensemble value for
    "ensemble" kinds, else the seed mean), .index_ptr, .event, .source. Cached in h.scores.
    """
    key = (kind, split)
    if key not in h.scores:
        ddd = _dataset_dict(h.data[split])
        if FIGURE_MODEL_KINDS[kind]["scores"] == "ensemble":
            ens = _load_kind_ensemble(h, kind, split)
            hs_by_seed, hs_mean, ptr = ensemble_seed_scores(ens), np.asarray(ens["health_score"]), ens["index_ptr"]
        else:
            hs_by_seed, meta = load_health_scores(h.models[kind], split)
            hs_mean, ptr = np.mean(list(hs_by_seed.values()), axis=0), meta["index_ptr"]
        if not np.array_equal(np.asarray(ptr), np.asarray(ddd["index_ptr"])):
            raise ValueError(f"{h.hospital}/{kind}: index_ptr differs from the {split} dataset")
        h.scores[key] = SimpleNamespace(hs_by_seed=hs_by_seed, hs_mean=hs_mean, index_ptr=np.asarray(ptr),
                                        event=np.asarray(ddd["event"]), source=FIGURE_MODEL_KINDS[kind]["scores"])
    return h.scores[key]


def bootstrap_kind(h, kind, n_boot=200, rng_seed=0, metrics=("c_index", "brier_score", "ece"), fast_c_index=True,
                   max_rows=50_000):
    """
    Stay-level bootstrap of every seed's test-set metrics for one kind. Results are cached as json in each run
    folder (bootstrap_n<n_boot>/), so reruns are quick; the same rng_seed gives the same resampled stays for
    every kind, which is what lets paired_bootstrap_difference pair them. `metrics` defaults to the ones the
    figure uses (add "roc_prc" if needed). Each bootstrap sample keeps `max_rows` random rows of the resampled
    stays (None = all rows, about 10 s per sample on a million rows); the cache folder name records it. Returns {seed: samples} and fills
    h.boot[kind] and h.boot_summary[kind] (summarise_bootstrap's per-metric table).
    """
    dataset = _dataset_dict(h.data["test"])
    preds = load_test_predictions(h.models[kind])
    boot = {}
    for seed, m in _seed_models(h.models[kind]):
        save_dir = os.path.join(m.record.run_dir, f"bootstrap_n{n_boot}_seed{rng_seed}_rows{max_rows or 'all'}{'' if fast_c_index else '_cindex10k'}")
        os.makedirs(save_dir, exist_ok=True)
        boot[seed] = bootstrap_evaluation_all_samples(
            preds[seed], dataset, n_bootstrap_samples=n_boot, resample_unit="stay",
            rng_seed=rng_seed, save_dir=save_dir, metrics=metrics, fast_c_index=fast_c_index, max_rows=max_rows,
            desc=f"{h.hospital}/{kind}/seed {seed}")
    del preds
    h.boot[kind] = boot
    _, h.boot_summary[kind] = summarise_bootstrap({(kind, s): v for s, v in boot.items()})
    return boot


def compare_kinds(h, kind_a="reward", kind_b="state", split="test"):
    """
    Seed-averaged health score and reward of kind_a vs kind_b (compare_reward_and_state_models), and the
    paired difference in test metrics (a - b; needs bootstrap_kind to have run for both).
    Returns (comparison_df, metric_difference_df).
    """
    a, b = kind_scores(h, kind_a, split), kind_scores(h, kind_b, split)
    if not np.array_equal(a.index_ptr, b.index_ptr):
        raise ValueError("kinds are not on the same stays")
    return (compare_reward_and_state_models(a.hs_mean, b.hs_by_seed, a.index_ptr),
            paired_bootstrap_difference(h.boot[kind_a], h.boot[kind_b]))


def time_bootstrap_sample(h, kind, n=3, rng_seed=0, max_rows=50_000):
    """Seconds per bootstrap sample for each metric (first seed of `kind`), without caching anything."""
    seed, m = _seed_models(h.models[kind])[0]
    preds = load_test_predictions({seed: m})
    dataset = _dataset_dict(h.data["test"])
    print(f"{h.hospital}/{kind}: {len(dataset['index_ptr']) - 1} stays, {int(dataset['index_ptr'][-1])} rows")
    bootstrap_evaluation_all_samples(preds[seed], dataset, n_bootstrap_samples=n, rng_seed=rng_seed,
                                     desc="timing", progress=True, max_rows=max_rows)