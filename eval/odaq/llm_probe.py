#!/usr/bin/env python3
"""Where between the encoder and the text is the ODAQ information lost?

latent_probe.py showed that the frozen encoder latents carry the method and the
severity. This script follows the same 160 pairs through a trained LMushra checkpoint
(one forward pass with the description prompt, no generation) and probes each stage:

  enc            audio tower output (pooled pre-quantization latents)
  proj           multi_modal_projector output, i.e. what enters the LLM
  L{k}_audio     LLM hidden states at the audio-token positions after layer k,
                 paired as degraded minus reference (as in latent_probe.py)
  L{k}_last      LLM hidden state at the last prompt token after layer k,
                 the position where the description starts

Per stage:
  method probe   leave-one-item-out logistic regression, classes LP/PE/SH/TM/UN/reference
  ranking        within-item ranking accuracy against listeners (significant pairs),
                 from the frame distance d(ref, deg) for the paired stages and from a
                 leave-one-item-out ridge regression onto MUSHRA for every stage

Run:  source /data/aisaro2/enn_env.sh
      $SWIFT_PYTHON eval/odaq/llm_probe.py ENCODER CHECKPOINT_DIR [--layers 4 8 16 24 32]
          [--requests eval/odaq/requests.local.enn.jsonl] [--out DIR] [--cache FEATURES.npz]
Outputs go to the checkpoint's eval/odaq/<run> folder by default, as llm_probe.csv
and llm_probe_confusion_<stage>.csv. Needs about 20 GB of GPU memory.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "ms-swift"))
sys.path.insert(0, str(REPO))
from latent_probe import CLASSES, frame_dist, label, paired_features, probe, within_rho  # noqa: E402
from ranking_accuracy import bootstrap_ci, pairs, rating_matrix, score, summarize  # noqa: E402

RATINGS = os.environ.get("ODAQ_RATINGS", "/data/aisaro2/ODAQ/ODAQ_listening_test/ODAQ_results.csv")


def run_dir_name(checkpoint):
    """Same output folder naming as eval/eval-baseline.sh."""
    c = Path(checkpoint).resolve()
    return f"{c.parents[1].name}--{c.parent.name}--{c.name}"


def load_engine(encoder, checkpoint):
    import importlib
    importlib.import_module(f"scripts.{encoder}_plugin")  # registers model type and template
    from swift.infer_engine import TransformersEngine
    return TransformersEngine("Qwen/Qwen2-Audio-7B-Instruct", adapters=[str(checkpoint)], use_hf=True,
                              model_type=f"qwen2_audio_{encoder}", template_type=f"qwen2_audio_{encoder}")


def find_module(model, name):
    for n, m in model.named_modules():
        if n.endswith(name) and not n.endswith(f"modules_to_save.default.{name}"):
            return m
    raise KeyError(name)


@torch.no_grad()
def extract(engine, requests, layers):
    from swift.infer_engine import InferRequest
    from swift.utils import to_device
    model, template = engine.model, engine.template
    model.eval()
    template.set_mode("transformers")
    if template.use_model:
        template.model = model
    caught = {}
    hooks = [find_module(model, "audio_tower").register_forward_hook(
                 lambda m, i, o: caught.__setitem__("enc", (o[0].float().cpu(), o[1].cpu()))),
             find_module(model, "multi_modal_projector").register_forward_hook(
                 lambda m, i, o: caught.__setitem__("proj", o.float().cpu()))]
    audio_id = model.config.audio_token_index
    out = []
    try:
        for n, r in enumerate(requests):
            enc = template.encode(InferRequest(messages=r["messages"], audios=r["audios"]))
            inputs = to_device(template.data_collator([enc]), model.device)
            _, inputs = template.pre_forward_hook(model, None, inputs)
            keep = {k: inputs[k] for k in ("input_ids", "attention_mask", "input_features",
                                           "feature_attention_mask") if k in inputs}
            res = model(**keep, output_hidden_states=True, use_cache=False)
            enc_feats, lengths = caught["enc"]
            lengths = lengths.tolist()
            assert len(lengths) == 2, f"expected 2 clips, got {len(lengths)}"
            ids = keep["input_ids"][0]
            pos = torch.nonzero(ids.eq(audio_id)).squeeze(1).cpu()
            assert len(pos) == sum(lengths), (len(pos), lengths)
            split = [pos[:lengths[0]], pos[lengths[0]:]]
            item = {"enc": [enc_feats[c, :lengths[c]].numpy() for c in range(2)],
                    "proj": [caught["proj"][c, :lengths[c]].numpy().astype(np.float16) for c in range(2)],
                    "_next_token": int(res.logits[0, -1].argmax())}
            hs = res.hidden_states  # embeddings + one per layer
            for k in layers:
                h = hs[k][0].float().cpu()
                item[f"L{k}_audio"] = [h[split[c]].numpy().astype(np.float16) for c in range(2)]
                item[f"L{k}_last"] = h[-1].numpy()
            out.append(item)
            if n % 20 == 0:
                print(f"  {n + 1}/{len(requests)} pairs", flush=True)
    finally:
        for h in hooks:
            h.remove()
    return out, template.tokenizer


def reduce(feats):
    """Per stage: probe features X and, for paired stages, the mean frame distance."""
    stages = {}
    for stage in [k for k in feats[0] if not k.startswith("_")]:
        if isinstance(feats[0][stage], list):
            scale = np.concatenate([f[stage][0].astype(np.float32) for f in feats]).std(0) + 1e-6
            pr = [[z.astype(np.float32) for z in f[stage]] for f in feats]
            stages[stage] = (np.array([paired_features(*p, scale) for p in pr]),
                             np.array([frame_dist(*p, scale).mean() for p in pr]))
        else:
            stages[stage] = (np.array([f[stage] for f in feats]), None)
    return stages


def ridge_scores(X, y, groups):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.empty(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 11)))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("encoder", choices=["dac", "encodec"])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 8, 16, 24, 32])
    ap.add_argument("--requests", type=Path, default=HERE / "requests.local.enn.jsonl")
    ap.add_argument("--ratings", type=Path, default=Path(RATINGS))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cache", type=Path, help="npz of extracted features; reused if it exists")
    ap.add_argument("--limit", type=int, help="first N pairs only (smoke test)")
    args = ap.parse_args()
    out = args.out or HERE / run_dir_name(args.checkpoint)
    out.mkdir(parents=True, exist_ok=True)

    requests = [json.loads(line) for line in open(args.requests)][:args.limit]
    d = pd.DataFrame([dict(zip(("processing method", "actual severity level"), label(*r["audios"])),
                           ref=r["audios"][0], deg=r["audios"][1]) for r in requests])
    d["item"] = d.ref.map(lambda p: Path(p).parent.name)
    d["process"] = [("reference" if r == g else Path(g).stem) for r, g in zip(d.ref, d.deg)]
    d = d.join(pd.read_csv(args.ratings).groupby(["item", "process"]).score.mean().rename("mushra"),
               on=["item", "process"])

    if args.cache and args.cache.exists():
        stages = np.load(args.cache, allow_pickle=True)["stages"].item()
        print(f"loaded {len(stages)} stages from {args.cache}")
    else:
        engine = load_engine(args.encoder, args.checkpoint)
        feats, tokenizer = extract(engine, requests, args.layers)
        del engine
        # The first token the model would generate should be the first token of its saved description.
        saved = out / "predictions.jsonl"
        if saved.exists():
            resp = [json.loads(line)["response"] for line in saved.open()][:len(feats)]
            same = [tokenizer.encode(r)[0] == f["_next_token"] for r, f in zip(resp, feats)]
            print(f"first token matches the saved description for {sum(same)}/{len(same)} pairs")
        if args.limit:
            print("smoke test done:", {k: (np.shape(v[0]), np.shape(v[1])) if isinstance(v, list) else np.shape(v)
                                       for k, v in feats[0].items()})
            return
        stages = reduce(feats)
        del feats
        if args.cache:
            np.savez(args.cache, stages=np.array(stages, dtype=object))

    y, groups = d["processing method"].values, d.item.values
    ratings = rating_matrix(args.ratings)
    pr = pairs(ratings, 0.05)
    keys = list(zip(d.item, d.process))
    rows = []
    # Small, wide problems (160 x 8192): many BLAS threads thrash instead of helping.
    from threadpoolctl import threadpool_limits
    threadpool_limits(4)
    for stage, (X, dist) in stages.items():
        pred = probe(X, y, groups)
        row = dict(stage=stage, method_acc=(pred == y).mean(),
                   acc_processed=(pred[y != "reference"] == y[y != "reference"]).mean())
        for c in CLASSES:
            row[f"recall_{c}"] = (pred[y == c] == c).mean()
        pd.crosstab(pd.Series(y, name="actual"), pd.Series(pred, name="predicted")).reindex(
            index=CLASSES, columns=CLASSES, fill_value=0).to_csv(out / f"llm_probe_confusion_{stage}.csv")
        for name, metric in [("dist", None if dist is None else -dist),
                             ("ridge", ridge_scores(X, d.mushra.values, groups))]:
            if metric is None:
                continue
            right, ties, missing = score(pr, dict(zip(keys, metric)))
            s = summarize(pr, right, ties, missing)
            lo, hi = bootstrap_ci(pr, right, pr.sig.values)
            d[f"_{name}"] = -metric
            row[f"rank_{name}"] = s["acc_sig"]
            row[f"rank_{name}_ci"] = f"{lo:.3f}-{hi:.3f}"
            row[f"rho_within_{name}"] = within_rho(d, f"_{name}")[0]
        rows.append(row)
        print(f"{stage:10} method {row['method_acc']:.3f}  ref {row['recall_reference']:.2f}  "
              f"rank dist {row.get('rank_dist', float('nan')):.3f}  ridge {row['rank_ridge']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "llm_probe.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print(out / "llm_probe.csv")


if __name__ == "__main__":
    main()
