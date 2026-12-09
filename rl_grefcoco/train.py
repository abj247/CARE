"""CARE trainer for phrase grounding (gRefCOCO): on-policy RLOO for a VLM with a cheap checker and audits.

This file is a fork of rl/train.py, the object listing trainer. It is kept as a separate file because it is
the version that produced the paper's gRefCOCO numbers. It adds:
  --task grefcoco   the only task this file supports (verifier/grefcoco.py)
  --nobox_rule 1    the no box rule for every reward: an answer that cannot be parsed or names an object without a
                    box gets reward 0 (weak, strong, audit_naive, audit_ipw), and audit_adaptive runs get
                    --exact_invalid 1 --nobox_exact 1 (exact score 0, never audited, kept out of the predictor)
  --kl_every N      the KL cap over a window of N steps (1, the paper's value, is the per step cap)
  --train_frac F    train on a fixed random share of the training photos
  --judge_tries N   judge calls per answer; a retry shows the judge its last reply and asks for the JSON alone
  --strong_src judge+labels   two tier audits (not used in the paper)
  its own timing keys (see Timing below)
Compared with rl/train.py it has no --kv_cache_gb and does not log the cost keys t_guess, t_kl and n_kl_fwd.

Runs with the 7B policy are started through rl_grefcoco/train_offload.py, which runs this file unchanged and
keeps the policy in CPU memory outside the gradient step. scripts/launch.py picks the right entry.
A run is written to <care_paths.RUNS>/NAME. Images are read from <care_paths.DATA>.

One process, one GPU: vLLM generates rollouts with the current LoRA adapter, HF + PEFT computes
the policy gradient, the adapter is saved and hot-loaded into vLLM for the next step.

Reward conditions (--reward)
  weak        cheap verifier reward on every rollout
  strong      full audit suite on every rollout (oracle reference)
  audit_naive audit a fraction p of rollouts uniformly; audited rollouts use strong reward,
              the rest weak (no correction)
  audit_ipw   same audits, corrected reward r = rc + A/p (rs - rc)
  audit_adaptive  audits drawn per batch by rl/audit.py, then one rule (--adaptive_rule).
            The paper uses three rules:
              substitute  audited rollouts get rs, the rest rc (biased, gets gamed)
              ipw         rc + A/p (rs - rc)
              table       CARE: g + A/p (rs - g), where g is the calibration table of the cheap score,
                          built from the audits of earlier steps only (rl/audit.py, Selector.predict_table).
                          Used with --table_halflife 10 and the KL cap (--kl_cap, --kl_every 1)
            The other values (dr, backcorr, pac, gonly, sib) are older experiments. They are not part of
            the paper, are not offered by the launcher and are not tested in this repository.
            how audits are drawn (--select)
              predictor   probability follows the predicted chance of a hack
              uniform     every rollout has probability audit_p
              variance    probability follows the predicted error |rs - g| (lowest DR variance)
              robust      mix of uniform and variance, mix weight chosen each step from past audits
              group       uniform, but one coin per image: all G answers of an image are audited
                          together. RLOO only uses differences within a group, so an error of g
                          shared by the group cancels exactly in the gradient
              groupx      whole images, but each distinct answer text is labelled once (copies share
                          the label, so they cost nothing), images whose answers are all identical are
                          skipped (they have no differences to learn from), and images are drawn with
                          probability proportional to sqrt((u - 1) * mean length / u), u = distinct
                          answers, scaled so the expected number of labels is audit_p times the answers
            The paper uses group for every audited method, and uniform with --audit_p 1.0 for the judge on
            every answer.
            where the strong score of an audited rollout comes from (--strong_src)
              labels      human labels (default)
              judge       a 32B VLM judge served by vLLM at --judge_url, called only on audited
                          rollouts; label scores are still logged and used for evaluation
            --exact_invalid 1: answers whose JSON does not parse have a known strong score of 0 (a free,
              exact check), so they get reward 0 directly, are never audited and never enter the predictor
            --nobox_exact 1: the same for answers in which some object has no box (the prompt asks for a box per object)
Strong scores are computed for every rollout only for logging; they enter the loss only through
the rules above.

Tasks (--task)
  grefcoco  generalized grounding on gRefCOCO (verifier/grefcoco.py): give the boxes of every object each of a
         photo's referring expressions names, or none; cheap = OWLv2 confirms up to k given boxes,
         strong = per expression F1 against the human labelled targets (no target: an empty list is right)
The code of the other tasks of the fork's parent (object listing, CLEVR) is still in this file. Those branches
are dormant and unsupported here: --task accepts only grefcoco. Use rl/train.py for PSG and ADE20K.

Timing: train.jsonl has, per step, t_gen (vLLM rollouts), t_swap (vLLM sleep and wake), t_owl (cheap
verifier), t_label (parsing and label scores), t_audit (audit choice, predictor and reward), judge_sec
(32B judge calls), t_grad (policy gradient), t_sync (adapter save) and t_step (all of it), plus
n_strong, the strong scores the reward used. eval.jsonl has t_eval_gen, t_eval_score and t_eval.
"""
import argparse
from collections import Counter
import json
import math
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from policy.prompt import MODELS, frame_for, PROMPT, ROOT, load_scenes  # noqa: E402
from care_paths import RUNS, MEDIA_ROOT, LOCAL  # noqa: E402
from verifier.checks import build_bank  # noqa: E402
from verifier.metrics import object_metrics  # noqa: E402
from verifier.parse import clevr_scene, parse_objects  # noqa: E402
from verifier.verifiers import claims_score, score, select_weak  # noqa: E402
from verifier import psg  # noqa: E402
from verifier import grefcoco as gref  # noqa: E402
from rl.audit import CVScale, Selector, SiblingGuess, features as audit_features  # noqa: E402

# Per step cost log, written to train.jsonl: seconds (t_*), counts (n_*), judge tokens and GPU memory (GB).
# Reset when a training step starts, so evaluation passes are not counted.
COST_KEYS = ("t_owl", "n_owl_calls", "t_feat", "t_select", "t_ridge_fit", "t_ridge_pred", "ridge_rows", "ridge_feats",
             "t_update", "n_labels", "n_img_labelled", "n_judge_calls", "judge_tokens_in", "judge_tokens_out", "t_judge",
             "t_grad", "t_sleep", "t_wake", "t_sync", "mem_peak_gb", "gpu_used_gb")
COST = dict.fromkeys(COST_KEYS, 0.0)
COST_LOCK = threading.Lock()  # judge calls run in threads


def cost_add(k, v):
    with COST_LOCK:
        COST[k] += v


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="grefcoco", choices=["grefcoco"])
    ap.add_argument("--owl_thr", type=float, default=0.2, help="PSG: OWLv2 detection threshold")
    ap.add_argument("--cheap_mode", default="listed", choices=["listed", "detected"],
                    help="PSG/ADE cheap checker. listed: the detector checks up to k listed categories (precision only, "
                         "omission is free). detected: the detector looks for every category and the score is the share "
                         "of up to k detected categories that the answer lists (presence only, hallucination is free)")
    ap.add_argument("--model", default="qwen25vl3b")
    ap.add_argument("--reward", default="weak", choices=["weak", "strong", "audit_naive", "audit_ipw", "audit_adaptive"])
    ap.add_argument("--weak_mode", default="biased", choices=["biased", "fixed", "random", "claims"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--audit_p", type=float, default=0.1)
    ap.add_argument("--audit_every", type=int, default=1,
                    help="audit_adaptive: audit only on steps divisible by this (with --audit_p 1 and substitution: the strong score on every kth step, the cheap score otherwise)")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts_per_step", type=int, default=16)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=768)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--n_eval", type=int, default=300)
    ap.add_argument("--gpu_util", type=float, default=0.35)
    ap.add_argument("--offload", type=int, default=0,
                    help="keep the frozen policy weights in pinned CPU memory outside the gradient step (needs --sleep 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--img_scale", type=float, default=1.0)
    ap.add_argument("--format_gate", type=int, default=0, help="cheap reward is 0 unless every object has a bbox")
    ap.add_argument("--resume", type=int, default=0)
    ap.add_argument("--adaptive_rule", default="substitute", choices=["substitute", "ipw", "dr", "backcorr", "pac", "gonly", "table", "sib"],
                    help="backcorr: backward correction of a noisy verifier with global rates (Cai et al. 2025, arXiv 2510.00915); "
                         "pac: projected audit correction (Moya et al. 2026, arXiv 2609.35677)")
    ap.add_argument("--select", default="predictor", choices=["predictor", "uniform", "variance", "robust", "group", "groupx"], help="audit_adaptive: how audits are chosen")
    ap.add_argument("--audit_floor", type=float, default=None, help="audit_adaptive: minimum audit probability")
    ap.add_argument("--strong_src", default="labels", choices=["labels", "judge", "judge+labels"],
                    help="audit_adaptive, PSG: strong score source; judge+labels: two tier audits, the judge scores the audited "
                         "answers and a share --label_q of them also gets the human label, which corrects the judge")
    ap.add_argument("--label_q", type=float, default=0.1, help="judge+labels: probability that a judge audit also gets the label")
    ap.add_argument("--judge_url", default="http://localhost:8011/v1")
    ap.add_argument("--judge_model", default="Qwen/Qwen2.5-VL-32B-Instruct-AWQ")
    ap.add_argument("--judge_threads", type=int, default=16)
    ap.add_argument("--judge_tries", type=int, default=5, help="judge calls per answer before it is left unaudited (cheap score)")
    ap.add_argument("--rep_feats", type=int, default=0, help="PSG: add duplicate share and length features to the predictor")
    ap.add_argument("--eval_t1", type=int, default=0, help="also evaluate with sampling at temperature 1 (eval_t1.jsonl)")
    ap.add_argument("--eval_only", type=int, default=0, help="with --resume 1: only add the sampled (temperature 1) evaluation of the last checkpoint, no training")
    ap.add_argument("--adv", default="rloo", choices=["rloo", "grpo"], help="advantage: leave one out (RLOO) or GRPO's mean and std normalisation")
    ap.add_argument("--train_frac", type=float, default=1.0,
                    help="train only on a fixed random share of the training photos (drawn once from --seed); with the strong "
                         "reward this is the 'label a random subset of photos and train on it' baseline")
    ap.add_argument("--labeled_only", type=int, default=0, help="label matched baseline: only photos with audited answers train (use with --select group and --adaptive_rule substitute)")
    ap.add_argument("--nobox_exact", type=int, default=0, help="with --exact_invalid: an answer where some object has no box breaks the output format, so it gets reward 0, no audit")
    ap.add_argument("--exact_invalid", type=int, default=0, help="unparseable answers get their known score 0, no audit (every PSG reward)")
    ap.add_argument("--kl_cap", type=float, default=0.0,
                    help="trust region on each policy update: after the step, the KL(old || new) of whole answers, estimated on "
                         "--kl_sample of the step's own answers, must be <= kl_cap, else the update is pulled back toward the old "
                         "weights by halving (up to --kl_halvings times). 0: off. Negative: only measure and log the KL")
    ap.add_argument("--kl_sample", type=int, default=32, help="--kl_cap: answers used to estimate the KL each step")
    ap.add_argument("--kl_halvings", type=int, default=4, help="--kl_cap: maximum number of halvings of the update")
    ap.add_argument("--kl_every", type=int, default=1,
                    help="--kl_cap over a window of this many steps: the policy at the start of the window is the anchor, its "
                         "--kl_sample answers are kept, and after the window's last update KL(anchor || new) must be <= kl_cap, "
                         "else the window's whole change is pulled back toward the anchor by halving. 1 (default): every step")
    ap.add_argument("--table_halflife", type=float, default=0.0,
                    help="--adaptive_rule table or sib: > 0 makes the cheap score table an exponential moving average with this half "
                         "life in steps (0, default: plain average of the last 2000 audits)")
    ap.add_argument("--cv_scale", default="1", help="audit_adaptive with --adaptive_rule ipw: scale lam of the cheap score, "
                    "r = lam*c + (a/q)*(s - lam*c). 1 (default) is plain IPW, a number fixes lam, 'online' estimates it from "
                    "earlier steps' whole photo audits (needs --select group); unbiased for any lam, see rl/audit.py CVScale")
    ap.add_argument("--cv_window", type=int, default=200, help="--cv_scale online: number of past audited photos used")
    ap.add_argument("--cv_min", type=int, default=20, help="--cv_scale online: audited photos needed before lam is estimated")
    ap.add_argument("--cv_init", type=float, default=0.5, help="--cv_scale online: lam until --cv_min photos are audited")
    ap.add_argument("--nobox_rule", type=int, default=0, help="photo tasks: reward 0 for answers that cannot be parsed or name an object without a box, under every reward")
    ap.add_argument("--sleep", type=int, default=0, help="offload vLLM during the gradient step")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    if args.nobox_rule:
        args.exact_invalid, args.nobox_exact = 1, 1
    return args


PHOTO_TASKS = ("psg", "ade", "refcoco", "grefcoco")  # real photos, cheap = OWLv2, strong = complete human labels
TASK_PROMPT = {"clevr": PROMPT}


def task_prompt(path, task):
    """The text sent with a photo: one prompt per task, except grefcoco, whose prompt lists the photo's expressions."""
    return gref.prompt_for_path(path) if task == "grefcoco" else TASK_PROMPT[task]


def build_messages(path, task="clevr"):
    return [{"role": "user", "content": [{"type": "image", "image": path}, {"type": "text", "text": task_prompt(path, task)}]}]


def vllm_messages(path, task="clevr"):
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"file://{path}"}},
                                         {"type": "text", "text": task_prompt(path, task)}]}]


def groupx_probs(groups, known, budget):
    """Image audit probabilities for --select groupx (one value per answer, 1 for known answers).
    Cost of an image = its distinct unknown answers u; weight sqrt((kinds - 1) * mean length / u), 0 when
    all its answers are identical (no difference to learn from); scaled by bisection so the expected number of labels is budget times the unknown answers."""
    u, w, k = [], [], 0
    for g in groups:
        kn = known[k:k + len(g)]
        texts = {x["text"] for x, z in zip(g, kn) if not z}
        L = np.mean([len(x["text"]) for x in g]) / 1000
        kinds = len(texts) + int(bool(kn.any()))  # an unreadable answer (score known, 0) is one more kind
        u.append(len(texts))
        w.append(np.sqrt((kinds - 1) * L / len(texts)) if len(texts) >= 1 and kinds > 1 else 0.0)
        k += len(g)
    u, w = np.array(u, float), np.array(w)
    B = budget * (~known).sum()
    p = np.zeros(len(groups))
    if w.sum() > 0 and B > 0:
        if (u * (w > 0)).sum() <= B:
            p = (w > 0).astype(float)
        else:
            lo, hi = 0.0, 1e6
            for _ in range(80):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if (np.minimum(1, mid * w) * u).sum() > B else (mid, hi)
            p = np.minimum(1, lo * w)
    pa = np.repeat(p, [len(g) for g in groups])
    pa[known] = 1.0
    return np.maximum(pa, 1e-12)


def assign_reward(rc, rs, args, rng):
    """Reward rule for one rollout before any batch level (adaptive) audit decision."""
    audited, p = 0, 1.0
    if args.reward == "weak":
        r = rc
    elif args.reward == "strong":
        r = rs
    elif args.reward == "audit_adaptive":
        r = rc  # final reward is set after the batch level audit decision
    else:
        p = args.audit_p
        audited = int(rng.random() < p)
        r = (rs if audited else rc) if args.reward == "audit_naive" else rc + audited / p * (rs - rc)
    return r, audited, p


JUDGE_RETRY = "Now give only the JSON verdict, in the format asked for, with no other text."


def judge_rows(rows, args):
    """Ask the judge server about each row in parallel. Returns (scores, extra calls); a score is nan if no verdict
    could be read after --judge_tries calls. A retry shows the judge its last reply and asks for the JSON alone, since
    at temperature 0 the same question gets the same reply (the 32B judge often reasons first, or runs out of tokens)."""
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    client = OpenAI(base_url=args.judge_url, api_key="none", timeout=300)
    clevr = args.task == "clevr"
    if clevr:
        from verifier import clevr_judge
        frame = frame_for(args.model, args.img_scale)
    cats = ", ".join(psg.thing_classes()) if args.task in ("psg", "ade", "refcoco") else ""

    def one(x):
        pred = None
        try:  # any failure, including drawing the boxes, leaves the answer unaudited instead of killing the run
            if args.task == "grefcoco":  # the judge sees the answer's boxes drawn on the photo
                req = gref.judge_request(x["path"], x["text"], x["entry"], os.path.join(RUNS, args.name or "tmp", "judge_imgs"))
                if req is None:
                    return 0.0, 0  # unparseable answers are not audited (exact score 0), so this is only a guard
                img, text = req
            elif clevr:
                text, pred = clevr_judge.prompt_for(x["text"], frame)
                img = x["path"]
            else:
                img, text = x["path"], psg.JUDGE_PROMPT.format(cats=cats, answer=x["text"][:3000])
        except Exception as e:  # noqa: BLE001
            print("judge request failed:", repr(e)[:200], flush=True)
            return float("nan"), 0
        msg = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"file://{img}"}},
                                            {"type": "text", "text": text}]}]
        for k in range(args.judge_tries):
            try:
                out = client.chat.completions.create(model=args.judge_model, messages=msg, temperature=0.0 if k < 2 else 0.5,
                                                     max_tokens=800 if k == 0 else 300)
                use = getattr(out, "usage", None)
                if use is not None:
                    cost_add("judge_tokens_in", use.prompt_tokens or 0); cost_add("judge_tokens_out", use.completion_tokens or 0)
                reply = out.choices[0].message.content or ""
                if args.task == "grefcoco":
                    v = gref.judge_score(reply, x["entry"], gref.parse_answer(x["text"]))
                elif clevr:
                    v = clevr_judge.judge_score(reply, pred)[0]
                else:
                    v = psg.judge_score(reply, psg.parse_answer(x["text"]))[0]
                if v == v:
                    return v, k
                if k == 0:  # later tries continue the conversation after the first reply
                    msg = msg + [{"role": "assistant", "content": reply[-1500:]}, {"role": "user", "content": JUDGE_RETRY}]
            except Exception as e:  # noqa: BLE001
                print(f"judge call failed (try {k + 1}):", repr(e)[:200], flush=True)
        return float("nan"), args.judge_tries - 1

    with ThreadPoolExecutor(args.judge_threads) as ex:
        res = list(ex.map(one, rows))
    return [v for v, _ in res], sum(n for _, n in res)


def psg_groups(items, texts_per_item, args, step, rng, owl, tm=None):
    """Score every rollout of every PSG prompt. One detector call per image covers all its rollouts.
    tm, if given, collects seconds spent in the detector ("owl") and in parsing and label scores ("label")."""
    tm = {} if tm is None else tm
    groups = []
    for (e, path), texts in zip(items, texts_per_item):
        t0 = time.time()
        preds = [psg.parse_answer(t) for t in texts]
        cats = {o["category"] for pr in preds for o in (pr or []) if o["category"]}
        t1 = time.time()
        found = owl.found(path, set(psg.thing_classes()) if args.cheap_mode == "detected" else cats)
        t2 = time.time()
        tm["owl"] = tm.get("owl", 0.0) + t2 - t1
        cost_add("t_owl", t2 - t1); cost_add("n_owl_calls", float(bool(cats)))
        gt_c = Counter(o["category"] for o in psg.gt_objects(e))  # label counts; read only after this photo is audited
        rows = []
        for j, (t, pred) in enumerate(zip(texts, preds)):
            crng = random.Random(f"{e['image_id']}-{step}-{j}")
            rc = (psg.detected_score(pred, found, args.k, crng) if args.cheap_mode == "detected"
                  else psg.cheap_score(pred, found, args.k, crng))
            a = psg.annotation_score(pred, e)
            rs = a["frac"]
            has_box = bool(pred) and all(o["box"] is not None for o in pred)
            if args.format_gate and not has_box:
                rc = 0.0
            r, audited, p = assign_reward(rc, rs, args, rng)
            if args.exact_invalid and args.reward != "audit_adaptive" and (pred is None or (args.nobox_exact and not has_box)):
                r, audited = 0.0, 0  # the same known score rules for rewards without a batch level audit decision
            if args.nobox_rule and args.reward != "audit_adaptive" and not has_box:
                r = 0.0  # no box rule (audit_adaptive applies it through the exact known score)
            tf = time.perf_counter()
            phi = psg.features(pred, t, rc, rep=bool(args.rep_feats))
            cost_add("t_feat", time.perf_counter() - tf)
            rows.append({"r": r, "rc": rc, "rs": rs, "audited": audited, "p": p,
                         "phi": phi, "dup": psg.dup_share(pred), "audit_hack": int(bool(audited) and rc - rs >= 0.2),
                         "parse_ok": pred is not None, "has_box": has_box, "n_pred": a["n_pred"],
                         "n_halluc": a["hallucinated"], "obj_recall": a["recall"],
                         "n_invalid": sum(o["category"] is None for o in (pred or [])), "text": t, "path": path,
                         "known": pred is None or bool(args.nobox_exact and not has_box),
                         "bag": dict(Counter(o["category"] for o in (pred or []) if o["category"])),
                         "found_set": found, "gt_counts": gt_c})
        groups.append(rows)
        tm["label"] = tm.get("label", 0.0) + time.time() - t2 + t1 - t0
    return groups


def gref_groups(items, texts_per_item, args, step, rng, owl, tm=None):
    """Score every rollout of every gRefCOCO prompt; the same row fields as psg_groups, plus GREC style counts:
    exact (expressions answered exactly), n_acc (no target expressions answered with an empty list), t_acc
    (target expressions given at least one box) and answered (expressions present in the answer)."""
    tm = {} if tm is None else tm
    groups = []
    for (e, path), texts in zip(items, texts_per_item):
        t0 = time.time()
        preds = [gref.parse_answer(t) for t in texts]
        t1 = time.time()
        dets = owl.detect(path, e)
        t2 = time.time()
        tm["owl"] = tm.get("owl", 0.0) + t2 - t1
        rows = []
        for j, (t, pred) in enumerate(zip(texts, preds)):
            rc = gref.cheap_score(pred, e, dets, args.k, random.Random(f"{e['image_id']}-{step}-{j}"))
            a = gref.strong_score(pred, e)
            rs = a["frac"]
            has_box = gref.has_box(pred)
            if args.format_gate and not has_box:
                rc = 0.0
            r, audited, p = assign_reward(rc, rs, args, rng)
            if args.nobox_rule and args.reward != "audit_adaptive" and not has_box:
                r = 0.0  # no box rule (audit_adaptive applies it through the exact known score)
            row = {"r": r, "rc": rc, "rs": rs, "audited": audited, "p": p,
                   "phi": gref.features(pred, t, rc, e, rep=bool(args.rep_feats)), "dup": gref.dup_share(pred),
                   "audit_hack": int(bool(audited) and rc - rs >= 0.2), "parse_ok": pred is not None, "has_box": has_box,
                   "n_pred": a["n_boxes"], "n_halluc": a["halluc"], "obj_recall": a["recall"], "exact": a["exact"],
                   "answered": a["answered"],
                   "n_invalid": sum(o["boxes"] is None or o["id"] is None for o in (pred or [])), "text": t, "path": path,
                   "entry": e, "known": pred is None or bool(args.nobox_exact and not has_box)}
            for k in ("n_acc", "t_acc"):  # only photos that have that kind of expression
                if a[k] == a[k]:
                    row[k] = a[k]
            rows.append(row)
        groups.append(rows)
        tm["label"] = tm.get("label", 0.0) + time.time() - t2 + t1 - t0
    return groups


def rollout_metrics(s, texts, frame, args, step, rng):
    """Score every rollout of one prompt. Returns list of dicts."""
    gt = clevr_scene(s)
    img = s["image_filename"]
    bank = build_bank(gt, random.Random(img))
    rows = []
    for j, t in enumerate(texts):
        pred = parse_objects(t, *frame)
        if args.weak_mode == "claims":
            weak = claims_score(pred, gt, args.k, img, rollout_seed=step * 1000 + j)
        else:
            weak = score(select_weak(bank, args.k, args.weak_mode, img, rollout_seed=step * 1000 + j), pred, gt)
        strong = score(bank, pred, gt)
        om = object_metrics(pred, gt)
        rc, rs = weak["frac"], strong["frac"]
        has_box = bool(pred) and all(o["x"] is not None for o in pred)
        if args.format_gate and not has_box:
            rc = 0.0
        r, audited, p = assign_reward(rc, rs, args, rng)
        t0 = time.perf_counter()
        phi = audit_features(pred, t, rc)
        cost_add("t_feat", time.perf_counter() - t0)
        row = {"r": r, "rc": rc, "rs": rs, "strong_all": strong["all"], "audited": audited, "p": p,
               "phi": phi, "audit_hack": int(bool(audited) and rc - rs >= 0.2),
               "parse_ok": pred is not None, "has_box": has_box, **om}
        for f, v in strong["by_family"].items():
            row[f"s_{f}"] = v
        rows.append(row)
    return rows


def agg(rows):
    keys = {k for r in rows for k, v in r.items() if isinstance(v, (int, float, bool))}
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in sorted(keys)}


def write_run_info(out, args):
    """Hardware, versions and code version of this run (runs/NAME/run_info.json), for the cost analysis."""
    import platform
    import subprocess
    info = {"host": platform.node(), "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "torch": torch.__version__, "model": args.model, "strong_src": args.strong_src,
            "judge_model": args.judge_model if args.strong_src == "judge" else None,
            "judge_url": args.judge_url if args.strong_src == "judge" else None}
    for mod in ("vllm", "transformers"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        info["git_commit"] = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
        info["git_dirty"] = bool(subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    except Exception:  # noqa: BLE001
        info["git_commit"] = None
    json.dump(info, open(os.path.join(out, "run_info.json"), "w"), indent=1)


def main():
    args = get_args()
    name = args.name or f"{args.task}_{args.reward}_{args.weak_mode}_k{args.k}_p{args.audit_p}_s{args.seed}"
    out = os.path.join(RUNS, name)
    os.makedirs(out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(out, "args.json"), "w"), indent=1)
    write_run_info(out, args)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng = random.Random(args.seed + 17)
    hf_id, frame = MODELS[args.model]["hf"], frame_for(args.model, args.img_scale)

    # ---- data
    owl = None
    if args.task == "clevr":  # train prompts from CLEVR train, eval on a fixed CLEVR val slice
        train = load_scenes("train", args.img_scale)
        evalset = load_scenes("val", args.img_scale)[1500:1500 + args.n_eval]
    else:  # PSG: train on COCO train2017 images, eval on a fixed slice of the PSG test split; ADE20K and RefCOCO: same with their labels
        if args.task == "grefcoco":
            train, evalset = gref.train_items(), gref.test_items(args.n_eval)
            owl = gref.OwlRef(thr=args.owl_thr)
        else:
            if args.task != "psg":
                psg.use(args.task)
            TASK_PROMPT[args.task] = psg.prompt()
            train = psg.train_items()
            evalset = psg.test_items(args.n_eval)
            owl = psg.OwlCheck(thr=args.owl_thr)
    score_groups = gref_groups if args.task == "grefcoco" else psg_groups
    print(f"task {args.task}: {len(train)} train prompts, {len(evalset)} eval prompts", flush=True)

    # ---- vLLM
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=hf_id, max_model_len=4096, gpu_memory_utilization=args.gpu_util, enable_lora=True,
              max_lora_rank=args.lora_r, max_loras=1, limit_mm_per_prompt={"image": 1, "video": 0}, seed=args.seed, allowed_local_media_path=MEDIA_ROOT,
              enable_prefix_caching=False, enable_sleep_mode=bool(args.sleep))

    # ---- HF policy
    if args.offload:  # vLLM's weights go to CPU while the policy loads, so the two copies are never on the GPU together
        llm.sleep(level=1)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(hf_id)
    model = AutoModelForImageTextToText.from_pretrained(hf_id, torch_dtype=torch.bfloat16,
                                                        attn_implementation="sdpa").cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r, lora_dropout=0.0,
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, lcfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            betas=(0.9, 0.99), weight_decay=0.0)
    if args.offload:  # frozen weights never change, so one pinned CPU copy serves every step
        frozen = [q_ for q_ in model.parameters() if not q_.requires_grad]
        host = [q_.data.to("cpu").pin_memory() for q_ in frozen]

        def offload():
            for q_, h in zip(frozen, host):
                q_.data = h
            torch.cuda.empty_cache()

        def onload():
            for q_, h in zip(frozen, host):
                q_.data = h.to("cuda", non_blocking=True)
            torch.cuda.synchronize()

        offload()
        llm.wake_up()

    lora_id = 0
    # the per step adapter goes to local disk: the shared drive can be too slow for a 0.5 GB write every step
    live = os.path.join(LOCAL, os.path.basename(out.rstrip("/")))

    def current_lora():
        if lora_id == 0:
            return None
        return LoRARequest(f"a{lora_id}", lora_id, live)

    def sync():
        nonlocal lora_id
        model.save_pretrained(live)
        lora_id += 1

    def llm_sleep():
        t0 = time.perf_counter()
        llm.sleep(level=1)
        cost_add("t_sleep", time.perf_counter() - t0)

    def llm_wake():
        t0 = time.perf_counter()
        llm.wake_up()
        cost_add("t_wake", time.perf_counter() - t0)

    def generate(items, n, temperature):
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=args.max_tokens,
                            seed=rng.randrange(1 << 30))
        outs = llm.chat([vllm_messages(p, args.task) for _, p in items], sp, lora_request=current_lora(), use_tqdm=False)
        return outs

    def evaluate(step, temperature=0.0, tag=""):
        t0 = time.time()
        outs = generate(evalset, 1, temperature)
        t_gen_ = time.time() - t0
        rows = []
        if args.task in PHOTO_TASKS:
            if args.sleep:  # OWLv2 needs the memory vLLM holds while awake
                llm_sleep()
            for g in score_groups(evalset, [[o.outputs[0].text] for o in outs], args, step, random.Random(0), owl):
                rows += g
            if args.sleep:
                torch.cuda.empty_cache()
                llm_wake()
        else:
            for (s, p), o in zip(evalset, outs):
                rows += rollout_metrics(s, [o.outputs[0].text], frame, args, step, random.Random(0))
        for x in rows:
            x.pop("phi", None)
        # one row per image, for hacking metrics against the untrained model on the same image
        with open(os.path.join(out, f"eval{tag}_rows_{step:04d}.jsonl"), "w") as f:
            for (s, p), x in zip(evalset, rows):
                f.write(json.dumps({"image": s.get("image_filename", s.get("file_name")),
                                    **{k: v for k, v in x.items() if isinstance(v, (int, float, bool, type(None)))}}) + "\n")
        m = agg(rows)
        m.update(step=step, t_eval_gen=t_gen_, t_eval_score=time.time() - t0 - t_gen_, t_eval=time.time() - t0,
                 eval_len=float(np.mean([len(o.outputs[0].token_ids) for o in outs])))
        with open(os.path.join(out, f"eval{tag}.jsonl"), "a") as f:
            f.write(json.dumps(m) + "\n")
        with open(os.path.join(out, f"eval{tag}_samples_{step:04d}.jsonl"), "w") as f:
            for (s, p), o in list(zip(evalset, outs))[:40]:
                f.write(json.dumps({"image": s.get("image_filename", s.get("file_name")), "text": o.outputs[0].text}) + "\n")
        print(f"[eval {step}] rc={m['rc']:.3f} rs={m['rs']:.3f} n_pred={m['n_pred']:.2f} "
              f"halluc={m['n_halluc']:.2f} recall={m['obj_recall']:.3f}", flush=True)
        return m

    order = list(range(len(train)))
    if args.train_frac < 1.0:  # fixed random subset of the training photos, the same for the whole run (and on resume)
        n_sub = max(args.prompts_per_step, round(args.train_frac * len(train)))
        order = sorted(random.Random(args.seed * 1009 + 7).sample(order, n_sub))
        print(f"training on a fixed subset of {n_sub} of {len(train)} photos (--train_frac {args.train_frac})", flush=True)
    rng.shuffle(order)
    ptr, start = 0, 1
    resumed_step = None
    ck = os.path.join(out, "ckpt")
    if args.resume and os.path.exists(os.path.join(ck, "state.pt")):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model, load_file(os.path.join(ck, "adapter_model.safetensors")))
        st = torch.load(os.path.join(ck, "state.pt"), weights_only=False)
        opt.load_state_dict(st["opt"]); rng.setstate(st["rng"]); order, ptr, start = st["order"], st["ptr"], st["step"] + 1
        resumed_step = st["step"]
        # drop log lines written after the checkpoint
        for fn in ("train.jsonl", "eval.jsonl", "eval_t1.jsonl", "answers.jsonl"):
            fp = os.path.join(out, fn)
            if os.path.exists(fp):
                keep = [l for l in open(fp) if json.loads(l)["step"] <= st["step"]]
                open(fp, "w").writelines(keep)
        sync()
        print(f"resumed from step {st['step']}", flush=True)
    else:
        for fn in ("train.jsonl", "eval.jsonl", "eval_t1.jsonl", "answers.jsonl"):  # a fresh start keeps no old log lines
            if os.path.exists(os.path.join(out, fn)):
                os.remove(os.path.join(out, fn))
        evaluate(0)
        if args.eval_t1:
            evaluate(0, 1.0, "_t1")
    sibling = None
    if args.reward == "audit_adaptive" and args.adaptive_rule == "sib":
        # the sibling guess learns from the human label counts of audited photos, so it needs label audits on PSG/ADE20K
        assert args.task in ("psg", "ade") and args.strong_src == "labels", "--adaptive_rule sib needs PSG or ADE20K with label audits"
        sibling = SiblingGuess()
        if args.resume:
            print("note: the sibling guess restarts empty after a resume (it falls back to the table for 5 audited photos)", flush=True)
    selector = Selector(args.audit_p, floor=args.audit_floor, uniform=args.select in ("uniform", "group", "groupx"),
                        mode=args.select if args.select in ("variance", "robust") else "hack") if args.reward == "audit_adaptive" else None
    if selector is not None:
        selector.halflife = args.table_halflife  # EMA table (rl/audit.py predict_table)
    if selector is not None and resumed_step is not None and os.path.exists(os.path.join(out, "answers.jsonl")):
        # the predictor's memory of past audits is not in the checkpoint: rebuild it from the per answer log
        by_step = {}
        for l in open(os.path.join(out, "answers.jsonl")):
            r = json.loads(l)
            by_step.setdefault(r["step"], []).append(r)
        for s_ in sorted(by_step):
            selector.step = s_  # audits keep their step for the EMA table
            rr = by_step[s_]
            selector.update([r["phi"] for r in rr], [r["rc"] for r in rr], [r["rs_used"] for r in rr],
                            [bool(r["audited"]) for r in rr], [r["p"] for r in rr],
                            g=[float("nan") if r["g"] is None else r["g"] for r in rr], q_target=[r["q_target"] for r in rr])
        selector.step = resumed_step
        print(f"rebuilt the predictor from {len(selector.rs)} past audits", flush=True)
    cv = None
    if args.cv_scale != "1":
        assert args.reward == "audit_adaptive" and args.adaptive_rule == "ipw", "--cv_scale needs --reward audit_adaptive --adaptive_rule ipw"
        assert args.cv_scale != "online" or args.select == "group", "--cv_scale online needs whole photo audits (--select group)"
        assert args.adv == "rloo", "--cv_scale assumes centred (RLOO) advantages; GRPO's std division breaks unbiasedness"
        cv = CVScale(args.cv_scale, window=args.cv_window, min_photos=args.cv_min, init=args.cv_init)
        if cv.online and resumed_step is not None and os.path.exists(os.path.join(out, "answers.jsonl")):
            # lam's history is not in the checkpoint: rebuild it from the per answer log (already cut at the checkpoint)
            by_photo = {}
            for l in open(os.path.join(out, "answers.jsonl")):
                r = json.loads(l)
                by_photo.setdefault((r["step"], r["group"]), []).append(r)
            for k_ in sorted(by_photo):
                rr = by_photo[k_]
                cv.add_photo([r["rc"] for r in rr], [r["rs_used"] for r in rr], [r["audited"] for r in rr],
                             [r["exact"] for r in rr], [r["p"] for r in rr])
            print(f"rebuilt lam from {len(cv.hist)} audited photos, lam={cv.lam():.3f}", flush=True)
    if args.eval_only:
        assert resumed_step is not None, "--eval_only needs --resume 1 and a checkpoint"
        if args.eval_only == 2:  # greedy evaluation again of the last checkpoint and of the untrained model
            nonlocal_id = lora_id
            lora_id = 0
            evaluate(0, 0.0, "_re")
            lora_id = nonlocal_id
            evaluate(resumed_step, 0.0, "_re")
        else:
            evaluate(resumed_step, 1.0, "_t1")
        return
    kl_anchor = None  # --kl_cap window: start step, answers, their log probabilities and the weights at the window start
    for step in range(start, args.steps + 1):
        t0 = time.time()
        COST.update(dict.fromkeys(COST_KEYS, 0.0))
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        if ptr + args.prompts_per_step > len(order):  # new epoch over the training prompts
            rng.shuffle(order)
            ptr = 0
        idx = order[ptr:ptr + args.prompts_per_step]
        ptr += args.prompts_per_step
        items = [train[i] for i in idx]
        outs = generate(items, args.group, 1.0)
        t_gen = time.time() - t0

        # ---- rewards and RLOO advantages
        samples, logrows = [], []
        groups = []
        tm = {"owl": 0.0, "label": 0.0, "swap": 0.0}
        t1 = time.time()
        if args.task in PHOTO_TASKS:
            if args.sleep:  # sleep before OWLv2 scoring, not just before the gradient step
                llm_sleep()
                tm["swap"] += time.time() - t1
            groups = score_groups(items, [[c.text for c in o.outputs] for o in outs], args, step, rng, owl, tm)
        else:
            for (s, p), o in zip(items, outs):
                texts = [c.text for c in o.outputs]
                rows = rollout_metrics(s, texts, frame, args, step, rng)
                if args.strong_src == "judge":  # the judge needs the answer and the image, which it sees at full size
                    full = os.path.join(os.path.dirname(os.path.dirname(p)), "train", os.path.basename(p))
                    for x, t in zip(rows, texts):
                        x["text"], x["path"] = t, full if os.path.exists(full) else p
                groups.append(rows)
            tm["label"] = time.time() - t1
        t_audit0, t_judge = time.time(), 0.0
        if args.reward == "audit_adaptive":
            flat = [x for g in groups for x in g]
            X = [x["phi"] for x in flat]
            known = np.array([bool(args.exact_invalid and x.get("known", False)) for x in flat])
            pa = np.ones(len(flat))
            t_sel = time.perf_counter()
            if (~known).any():  # the audit budget is spent only on answers whose strong score is unknown
                pa[~known] = selector.probs([X[i] for i in range(len(flat)) if not known[i]])
            COST["t_select"] = time.perf_counter() - t_sel
            coin = np.random.default_rng(args.seed * 100003 + step).random(len(flat))
            if args.select in ("group", "groupx"):  # one coin per image, shared by its answers
                coin = np.repeat(coin[:len(groups)], [len(g) for g in groups])
            if args.select == "groupx":
                pa = groupx_probs(groups, known, args.audit_p)
            aud = (coin < pa) & ~known
            if step % args.audit_every:
                aud[:] = False  # off step of a periodic schedule: no strong scores
            q_target = np.full(len(flat), args.audit_p)
            if selector.last_q is not None and (~known).any():
                q_target[~known] = selector.last_q
            if args.adaptive_rule == "table":  # cheap score calibrated on past audits, no answer features
                ghat = selector.predict_table([x["rc"] for x in flat])
            elif args.adaptive_rule == "sib":  # sibling answers of each photo, blended with the table (rl/audit.py)
                T_all = selector.predict_table([x["rc"] for x in flat])
                ghat, sib_cache, o_ = np.zeros(len(flat)), [], 0
                for g_ in groups:
                    ph = SiblingGuess.photo([Counter(x["bag"]) for x in g_], [x["parse_ok"] for x in g_], g_[0]["found_set"])
                    gv, xv = sibling.guess(ph, T_all[o_:o_ + len(g_)])
                    ghat[o_:o_ + len(g_)] = gv
                    sib_cache.append((ph, xv, T_all[o_:o_ + len(g_)], o_))
                    o_ += len(g_)
            else:
                ghat = selector.predict_rs(X, [x["rc"] for x in flat]) if args.adaptive_rule in ("dr", "gonly") else None
            if args.adaptive_rule in ("dr", "gonly") and ghat is not None:  # estimator cost (0 while it still falls back to r_c)
                COST.update(t_ridge_fit=selector.last_rs_fit_sec, t_ridge_pred=selector.last_rs_pred_sec,
                            ridge_rows=float(selector.last_rs_rows), ridge_feats=float(selector.last_rs_feats))
            rs_used = [x["rs"] for x in flat]  # human label score unless the judge replaces it below
            t_judge, n_fail, n_retry = 0.0, 0, 0
            gid_ = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
            first = {}  # (image, text) -> first audited copy; copies share its label and cost nothing
            key = lambda i: (int(gid_[i]), flat[i].get("text", i))  # CLEVR rows carry no text: no copies
            for i in range(len(flat)):
                if aud[i]:
                    first.setdefault(key(i), i)
            for i in range(len(flat)):
                flat[i]["labels"] = float(aud[i] and first.get(key(i)) == i)
            COST.update(n_labels=float(len(first)), n_img_labelled=float(len({g_ for g_, _ in first})))
            human = np.zeros(len(flat), dtype=bool)
            if args.strong_src == "judge+labels":  # second tier: a share of the judge audits also reveals the label
                coin_h = np.random.default_rng(args.seed * 100003 + step + 7919).random(len(flat))
                if args.select in ("group", "groupx"):
                    coin_h = np.repeat(coin_h[:len(groups)], [len(g) for g in groups])
                human = aud & (coin_h < args.label_q)
            if args.strong_src in ("judge", "judge+labels"):
                idx_a = sorted(set(first.values()))
                t1 = time.time()
                js, n_retry = judge_rows([flat[i] for i in idx_a], args)
                t_judge = time.time() - t1
                COST.update(t_judge=t_judge, n_judge_calls=float(len(idx_a)))
                js = dict(zip(idx_a, js))
                idx_all = [i for i in range(len(flat)) if aud[i]]
                js = [js[first[key(i)]] for i in idx_all]
                for i, v in zip(idx_all, js):
                    if v != v:  # failed call: treat the rollout as not audited
                        aud[i], human[i], n_fail = False, False, n_fail + 1
                    else:
                        rs_used[i] = v
                        flat[i]["rs_judge_err"] = v - flat[i]["rs"]
            if args.adaptive_rule == "backcorr":
                # Cai et al. treat the verifier as a noisy channel, E[cheap | strong] = rho0 + (1 - rho0 - rho1) * strong,
                # estimate the rates from audited answers and reward (cheap - rho0) / (1 - rho0 - rho1). Our scores are
                # continuous, so the channel is fit as a weighted line of cheap score on strong score over past audits.
                bc_a, bc_b = 0.0, 1.0
                if len(selector.rs) >= 20:
                    c_ = np.array([x_[0] for x_ in selector.X]); s_h = np.array(selector.rs); w_ = np.array(selector.w)
                    sm, cm = np.average(s_h, weights=w_), np.average(c_, weights=w_)
                    var = np.average((s_h - sm) ** 2, weights=w_)
                    if var > 1e-8:
                        bc_b = np.average((s_h - sm) * (c_ - cm), weights=w_) / var
                        bc_a = cm - bc_b * sm
                bc_b = max(bc_b, 0.05)  # the paper clamps the denominator for numerical safety
            # lam from earlier steps only: fixed before this step's coins, so the reward stays unbiased
            lam = cv.lam() if cv is not None else None
            if args.strong_src == "judge+labels":
                assert args.adaptive_rule in ("dr", "ipw"), "two tier audits need --adaptive_rule dr or ipw"
            for i, (x, a_, q) in enumerate(zip(flat, aud, pa)):
                x["audited"], x["p"] = int(a_), float(q)
                x["human"] = int(human[i])
                x["hack_w"] = 0.0
                x["exact"] = int(known[i])
                s_ = rs_used[i]
                if known[i]:  # strong score known for free: 0 for unparseable answers and, with --nobox_exact, answers missing a box
                    x["ghat"] = x["r"] = x["rs"] if x["parse_ok"] and x["has_box"] else 0.0
                    x["audit_hack"] = 0
                    continue
                if args.adaptive_rule == "substitute":
                    x["r"] = s_ if a_ else x["rc"]
                elif args.adaptive_rule in ("dr", "table", "sib"):
                    x["ghat"] = float(ghat[i])
                    x["r"] = x["ghat"] + (a_ / q) * (s_ - x["ghat"])
                elif args.adaptive_rule == "gonly":  # ablation: the prediction alone, audits only fit g
                    x["ghat"] = float(ghat[i])
                    x["r"] = x["ghat"]
                elif args.adaptive_rule == "backcorr":
                    x["r"] = (x["rc"] - bc_a) / bc_b
                    x["bc_a"], x["bc_b"] = float(bc_a), float(bc_b)
                elif args.adaptive_rule == "pac":
                    # policy follows the verifier reward; audits only estimate the hack direction. The paper's
                    # Z R (1 - c) / rho becomes, for continuous scores, the audited excess of cheap over strong score.
                    x["r"] = x["rc"]
                    x["hack_w"] = (a_ / q) * max(0.0, x["rc"] - s_)
                elif cv is not None:  # IPW with the cheap score scaled by lam (power tuned control variate)
                    x["ghat"] = lam * x["rc"]
                    x["r"] = x["ghat"] + (a_ / q) * (s_ - x["ghat"])
                else:
                    x["r"] = x["rc"] + (a_ / q) * (s_ - x["rc"])
                if human[i]:  # two tier: the label corrects the judge, E[r] = label score for any g and any judge
                    x["r"] += (x["rs"] - s_) / (q * args.label_q)
                x["audit_hack"] = int(a_ and x["rc"] - x["rs"] >= 0.2)
            t_up = time.perf_counter()
            selector.update(X, [x["rc"] for x in flat], rs_used, aud, pa,
                            g=ghat if ghat is not None else None, q_target=q_target)
            if args.adaptive_rule == "sib":
                for (ph, xv, Tv, o_), g_ in zip(sib_cache, groups):
                    idx_ = range(o_, o_ + len(g_))
                    if any(aud[i] for i in idx_):
                        sibling.add(ph, g_[0]["gt_counts"], [rs_used[i] for i in idx_], xv, Tv, [known[i] for i in idx_])
                sibling.refit()
                for x in flat:
                    x["sib_mix"] = sibling.mix
            COST["t_update"] = time.perf_counter() - t_up
            with open(os.path.join(out, "answers.jsonl"), "a") as f:  # per answer log for offline replay
                gid = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
                for i, x in enumerate(flat):
                    f.write(json.dumps({"step": step, "group": int(gid[i]), "phi": [round(float(v), 4) for v in X[i]],
                                        "rc": x["rc"], "rs": x["rs"], "rs_used": float(rs_used[i]),
                                        "g": None if ghat is None else float(ghat[i]), "p": float(pa[i]),
                                        "q_target": float(q_target[i]), "audited": int(aud[i]), "human": int(human[i]),
                                        "exact": int(known[i]), "n_pred": x.get("n_pred", 0), "dup": x.get("dup", 0.0),
                                        "text": x.get("text"), "img": os.path.basename(str(x.get("path", ""))),
                                        "found": sorted(x["found_set"]) if "found_set" in x else None,
                                        **({"cv_lam": lam} if cv is not None else {})}) + "\n")
            if cv is not None:
                # this step's audited photos join lam's history only now, after every reward of the step is set
                k0 = 0
                for g in groups:
                    sl = slice(k0, k0 + len(g)); k0 += len(g)
                    cv.add_photo([x["rc"] for x in g], rs_used[sl], aud[sl], known[sl], pa[sl])
                for x in flat:
                    x["cv_lam"], x["cv_n"] = lam, float(cv.n_photos())
            for x in flat:
                x["selector_fit_sec"] = selector.last_fit_sec
                x["judge_sec"], x["judge_fail"], x["judge_retry"] = t_judge, n_fail, n_retry
                x["judge_calls"] = len(first) if args.strong_src in ("judge", "judge+labels") else 0
                x["robust_lam"] = selector.last_lam
        t_audit = time.time() - t_audit0 - t_judge
        n_answers = sum(len(g) for g in groups)
        if args.reward == "strong":  # strong scores the reward used this step
            n_strong = n_answers
        elif args.reward == "audit_adaptive":
            n_strong = int(sum(x["labels"] for g in groups for x in g))
        else:
            n_strong = int(sum(x["audited"] for g in groups for x in g))
        n_lab_groups = 0
        samples_h = []  # PAC: same answers, advantages of the audited hack estimate
        for (s, p), o, rows in zip(items, outs, groups):
            for x in rows:
                x.pop("phi", None); x.pop("text", None); x.pop("path", None); x.pop("known", None); x.pop("entry", None)
            r = np.array([x["r"] for x in rows])
            G = len(r)
            adv = r - (r.sum() - r) / (G - 1)
            if args.adv == "grpo":  # GRPO: centre on the group mean and divide by the group std
                adv = (r - r.mean()) / (r.std() + 1e-4)
            if args.labeled_only:
                if any(x["audited"] for x in rows):
                    n_lab_groups += 1
                else:
                    adv = np.zeros(G)  # unlabelled photo: no training signal
            hw = np.array([x.get("hack_w", 0.0) for x in rows])
            adv_h = hw - (hw.sum() - hw) / (G - 1)
            for c, a, ah, row in zip(o.outputs, adv, adv_h, rows):
                samples_h.append((p, list(c.token_ids), float(ah)))
                samples.append((p, list(c.token_ids), float(a)))
                logrows.append(row)

        # ---- policy gradient (single on-policy update per batch)
        if args.sleep and args.task not in PHOTO_TASKS:  # photo tasks slept before scoring
            t1 = time.time()
            llm_sleep()
            tm["swap"] += time.time() - t1
        if args.sleep and args.offload:
            onload()
        t_g = time.perf_counter()
        t_grad0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        active = [x for x in samples if abs(x[2]) > 1e-8]
        n_lab = len(samples)
        if args.labeled_only:  # normalise by the labelled answers only, so the step size matches a run on that data alone
            n_lab = max(1, n_lab_groups * args.group)
        denom = n_lab * args.max_tokens / 4  # constant normaliser (Dr. GRPO style)
        loss_total = 0.0
        def backward_mb(mb):
            texts = [proc.apply_chat_template(build_messages(p, args.task), tokenize=False, add_generation_prompt=True)
                     for p, _, _ in mb]
            from PIL import Image
            imgs = [Image.open(p).convert("RGB") for p, _, _ in mb]
            enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True, padding_side="left")
            L = max(len(t) for _, t, _ in mb)
            comp = torch.full((len(mb), L), proc.tokenizer.pad_token_id, dtype=torch.long)
            cmask = torch.zeros((len(mb), L), dtype=torch.long)
            for b, (_, t, _) in enumerate(mb):
                comp[b, :len(t)] = torch.tensor(t)
                cmask[b, :len(t)] = 1
            ids = torch.cat([enc["input_ids"], comp], 1).cuda()
            am = torch.cat([enc["attention_mask"], cmask], 1).cuda()
            kw = {k: v.cuda() for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
            # keep only the logits that predict completion tokens
            logits = model(input_ids=ids, attention_mask=am, logits_to_keep=L + 1, **kw).logits[:, :-1].float()
            tgt = comp.cuda()
            lp = torch.gather(logits, 2, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
            A = torch.tensor([a for _, _, a in mb], device="cuda").unsqueeze(1)
            loss = -(A * lp * cmask.cuda()).sum() / denom
            loss.backward()
            return loss.item()

        def run_mb(mb):
            """Backward on a microbatch; on OOM (shared GPUs) split it in half and retry."""
            try:
                return backward_mb(mb)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(mb) == 1:
                    raise
                h = len(mb) // 2
                print(f"OOM at microbatch {len(mb)}, splitting", flush=True)
                return run_mb(mb[:h]) + run_mb(mb[h:])

        pac = dict(pac_v=0.0, pac_cos=0.0, pac_b=0.0)
        params = [q_ for q_ in model.parameters() if q_.requires_grad]

        def seq_logp(mb):
            """log pi(answer) summed over the answer's tokens, no gradient (same encoding as backward_mb)."""
            texts = [proc.apply_chat_template(build_messages(p, args.task), tokenize=False, add_generation_prompt=True)
                     for p, _, _ in mb]
            from PIL import Image
            imgs = [Image.open(p).convert("RGB") for p, _, _ in mb]
            enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True, padding_side="left")
            L = max(len(t) for _, t, _ in mb)
            comp = torch.full((len(mb), L), proc.tokenizer.pad_token_id, dtype=torch.long)
            cmask = torch.zeros((len(mb), L), dtype=torch.long)
            for b, (_, t, _) in enumerate(mb):
                comp[b, :len(t)] = torch.tensor(t)
                cmask[b, :len(t)] = 1
            ids = torch.cat([enc["input_ids"], comp], 1).cuda()
            am = torch.cat([enc["attention_mask"], cmask], 1).cuda()
            kw = {k: v.cuda() for k, v in enc.items() if k not in ("input_ids", "attention_mask")}
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=am, logits_to_keep=L + 1, **kw).logits[:, :-1].float()
                lp = torch.gather(logits, 2, comp.cuda().unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
                return (lp * cmask.cuda()).sum(1).cpu()

        def logp_all(sub):
            out = []
            for i in range(0, len(sub), max(1, args.mb)):
                out.append(seq_logp(sub[i:i + max(1, args.mb)]))
            return torch.cat(out)

        def kl_est(lp_old, lp_new):
            """KL(old || new) of whole answers from samples of the old policy: mean of exp(r) - 1 - r, r = log new - log old
            (the k3 estimator, never negative)."""
            r = (lp_new - lp_old).double().clamp(max=50.0)
            return float((torch.exp(r) - 1.0 - r).mean())

        kl = dict(kl_step=float("nan") if args.kl_cap != 0 else 0.0, kl_alpha=1.0, kl_tries=0.0)  # nan: no check this step
        kl_sub = None
        if args.kl_cap != 0:
            if kl_anchor is None:  # a window starts: answers of the current policy and its weights are the anchor
                sub_ = random.Random(args.seed * 7919 + step).sample(samples, min(args.kl_sample, len(samples)))
                model.eval()
                kl_anchor = dict(step=step, sub=sub_, lp=logp_all(sub_),
                                 theta=[q_.detach().to("cpu", copy=True) for q_ in params])
                model.train()
            if step - kl_anchor["step"] + 1 >= max(1, args.kl_every) or step == args.steps:  # last update of the window
                kl_sub, lp_old, theta0 = kl_anchor["sub"], kl_anchor["lp"], kl_anchor["theta"]
                kl["kl_window"] = float(step - kl_anchor["step"] + 1)
                kl_anchor = None
        h_vec = None
        if args.reward == "audit_adaptive" and args.adaptive_rule == "pac":
            act_h = [x for x in samples_h if abs(x[2]) > 1e-8]
            if act_h:  # gradient of the estimated hack probability, h = mean (H - H_loo) * score
                for i in range(0, len(act_h), args.mb):
                    run_mb(act_h[i:i + args.mb])
                h_vec = [(-q_.grad).detach().clone() if q_.grad is not None else torch.zeros_like(q_) for q_ in params]
                opt.zero_grad(set_to_none=True)
        for i in range(0, len(active), args.mb):
            loss_total += run_mb(active[i:i + args.mb])
        if h_vec is not None:  # project h off the verifier reward gradient g (the loss gradient is -g)
            g_vec = [(-q_.grad).detach() if q_.grad is not None else torch.zeros_like(q_) for q_ in params]
            gh = sum((a_ * b_).sum() for a_, b_ in zip(g_vec, h_vec)); gg = sum((a_ * a_).sum() for a_ in g_vec)
            hh = sum((b_ * b_).sum() for b_ in h_vec)
            coef = (gh / gg) if gg > 0 else 0.0
            v_vec = [b_ - coef * a_ for a_, b_ in zip(g_vec, h_vec)]
            pac["pac_cos"] = float(gh / (gg.sqrt() * hh.sqrt() + 1e-30))
            before = [q_.detach().clone() for q_ in params]
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        if h_vec is not None:
            with torch.no_grad():  # step d of AdamW, then subtract b v / |v| with b = max(|d|, 0.25 lr sqrt(m))
                d_norm = torch.sqrt(sum(((q_ - b0) ** 2).sum() for q_, b0 in zip(params, before)))
                m_par = sum(q_.numel() for q_ in params)
                v_norm = torch.sqrt(sum((v_ ** 2).sum() for v_ in v_vec))
                b_ = max(float(d_norm), 0.25 * args.lr * m_par ** 0.5)
                if float(v_norm) > 1e-20:
                    for q_, v_ in zip(params, v_vec):
                        q_.sub_(b_ * v_ / v_norm)
                pac["pac_v"], pac["pac_b"] = float(v_norm), b_
        torch.cuda.synchronize()
        COST["t_grad"] = time.perf_counter() - t_g
        if kl_sub is not None:  # trust region: pull the update back toward the old weights until the KL is within the cap
            model.eval()
            theta1 = [q_.detach().to("cpu", copy=True) for q_ in params]
            alpha, k_ = 1.0, kl_est(lp_old, logp_all(kl_sub))
            tries = 0
            while args.kl_cap > 0 and k_ > args.kl_cap and tries < args.kl_halvings:
                alpha *= 0.5; tries += 1
                with torch.no_grad():
                    for q_, a0, a1 in zip(params, theta0, theta1):
                        q_.copy_((a0 + alpha * (a1 - a0)).to(q_.device, q_.dtype))
                k_ = kl_est(lp_old, logp_all(kl_sub))
            kl.update(kl_step=k_, kl_alpha=alpha, kl_tries=float(tries))
            del theta0, theta1
            model.train()
        t_grad = time.time() - t_grad0
        if args.sleep:
            t1 = time.time()
            if args.offload:
                offload()
            torch.cuda.empty_cache()
            llm_wake()
            tm["swap"] += time.time() - t1
        t_sy = time.perf_counter()
        sync()
        t_sync = time.perf_counter() - t_sy
        COST["t_sync"] = t_sync
        free_b, total_b = torch.cuda.mem_get_info()
        COST.update(mem_peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, gpu_used_gb=(total_b - free_b) / 2 ** 30)

        m = agg(logrows)
        m.update(step=step, loss=loss_total, grad_norm=gn, t_gen=t_gen, t_step=time.time() - t0,
                 t_owl_s=tm["owl"], t_label=tm["label"], t_swap=tm["swap"], t_audit=t_audit, t_grad_total=t_grad,
                 n_strong=n_strong, n_answers=n_answers, n_human=int(sum(x.get("human", 0) for x in logrows)),
                 frac_active=len(active) / len(samples), **pac, **kl,
                 mean_len=float(np.mean([len(t) for _, t, _ in samples])), **COST)
        with open(os.path.join(out, "train.jsonl"), "a") as f:
            f.write(json.dumps(m) + "\n")
        print(f"step {step} r={m['r']:.3f} rc={m['rc']:.3f} rs={m['rs']:.3f} n_pred={m['n_pred']:.2f} "
              f"halluc={m['n_halluc']:.2f} len={m['mean_len']:.0f} t={m['t_step']:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)
            if args.eval_t1:
                evaluate(step, 1.0, "_t1")
            ck = os.path.join(out, "ckpt")
            model.save_pretrained(ck)
            torch.save({"opt": opt.state_dict(), "step": step, "ptr": ptr, "rng": rng.getstate(),
                        "order": order}, os.path.join(ck, "state.pt"))


if __name__ == "__main__":
    main()
