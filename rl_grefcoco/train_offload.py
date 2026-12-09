"""rl_grefcoco/train.py on one GPU too small for two copies of the model (e.g. Qwen2.5-VL-7B on a 40 GB GPU).

rl_grefcoco/train.py keeps the policy on the GPU next to vLLM's own copy, which needs about 2 x 16.6 GB at 7B.
This runs rl_grefcoco/train.py unchanged and keeps the policy in CPU memory except during the gradient step:
the policy and its optimizer state move to the GPU when the gradient step starts (vLLM is asleep by
then, --sleep 1), and back before vLLM wakes up. Training is identical; each move of the 7B policy takes a
few seconds. The same holds on a GPU shared with the judge server, where the 3B policy needs the room.
The wrapper also moves the OWLv2 detector of the object listing tasks (verifier/psg.py OwlCheck) off the GPU
for the gradient step. The gRefCOCO detector (verifier/grefcoco.py OwlRef) is not hooked and stays on the GPU;
the paper's gRefCOCO runs were made this way.

With --strong_src judge it also installs rl_grefcoco/judge_guard.py (retries for the judge server).

JUDGE_SLEEP=1 time-shares the GPU with the judge server, for a policy too large to sit next to the awake
judge (7B next to the 32B AWQ judge on 40 GB). The judge is needed only while audited answers are scored,
when vLLM is asleep and the policy is in CPU memory. So the judge is put to sleep (its weights to CPU
memory) before the run starts, woken when the trainer asks it for scores, and put back to sleep before
the gradient step and before vLLM wakes up. The judge server must run with --enable-sleep-mode and
VLLM_SERVER_DEV_MODE=1 (for its /sleep and /wake_up endpoints).

Usage: the arguments of rl_grefcoco/train.py; --sleep 1 is required. gRefCOCO at 7B on 40 GB, CARE with labels
(scripts/launch.py builds this command; kappa is the measured KL cap, see results/kl_caps.json):
  python rl_grefcoco/train_offload.py --name gtk7_kl1_s0 --model qwen25vl7b --gpu_util 0.7 --mb 4 \
      --task grefcoco --steps 60 --eval_every 20 --n_eval 300 --sleep 1 --nobox_rule 1 --eval_t1 0 --seed 0 \
      --reward audit_adaptive --rep_feats 1 --adaptive_rule table --table_halflife 10 --audit_p 0.1 \
      --select group --strong_src labels --kl_every 1 --kl_cap 0.050
"""
import os
import runpy
import sys
import urllib.request

import torch

STATE = {"model": None, "opts": [], "owls": [], "asleep": False}
JUDGE = {"base": None, "awake": True}  # base: judge server URL without /v1, set with JUDGE_SLEEP=1


def judge_post(path):
    urllib.request.urlopen(urllib.request.Request(JUDGE["base"] + path, method="POST"), timeout=900).read()


def judge_wake():
    if JUDGE["base"] and not JUDGE["awake"]:
        judge_post("/wake_up")
        JUDGE["awake"] = True


def judge_sleep():
    if JUDGE["base"] and JUDGE["awake"]:
        judge_post("/sleep?level=1")
        JUDGE["awake"] = False


def to_gpu():
    m = STATE["model"]
    if m is None:
        return
    m.to("cuda")
    for opt in STATE["opts"]:  # a resumed optimizer loads its state next to the parameters, on the CPU
        for s in opt.state.values():
            for k, v in s.items():
                if torch.is_tensor(v) and k != "step" and not v.is_cuda:
                    s[k] = v.cuda()


def to_cpu():
    m = STATE["model"]
    if m is None:
        return
    m.to("cpu")
    torch.cuda.empty_cache()


def owls_to(device):
    for o in STATE["owls"]:
        o.model.to(o.device if device == "home" else device)
    if device == "cpu" and STATE["owls"]:
        torch.cuda.empty_cache()


def install():
    from transformers import AutoModelForImageTextToText
    from vllm import LLM
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from verifier import psg

    load = AutoModelForImageTextToText.from_pretrained

    def from_pretrained(*a, **k):
        m = load(*a, **k)
        STATE["model"] = m

        def stay_on_cpu(*_, **__):  # the trainer calls .cuda() right after loading
            del m.cuda
            return m
        m.cuda = stay_on_cpu

        def train(mode=True):  # the trainer calls model.train() when the gradient step starts
            if mode and STATE["asleep"]:  # only while vLLM does not hold its memory
                judge_sleep()
                owls_to("cpu")
                to_gpu()
            return torch.nn.Module.train(m, mode)
        m.train = train
        return m
    AutoModelForImageTextToText.from_pretrained = from_pretrained

    class AdamW(torch.optim.AdamW):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            STATE["opts"].append(self)
    torch.optim.AdamW = AdamW

    owl_init = psg.OwlCheck.__init__

    def owl_register(self, *a, **k):
        owl_init(self, *a, **k)
        STATE["owls"].append(self)
    psg.OwlCheck.__init__ = owl_register

    sleep, wake_up = LLM.sleep, LLM.wake_up

    def sleep_then_score(self, *a, **k):
        out = sleep(self, *a, **k)
        STATE["asleep"] = True
        owls_to("home")  # back for scoring, which follows every sleep
        return out

    def unload_then_wake(self, *a, **k):
        to_cpu()
        judge_sleep()
        STATE["asleep"] = False
        return wake_up(self, *a, **k)
    LLM.sleep, LLM.wake_up = sleep_then_score, unload_then_wake


def install_judge_sleep(args):
    import openai
    url = args[args.index("--judge_url") + 1] if "--judge_url" in args else "http://localhost:8011/v1"
    JUDGE["base"] = url.rstrip("/").removesuffix("/v1")
    judge_sleep()  # before vLLM starts and measures free memory; a no-op if the judge already sleeps
    print(f"judge at {JUDGE['base']} sleeps except while it scores audited answers", flush=True)
    base = openai.OpenAI

    class WakingOpenAI(base):  # the trainer creates one client per batch of judge calls
        def __init__(self, *a, **k):
            judge_wake()
            super().__init__(*a, **k)
    openai.OpenAI = WakingOpenAI


def main():
    args = sys.argv[1:]
    if "--sleep" not in args or args[args.index("--sleep") + 1:][:1] != ["1"]:
        sys.exit("rl_grefcoco/train_offload.py needs --sleep 1: the policy moves to the GPU only while vLLM sleeps")
    install()
    if "--strong_src" in args and args[args.index("--strong_src") + 1:][:1] == ["judge"]:
        import judge_guard  # retries for the judge server, see rl_grefcoco/judge_guard.py
        judge_guard.install()
        if os.environ.get("JUDGE_SLEEP") == "1":
            install_judge_sleep(args)
    train = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py")
    sys.argv = [train] + args
    runpy.run_path(train, run_name="__main__")


if __name__ == "__main__":
    main()
