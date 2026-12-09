"""Retries for the judge in the loop (rl_grefcoco/train.py --strong_src judge), without changing the trainer.

A failed judge call, a timeout or a reply without the verdict JSON makes an answer count as not audited, so
a struggling judge quietly weakens the run. This wraps the judge client that the trainer creates:
  - a failed call (connection error, timeout, server error) is retried with backoff; while the server
    does not answer, the guard waits for it to come back (up to JUDGE_WAIT seconds in total);
  - a reply cut off by the token limit is asked again with a larger limit (at most 1600 tokens, so the
    judge prompt plus the reply stays within the 4096 token context of scripts/serve_judge.sh);
  - a reply without a parseable verdict is asked again at a small temperature;
  - if the server stays unreachable, the run stops with an error (JUDGE_STRICT=1, default) instead of
    training on with fewer audits; resume it once the judge is back up.
A request the server rejects (HTTP 4xx) is not retried and still counts as a failure, as before.

The usage of the reply returned to the trainer is summed over all attempts (the cost log reads it).

Settings (environment variables): JUDGE_TRIES (default 5), JUDGE_WAIT (default 900), JUDGE_STRICT (default 1).

Usage: rl_grefcoco/train_offload.py installs it whenever --strong_src judge is given. Without offloading:
  python rl_grefcoco/judge_guard.py <arguments of rl_grefcoco/train.py>
"""
import json
import os
import re
import runpy
import sys
import time
import urllib.request

TRIES = int(os.environ.get("JUDGE_TRIES", 5))
WAIT = float(os.environ.get("JUDGE_WAIT", 900))
STRICT = os.environ.get("JUDGE_STRICT", "1") == "1"


class JudgeDown(SystemExit):
    """Raised from a judge call when the server stays unreachable; ends the run (not caught by the trainer)."""


def verdict_ok(text):
    """The same check as psg.judge_score: a JSON object somewhere in the reply."""
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return isinstance(json.loads(m.group(0)), dict) if m else False
    except json.JSONDecodeError:
        return False


def server_up(base_url):
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10):
            return True
    except Exception:  # noqa: BLE001
        return False


def guarded(create, base_url, sleep=time.sleep, up=server_up):
    """Wrap client.chat.completions.create with retries; the result is what create returned last."""
    import openai
    transient = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)

    def call(*a, **k):
        k = dict(k)
        waited, out = 0.0, None
        tok = [0, 0]  # prompt and output tokens over all attempts, so the cost log counts retries too
        for attempt in range(TRIES):
            try:
                out = create(*a, **k)
                use = getattr(out, "usage", None)
                if use is not None:
                    tok[0] += use.prompt_tokens or 0; tok[1] += use.completion_tokens or 0
                    use.prompt_tokens, use.completion_tokens = tok
            except transient as e:
                print(f"judge call failed ({type(e).__name__}), retry {attempt + 1}/{TRIES}", flush=True)
                while not up(base_url) and waited < WAIT:  # wait for the server to come back
                    sleep(10)
                    waited += 10
                if waited >= WAIT and not up(base_url):
                    break
                sleep(min(30, 2 ** attempt))
                continue
            choice = out.choices[0]
            if choice.finish_reason == "length" and attempt + 1 < TRIES:  # verdict cut off
                k["max_tokens"] = min(2 * k.get("max_tokens", 800), 1600)  # prompt (~2k) + 1600 fits the 4096 limit
                continue
            if not verdict_ok(choice.message.content) and attempt + 1 < TRIES:  # no readable verdict
                k["temperature"] = 0.2
                continue
            return out
        if out is not None:
            return out  # a reply came back but stayed unreadable: the trainer counts it as a failure
        if STRICT:
            raise JudgeDown(f"judge server at {base_url} unreachable after {TRIES} tries and {waited:.0f} s of "
                            "waiting; stopping instead of training on with fewer audits (resume once it is back)")
        raise RuntimeError(f"judge server at {base_url} unreachable")  # counted as a failure by the trainer

    return call


def install():
    import openai
    base = openai.OpenAI

    class GuardedOpenAI(base):
        def __init__(self, *a, **k):
            k.setdefault("max_retries", 0)  # retries happen in guarded()
            super().__init__(*a, **k)
            self.chat.completions.create = guarded(self.chat.completions.create, str(self.base_url))
    openai.OpenAI = GuardedOpenAI


def main():
    install()
    train = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py")
    sys.argv = [train] + sys.argv[1:]
    runpy.run_path(train, run_name="__main__")


if __name__ == "__main__":
    main()
