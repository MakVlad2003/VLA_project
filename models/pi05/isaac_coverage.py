"""Check the coverage prompt on mark-pc. Only --simulate submits Isaac requests."""

import argparse
from contextlib import nullcontext
import fcntl
import hashlib
from pathlib import Path
import runpy
import shutil
import sys

import torch

from isaac_prompt import match_training_prompt
from isaac_protocol import SUFFIX, extended_rollout, score_trial


STORAGE = Path("/home/makarov_vd/VLA_storage")
JOB = STORAGE / "runs/pi05_coverage_eval_20261217"
CHECKPOINTS = STORAGE / "checkpoints/pi05/expert/sim-only/so101-sim-expert-coverage-20261217-continuation"
sys.path.insert(0, str(JOB))

from agent import Agent, JOB as PILOT, PiTokenizer, TASK, TOKENIZER
from eval_smol import MAIL, read, save
from lerobot.processor import PolicyProcessorPipeline


def check_prompt(pre):
    batch = {"observation.state": torch.tensor([[3., -87., 68., 73., -84., 5.340303],
                                               [12.1, -13.7, 30.2, 73.4, -5.7, 21.9]]),
             "task": [TASK, TASK]}
    for cam in ("front", "wrist"):
        batch["observation.images." + cam] = torch.zeros((2, 3, 224, 224))
    processed = pre(batch)
    # Fingerprints from the actual LeRobot 0.4.4 training pipeline on these two states.
    expected = {"observation.state": "d6a7b3676ad57b", "observation.language.tokens": "846f8015569f19",
                "observation.language.attention_mask": "a8d971aaf582a8"}
    for key, prefix in expected.items():
        data = processed[key].detach().cpu().contiguous().numpy().tobytes()
        if not hashlib.sha256(data).hexdigest().startswith(prefix):
            raise ValueError(f"Training input mismatch: {key}")
    print("TRAINING_PROMPT_OK", flush=True)


def evaluate(checkpoint, step, extended=False, wait=False):
    helper = runpy.run_path(str(PILOT / "eval_pi05_train_preprocess/run.py"))

    class MatchedAgent(Agent):
        def predict(self, obs):
            views = {cam: helper["train_image"](obs[cam]) for cam in ("front", "wrist")}
            return super().predict({**obs, **views})

    folder = JOB / (f"coverage_{step:06d}_prompt32" + ("_900" if extended else ""))
    folder.mkdir(exist_ok=True)
    label = f"pi05/sim_expert/step_{step:06d}/train_preprocess/actions_10/prompt32"
    if extended:
        label += SUFFIX.removeprefix("/prompt32")
    with (MAIL / "recovery-eval.lock").open("a") as lock:
        print("Waiting for exclusive Isaac slot", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        print("Exclusive Isaac slot acquired", flush=True)
        model = None
        rows = []
        for seed in range(229000, 229005):
            path = folder / f"{seed}.json"
            if path.exists():
                result = read(path)
            else:
                if shutil.disk_usage(folder).free < 5 * 2**30:
                    raise RuntimeError("Insufficient space for Isaac recording")
                if model is None:
                    import time
                    helper["wait_for_bridge"](time.monotonic() + 60)
                    model = MatchedAgent("sim_expert", checkpoint, step)
                    model.label = label
                    match_training_prompt(model.pre)
                    check_prompt(model.pre)
                    if model.policy.config.n_action_steps != 10:
                        raise ValueError("Unexpected action chunk execution length")
                layout = read(PILOT / "eval_10k" / f"V2_{seed}.json")["layout"]
                scope = extended_rollout(MAIL, label, folder) if extended else nullcontext()
                with scope:
                    result = helper["run_trial"](model, seed, layout, 10)
                if extended:
                    trace = STORAGE / "data/curobo_pick_place" / result["run"] / "policy_trace.json"
                    result = score_trial(result, read(trace))
            if result["model"] != label or result["seed"] != seed or result["video"]["queue_dropped"]:
                raise ValueError(f"Unexpected result for {seed}")
            if not path.exists():
                save(path, result)
            rows.append(result)
            summary = dict(checkpoint=str(checkpoint), trials=len(rows),
                           successes=sum(bool(row["success"]) for row in rows),
                           lifts=sum(row["height_m"] >= .035 for row in rows))
            if extended:
                summary["successes_by_protocol"] = {
                    name: sum(r["first_success_frame"][name] is not None for r in rows)
                    for name in result["first_success_frame"]}
            save(folder / "summary.json", summary)
            print(seed, result["stop_reason"], summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, default=18000)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--extended", action="store_true", help="Measure 20/30 s with 1/2 s stability")
    parser.add_argument("--wait", action="store_true", help="Queue on the shared Isaac lock")
    args = parser.parse_args()
    folder = CHECKPOINTS / f"step_{args.step:06d}"
    run = read(folder / "run.json")
    verified = read(folder / "verified.json")
    if run["step"] != args.step or verified["step"] != args.step or run["versions"]["lerobot"] != "0.4.4":
        raise ValueError("Unexpected checkpoint metadata")
    if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != run["tokenizer_sha256"]:
        raise ValueError("Unexpected tokenizer!")
    pre = PolicyProcessorPipeline.from_pretrained(
        folder, "policy_preprocessor.json", local_files_only=True,
        overrides={"tokenizer_processor": {"tokenizer": PiTokenizer()}, "device_processor": {"device": "cpu"}},
    )
    check_prompt(match_training_prompt(pre))
    if args.simulate:
        with (folder / "expert.safetensors").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != verified["expert_sha256"]:
                raise ValueError("Unexpected expert weights")
        evaluate(folder, args.step, args.extended, args.wait)


if __name__ == "__main__":
    main()
