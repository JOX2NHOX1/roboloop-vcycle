"""One policy process that answers many simulator processes in batches of a fixed size.

The weights and the sampling are those of the checkpoint. Every trial has its own noise generator, seeded as in the single-process
harness, and takes the draws it would take alone. The batch always has the same number of rows (empty rows are padded), so a trial's
actions do not depend on which other trials are answered with it. Against batch size 1 they differ by rounding only.
"""
import time

import numpy as np
import torch

from vcycle.harness import ACTOR_KEYS, Fatal, file_sha, load_policy

WAIT_S = 0.4  # a batch leaves when it is full or this long after its first request


class RowNoise:
    """Stands in for torch.randn inside one policy call: row i is drawn from generator i."""

    def __init__(self, generators):
        self.g, self.real = generators, torch.randn

    def __call__(self, *size, **kw):
        size = tuple(kw.pop("size", size[0] if size and not isinstance(size[0], int) else size))
        if kw.pop("generator", None) is not None or size[0] != len(self.g):
            raise RuntimeError("unexpected noise request")
        return torch.cat([self.real((1,) + size[1:], generator=g, **kw) for g in self.g])

    def __enter__(self):
        torch.randn = self

    def __exit__(self, *_):
        torch.randn = self.real


class BatchPolicy:
    def __init__(self, checkpoint, rows):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        with open(checkpoint, "rb") as f:  # the fingerprint is taken from the very file that is loaded, even if the path changes meanwhile
            same = f"/proc/self/fd/{f.fileno()}"
            self.policy, self.info = load_policy(same)
            self.info["checkpoint_sha256"] = file_sha(same)
        self.rows, self.generators = rows, [torch.Generator("cuda") for _ in range(rows)]
        self.idle = [torch.Generator("cuda") for _ in range(rows)]

    def __call__(self, requests):
        """requests: {row: (seed or None, observation arrays [1,2,...])}. A seed starts a new trial in that row."""
        obs = {k: np.zeros((self.rows, 2) + s, np.float32) for k, s in ACTOR_KEYS.items()}
        for i, (seed, o) in requests.items():
            if seed is not None:
                self.generators[i].manual_seed(seed)
            for k in ACTOR_KEYS:
                obs[k][i] = o[k][0]
        g = [self.generators[i] if i in requests else self.idle[i] for i in range(self.rows)]  # padding never uses a trial's draws
        with torch.no_grad(), RowNoise(g):
            out = self.policy.predict_action({k: torch.from_numpy(v).cuda() for k, v in obs.items()})["action"].cpu().numpy()
        return {i: out[i:i + 1] for i in requests}


def serve(checkpoint, pipes, done, memory):
    """Process body. pipes[i] is the connection to worker i."""
    import traceback
    from multiprocessing.connection import wait
    try:
        policy = BatchPolicy(checkpoint, len(pipes))
        done.put(("policy", {k: policy.info[k] for k in ("checkpoint_sha256", "model_state_sha256", "config_sha256", "shape_meta")}))
        open_, pending, first = dict(enumerate(pipes)), {}, 0.0
        while open_ and not memory.stop.is_set():
            memory.check()
            index = {c: i for i, c in open_.items()}
            for c in wait([c for i, c in open_.items() if i not in pending], timeout=max(0.0, first + WAIT_S - time.time()) if pending else 1.0):
                try:
                    pending[index[c]] = c.recv()
                except (EOFError, OSError):  # this simulator is gone; the others go on
                    del open_[index[c]]
                else:
                    first = first if len(pending) > 1 else time.time()
            if pending and (len(pending) == len(open_) or time.time() >= first + WAIT_S):
                answers = policy(pending)
                memory.check(torch.cuda.max_memory_reserved() / 2**20)  # before anything is used
                for i, a in answers.items():
                    try:
                        open_[i].send(a)
                    except OSError:
                        del open_[i]
                pending = {}
    except BaseException:
        done.put(("crash", traceback.format_exc()[-1500:]))


class RemotePolicy:
    """What the harness calls in a simulator process. reset() comes right after torch.manual_seed(policy_seed)."""

    def __init__(self, pipe, memory):
        self.pipe, self.memory, self.seed = pipe, memory, None

    def reset(self):
        self.seed = torch.initial_seed()

    def predict_action(self, obs):
        try:
            self.pipe.send((self.seed, {k: v.cpu().numpy() for k, v in obs.items()}))
            self.seed = None
            while not self.pipe.poll(1.0):
                self.memory.check()
            return {"action": torch.from_numpy(self.pipe.recv())}
        except (EOFError, OSError) as e:
            raise Fatal(f"the policy process is gone: {type(e).__name__}")
