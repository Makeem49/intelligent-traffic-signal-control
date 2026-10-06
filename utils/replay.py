from collections import deque
import random
import numpy as np


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buf = deque(maxlen=int(capacity))

    def add(self, state, action, reward, next_state, done):
        self.buf.append((
            np.asarray(state, dtype=np.float32),
            action,
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done),
        ))

    def sample(self, n: int):
        batch = random.sample(self.buf, int(n))
        s, a, r, ns, d = zip(*batch)
        return (
            np.stack(s),
            np.asarray(a),
            np.asarray(r, dtype=np.float32),
            np.stack(ns),
            np.asarray(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)
