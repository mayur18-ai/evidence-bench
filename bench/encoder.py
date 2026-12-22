import numpy as np
import onnxruntime as ort
from .wordpiece import WordPiece

from .assets import CACHE

MAX_TOKENS = 256
BATCH = 16


class Encoder:
    def __init__(self):
        self.tokenizer = WordPiece()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(CACHE / "model.onnx"), opts,
                                           providers=["CPUExecutionProvider"])

    def encode(self, texts):
        ids, mask = self.tokenizer.batch(texts, MAX_TOKENS)
        hidden = self.session.run(None, {"input_ids": ids, "attention_mask": mask,
                                        "token_type_ids": np.zeros_like(ids)})[0]
        # Mean pool non-padding tokens, then L2 normalize for cosine retrieval.
        weights = mask[..., None].astype(np.float32)
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
