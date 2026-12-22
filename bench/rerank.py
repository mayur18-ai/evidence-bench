"""Second-stage pair scoring. Only documents from the input shortlist can move."""
import numpy as np
import onnxruntime as ort
from .assets import CACHE

SHORTLIST = 10


class Reranker:
    def __init__(self, index):
        self.docs = index.docs
        self.tokenizer = index.encoder.tokenizer
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(CACHE / "reranker.onnx"), opts,
                                           providers=["CPUExecutionProvider"])

    def rank(self, query, candidates):
        ids = [doc for doc, _ in candidates[:SHORTLIST]]
        if not ids:
            return []
        texts = [" ".join(self.docs[key]) for key in ids]
        pairs = self.tokenizer.pairs(query, texts)
        logits = self.session.run(None, pairs)[0].reshape(-1)
        if len(logits) != len(ids) or not np.isfinite(logits).all():
            raise ValueError("Invalid reranker output")
        # A tie keeps the first-stage order.
        return sorted(zip(ids, logits.tolist()), key=lambda item: -item[1])
