"""Build the static document index before serving."""
import json
import numpy as np
from .assets import CACHE, REV, corpus, digest, verify
from .encoder import BATCH, MAX_TOKENS, Encoder


def main():
    verify(download=True)
    docs = corpus()
    texts = [title + " " + body for title, body in docs.values()]
    vectors = np.empty((len(texts), 384), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    encoder = Encoder()
    for start in range(0, len(order), BATCH):
        idx = order[start:start + BATCH]
        vectors[idx] = encoder.encode([texts[i] for i in idx])
        if start % (BATCH * 20) == 0:
            print(f"Encoded {start + len(idx)}/{len(order)}", flush=True)
    tmp = CACHE / "vectors.tmp.npy"
    np.save(tmp, vectors)
    manifest = {"ids": list(docs), "revision": REV, "max_tokens": MAX_TOKENS,
                "sha256": digest(tmp), "batch": BATCH}
    tmp.replace(CACHE / "vectors.npy")
    (CACHE / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    print("Index ready", manifest["sha256"])


if __name__ == "__main__":
    main()
