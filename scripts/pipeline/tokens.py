"""The token catalog: each kept token's embedding and unembedding rows read end to end (pipeline stage 18; findings §28).

The S-lens's ``out`` target at a layer is the corpus-averaged map from the embeddings to that layer's output, the same
double sum over position pairs an R-lens seeded there and read at the embeddings would be; at the penultimate layer's
output, where the R-lens of record ends (``02_fit.py``), it is the end-to-end token map the catalog reads tokens with,
``T = S out[n−2]``, already fitted. Forward and back:

- ``write_R``: what the token makes the model say, here and later: its centred embedding row (times the embedding
  scale, ``x_v = e_v − ē``) through ``T``, read as the R-lens reads a write, by the final norm and the unembedding
  (``W_U (γ ⊙ norm(T x_v))``, the softcap where the model has one); ``write_R_z`` z-scores each output token's logit
  over every kept token's row;
- ``read_S``: which input tokens, here or earlier, make the model say it: its unembedding covector at the penultimate
  layer's output (``γ ⊙ W_U[u]``, centred where the norms centre) pulled back through ``T`` and set at unit length
  against the centred embeddings, as ``08_reads.py``'s ``read_S``; ``read_S_z`` z-scores each input token over every
  kept token's covector.

``tokens/reads.parquet``, a row per kept token (``catalog.kept()``): ``token`` (its id) and ``token_str`` in front,
``count`` (its count in the activation corpora, ``03_token_counts.py``), then the lists (``_ids``, ``_val``, ``_str``,
the top ``TOP``). The logit lens's reads (``T = I``) and the comparisons stay in ``checks/token_rows.py``.

    python scripts/pipeline/tokens.py
"""
import argparse
import time

import pyarrow as pa
import torch

from neuron_lens import device as dev_util
from neuron_lens.estimator import lenses
from neuron_lens.models import geometry, registry
from neuron_lens.data.catalog import MODEL, TOP, catalog_dir, put, vocab, write_table
from neuron_lens.units.mlp import softcap
from neuron_lens.units.readout import layer_reads, load as load_readout, s_tops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=dev_util.default())
    args = ap.parse_args()
    dev, t0 = args.device, time.perf_counter()
    dev_util.enable_tf32(dev)
    keep, U, g, emb_h = load_readout(MODEL, dev)
    n = registry.text_config(MODEL).num_hidden_layers
    target = n - 1 if (registry.is_daughter(MODEL) or registry.is_bar(MODEL)) else n - 2  # penultimate output (Daughter & BAR R-lenses end at final output)
    T = lenses.conditioned_lens(MODEL, "S_out", lenses.fits(MODEL)[1], layers=target, device=dev).float().to(dev)
    TX = T @ emb_h.float().T  # [d, V]
    r = layer_reads(TX, U, g, None, signs=(1,), k=TOP, kz=TOP, softcap=softcap(MODEL),
                    centre=geometry.centred(MODEL))
    del TX
    v = vocab(MODEL)
    cols = {"token": pa.array(keep.numpy(), pa.int32()),
            "token_str": pa.array([v[i] for i in keep.tolist()], pa.string())}
    counts = torch.load(registry.counts_path(MODEL), weights_only=True)["counts"]
    cols["count"] = pa.array(counts[keep].numpy(), pa.int64())
    put(cols, "write_R", keep[r["ids"][1]], r["probs"][1])
    put(cols, "write_R_z", keep[r["zids"][1]], r["z"][1])
    del r
    P = torch.empty(len(keep), T.shape[1], device=dev, dtype=torch.float32)
    for s0 in range(0, len(keep), 16384):
        chunk = geometry.centre(U[s0:s0 + 16384].float() * g, MODEL) @ T
        P[s0:s0 + 16384] = chunk / chunk.norm(dim=1, keepdim=True).clamp_min(1e-12)
    s = s_tops(P, emb_h, (1,), TOP)
    put(cols, "read_S", keep[s["raw", 1][0]], s["raw", 1][1])
    put(cols, "read_S_z", keep[s["z", 1][0]], s["z", 1][1])
    path = catalog_dir() / "tokens" / "reads.parquet"
    write_table(pa.table(cols), path)
    print(f"{path}: {len(keep)} tokens in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
