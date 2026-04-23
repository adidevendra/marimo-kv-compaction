# Fast KV Compaction via Attention Matching — Interactive Notebook

[![Open in molab](https://molab.marimo.io/badge.svg)](https://molab.marimo.io/github/adidevendra/marimo-kv-compaction/blob/main/notebook.py)

An interactive [marimo](https://marimo.io) notebook exploring **KV cache compression** in large language models, based on the paper [Fast KV Compaction via Attention Matching](https://arxiv.org/abs/2602.16284) by Zweiger et al. (2026).

Built for the [alphaXiv × marimo molab Notebook Competition](https://marimo.io/pages/events/notebook-competition).

## What You'll Learn

1. **Why KV cache is the memory bottleneck** in long-context LLM inference
2. **Why naive token eviction fails** — dropping tokens distorts the attention distribution
3. **How Attention Matching works** — key selection, bias correction, and value refitting
4. **Which components matter most** — an ablation showing the contribution of each step
5. **When it breaks** — failure cases under uniform attention

## Run Locally

```bash
pip install -r requirements.txt
marimo edit notebook.py
```

## License

MIT
