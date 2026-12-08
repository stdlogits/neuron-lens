Every head described by Claude Haiku 5.5 from its card (batch API, effort low, no thinking): `fires` (where its output is large), `attends` (what it attends to there) and `writes` (what its output promotes), each with a confidence 0-1. The cards show the head's pattern scores, one OV read for its depth, its QK·S read and its drivers as query and key (24 tokens each), and its first 5 top contexts; nothing about its other top firings.
The prompt is `scripts/prompts/heads.md` on GitHub.

**Checked blind** on 60 random heads, 20 a band, by Claude Sonnet 5.5:

- **Firing:** given a head's `fires` and `attends` labels and 8 contexts, 4 of its held-out top firings (ranks 6-24) and 4 of another head of its band, the scorer separates them at AUROC 0.71 [0.64, 0.79]; a third head's labels on the same contexts score 0.52.
- **Writes:** given what the head's firings actually promote in context (`attn_R_z`, not on the card), a judge picks the head's `writes` label among four from its band: AUROC 0.57 [0.49, 0.67] for its own label against the other three (chance 0.5).

| band | firing AUROC | control | writes AUROC |
|---|---|---|---|
| sensory L0-L7 | 0.85 | 0.45 | 0.47 |
| association L8-L19 | 0.73 | 0.46 | 0.57 |
| motor L20-L31 | 0.57 | 0.65 | 0.68 |
