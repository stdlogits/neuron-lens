Every head described by Claude Haiku 5.5 from its card (batch API, effort low, no thinking): `fires` (where its output is large), `attends` (what it attends to there) and `writes` (what its output promotes), each with a confidence 0-1. The cards show the head's pattern scores, one OV read for its depth, its QK·S read and its drivers as query and key (24 tokens each), and its first 5 top contexts; nothing about its other top firings.
The prompt is `scripts/prompts/heads.md` on GitHub.

**Checked blind** on 80 random heads, 20 a band, by Claude Sonnet 5.5:

- **Firing:** given a head's `fires` and `attends` labels and 8 contexts, 4 of its held-out top firings (ranks 6-24) and 4 of another head of its band, the scorer separates them at AUROC 0.75 [0.69, 0.81]; a third head's labels on the same contexts score 0.50.
- **Writes:** given what the head's firings actually promote in context (`attn_R_z`, not on the card), a judge picks the head's `writes` label among four from its band: AUROC 0.61 [0.53, 0.68] for its own label against the other three (chance 0.5).

| band | firing AUROC | control | writes AUROC |
|---|---|---|---|
| sensory L0-L5 | 0.77 | 0.52 | 0.47 |
| association L6-L8 | 0.78 | 0.42 | 0.63 |
| workspace L9-L15 | 0.68 | 0.43 | 0.73 |
| motor L16-L27 | 0.79 | 0.65 | 0.60 |
