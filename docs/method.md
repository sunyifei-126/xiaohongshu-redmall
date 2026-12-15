# From RedMall equations to tensors

Equation numbers refer to [RedMall v1, sections 3 and 4](https://arxiv.org/html/2611.08519v1). A three-code SID identifies a path in a catalog trie. The full path can point to several items.

## From features to codes

[Tokenizer](../src/redmall/tokenizer.py), equations 1–7. The two input streams have independent linear projections. A feature-wise sigmoid gate weights the text stream and its complement weights the visual stream. For sequence supervision, a projected source item scores all catalog vectors by dot product. The next training event is the label. This adjacent-pair objective and freezing the resulting fused vectors for quantization are project choices.

Each level finds the nearest codeword to its incoming residual. With initial latent `z` and final residual `r`, the decoder input `z - stop_gradient(r)` equals the sum of chosen centers and passes the reconstruction gradient to `z`. The loss combines squared reconstruction error and a 0.25-weighted sum of squared residuals. EMA updates counts and sums with decay 0.995. Usage below 0.2 times the mean count triggers a reset from a current residual. This defines the reference count for the paper's usage threshold. Inference freezes all EMA statistics.

## From history to targets

[Batch construction](../src/redmall/data.py) and [model](../src/redmall/model.py), equations 8–23.

| Operation | Shape | Meaning |
| --- | --- | --- |
| History | `[B,T,3]` | Right padding uses entire triples of -1 |
| Level mixing | `[B,T,D,3]` | Normalize and mix the three levels per channel. Each level gets its own MLP residual from the flattened result |
| History memory | `[B,1+3T,D]` | Add a learned context token and positions. Mask padded keys throughout |
| Target ownership | `[P]` | Index the same encoded history for each of its targets. P counts all positives in the batch |
| Decoder input | `[P,3,D]` | Start token, first code, second code. A causal mask prevents future target access |
| Logits | three `[P,V_i]` tensors | Each level uses its own vocabulary |

The encoder uses pre-RMSNorm and bidirectional history attention. The decoder multiplies each self-attention and cross-attention output by a separate sigmoid projection of the normalized query. This gate parameterization, SiLU experts, expansion widths, learned positions and zero dropout are engineering choices.

Only the top two experts process each token. Their normalized routing weights combine residual updates. A single skip connection then preserves the input. The balancing penalty is the expert count times the dot product of mean routing probabilities and dispatched token fractions, averaged over blocks with coefficient 0.01.

Multi-target training batches the independent target passes. For P positives and Q exposure windows with a negative prefix, the generation term is

```text
(sum of three-code NLLs + alpha * sum of negative prefix penalties) / (P + Q)
```

The penalty for prefix c equals `logsumexp(all logits) - logsumexp(logits except c)`. This evaluates `-log(1-p_c)` without subtracting a rounded probability from one. With `--exposure 0`, Q becomes zero. Each path has a fixed depth of three, so termination is deterministic and the item-end marker needs no extra classifier.

## Offline alignment

[Alignment](../src/redmall/alignment.py), equations 24–27. For a generated triple, count equal coordinates against each of the next five clicked triples and keep the highest count. A match on level three still counts even if level one differs. Add any supplied pCTR and pCVR with unit coefficients. The project reads those scores directly and does not train the paper's SIM reward model.

For each training history, sample 32 paths with replacement from the valid-child distributions. Freeze the sampled token log probabilities. Standardize rewards within the group, use token-wise policy ratios clipped to [0.8, 1.2], and perform two updates per group. These clipping and reuse settings are local choices. There is no reference-policy KL term.

LambdaRank uses the **raw** log probability of each complete path. For a preferred pair, multiply the softplus of the reversed score difference by the absolute change in NDCG from swapping their current ranks. Gains are `2^reward - 1`. Sum across preferred pairs, multiply by 0.5 and add the policy loss. A constant-reward group contributes zero.

```bash
redmall align --checkpoint artifacts/model.pt --data examples/train.jsonl --output artifacts/aligned.pt
redmall predict --checkpoint artifacts/aligned.pt --data examples/queries.jsonl --k 1
```

## Search and controlled comparisons

[Retrieval](../src/redmall/retrieval.py), equation 28 and section 4.1. Score each child with the full head's log softmax, drop illegal children and keep the top beam across all parents. Beam width defaults to 10. Scores are path log probabilities. Within each SID, sort by `0.8 log(1+GPM) + 0.2 log(1+OPM)`, then by item key. Keep at most 40 items per path. Optional seen filtering removes exhausted branches before pruning.

| Change one factor | Setting |
| --- | --- |
| Single target | Run the MovieLens converter with `--targets 1`. Keep the fitted catalog fixed |
| Dense decoder | `train --experts 1` |
| Remove level fusion | `train --no-fusion` |
| Remove decoder output gates | `train --no-gates`. History stays bidirectional |
| Ignore exposure windows | `train --exposure 0` |
| Remove pairwise alignment | `align --rank-weight 0` |
| Limit collisions | `predict --per-sid 1` |

Pass `--seed 17` before the command to set the default seed explicitly. Reuse validation rows and vary one setting at a time. Report several seeds for comparisons. The compact model uses Adam with a cosine schedule for supervised training. The paper uses four blocks on each side, 12 experts and codebooks of sizes 8192, 1024 and 128. The corresponding options are `train --blocks 4 --experts 12` and `tokenize --sizes 8192 1024 128`. Size codebooks to the data. The synthetic fixture is too small for those vocabularies. The CPU pipeline recomputes short prefixes and omits distributed training, custom kernels and serving caches.
