# Sparse mixture-of-experts transformer

A small decoder-only language model written from scratch with rotary positions, grouped-query attention, SwiGLU, a key/value cache and a top-2 mixture-of-experts feed-forward layer. The experiment asks one question: at equal active compute, does extra expert capacity help?

![Routing animation](results/hero.gif)

*The balanced model reads unseen text. In every layer the router sends each character to two of eight experts; the bars show how evenly the work is shared.*

## Results

![Loss curves and expert load](results/comparison.png)

Character-level Tiny Shakespeare, 2,500 steps, one seed. Every expert is half as wide as the dense feed-forward layer and two are active per token, so active parameters match.

| Model | Total parameters | Active per token | Validation loss | Test loss | Training time |
|---|---|---|---|---|---|
| dense | 1.59 M | 1.59 M | 1.443 | 1.737 | 29 min |
| MoE, 8 experts | 5.13 M | 1.59 M | 1.441 | 1.733 | 34 min |
| MoE, no balancing loss | 5.13 M | 1.59 M | 1.436 | 1.738 | 35 min |

Loss is in nats per character. Test loss is higher than validation loss because the split is by position and the last 10 % of the file is different text.

- **No meaningful gain from 3.2 times the parameters.** The differences are below 0.01 nats, too small to rank the models with one seed. The MoE models do learn faster early on (1.517 against 1.534 at step 1,000) and reach a lower training loss, but the gap closes. With 1 MB of text, data is the more likely limit than capacity.
- **The balancing loss does its job.** Without it, one expert receives 0.1 % of the tokens of its layer and another 37 %. With it, shares stay between 5 % and 22 % (12.5 % would be uniform). It did not change the loss measurably.
- **The cache makes generation 2.3 times faster** (272 against 116 characters per second on CPU, 120 characters) and returns exactly the same tokens in the unit test.

## What the experts pick up

![Share of each character type per expert](results/specialisation.png)

Share (%) of each character type that goes to each expert, on the test text. With two experts per character, 50 is the maximum for one expert.

- **Routing follows character type.** In layer 1, experts 4 and 7 handle 96 % of the newlines. In layer 2, experts 1 and 6 handle 93 % of the spaces.
- **Letters are split more loosely.** In layer 3, experts 3 and 6 take 60 % of the vowels, while experts 2 and 4 take 55 % of the consonants.
- This describes one trained model. Expert numbers carry no meaning and would change with another seed.

## Design

- **Routing.** A linear gate scores the experts, the top two are kept and their weights renormalised. Tokens are grouped per expert, so only selected experts run.
- **Balancing loss.** `E * sum(load_e * mean_gate_e)`, which equals 1 at uniform use. Routing counts carry no gradient; it flows through the gate probabilities.
- **Grouped-query attention.** 6 query heads share 2 key/value heads, which cuts the cache to a third.
- **Cache.** Rotary angles are indexed by absolute position, so cached keys stay valid as the sequence grows.

## Run

```
pip install -r requirements.txt
python train.py          # downloads Tiny Shakespeare, about 1 h 40 min on a laptop CPU
python record.py         # retrains the balanced model and saves its weights (already in results/)
python visualise.py      # redraws every figure from results/
python -m pytest
```

The tests check cached against full generation, causality, and that the router receives a gradient. A text sample is in `results/sample.txt`.

## Limitations

- One seed, one small dataset, one expert count. This does not show how MoE behaves at scale, where data is not the bottleneck.
- Experts run in a Python loop. The 16 % longer training time is the cost of this implementation, not of MoE in general.

## References

- Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, ICLR 2017.
- Fedus et al., *Switch Transformers*, JMLR 2022.
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, EMNLP 2023.
