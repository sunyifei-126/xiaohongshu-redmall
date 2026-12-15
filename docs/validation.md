# Validation scope

CPU checks used Python 3.12.13 and PyTorch 2.15.0. The [synthetic example](../examples) contains 13 items, 10 training histories, 30 target events, three queries and two evaluation requests.

- Ran the supervised CLI for five epochs on the supplied catalog, reloaded its checkpoint for prediction and evaluation, then ran offline alignment and reloaded the aligned checkpoint.
- Trained the tokenizer and compared two catalog exports byte for byte after reloading. Trained and evaluated a second model on those learned codes.
- Ran a dense, ungated configuration without SID fusion or exposure windows. Ran a separate four-block, 12-expert forward and backward pass at width 32 and checked finite gradients.
- Checked the MovieLens converter on generated records in the expected file format. The full MovieLens and Amazon datasets and production traffic were not used.

To rerun the numerical and integration checks from the project root, install the development extras and run the following commands.

```bash
ruff check src tests examples
python -m pytest -q
python -m build
```

[Tests](../tests) cover masking, empty histories, independent target passes, saturated negative probabilities, routing gradients, valid-path search, score agreement between beam search and teacher forcing, collisions, ranking discounts, group rewards, frozen quantizers, data splits and checkpoint round trips. The example predictions only establish that the paths execute. They do not measure retrieval quality at scale.
