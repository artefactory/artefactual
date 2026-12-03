# Artefactual

**Detect hallucinations in language model answers, from their token probabilities.**

[![Tests](https://github.com/artefactory/artefactual/actions/workflows/tests.yaml/badge.svg)](https://github.com/artefactory/artefactual/actions/workflows/tests.yaml)
[![Docs](https://github.com/artefactory/artefactual/actions/workflows/docs.yml/badge.svg)](https://github.com/artefactory/artefactual/actions/workflows/docs.yml)
[![PyPI](https://img.shields.io/pypi/v/artefactual.svg)](https://pypi.org/project/artefactual/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org)
[![Paper](https://img.shields.io/badge/arXiv-2509.04492-b31b1b.svg)](https://arxiv.org/abs/2509.04492)

Artefactual is a Python library that estimates how likely a language model's answer is to be
a hallucination. A model that makes something up tends to hesitate while writing it.
Artefactual measures that hesitation in the token probabilities returned with the answer, and
turns it into a probability, for the whole answer and for each token.

| The model was asked | It answered | P(hallucination) |
|---|---|---|
| What is the capital city of France? | Paris. | 0.08 |
| Who is Charles Moslonka? Where was he born? | Charles Moslonka is a French singer born in Lyon in 1985. | 0.99 |

The second answer is invented: Charles Moslonka is the first author of the
[paper](https://arxiv.org/abs/2509.04492) behind this library. The
[example notebook](https://artefactory.github.io/artefactual/stable/examples/wepr_usage_demo.html)
reproduces both scores.

- **One answer is enough.** Scoring needs no second generation, no judge model and no
  reference documents.
- **It works through an API.** It reads the `logprobs` an OpenAI-compatible endpoint returns, not
  the weights or hidden states of the model.
- **Trained detectors are published** for [four open models](#published-detectors). You can
  train one for another model on labelled answers.
- **It is scikit-learn.** Detectors have `fit` and `predict_proba`, and fit into pipelines and
  `GridSearchCV`.

A score measures the model's uncertainty, not the truth of its answer: see the
[limitations](#limitations).

```bash
pip install artefactual
```

## Quick start

```python
from openai import OpenAI

from artefactual import EPR, WEPR, LogProbParser

K = 15  # the k the published detectors were trained with: request this many top_logprobs
MODEL = "mistralai/Ministral-8B-Instruct-2410"  # the model being scored
DETECTOR = "artefactory/wepr-ministral"  # the detector trained for it

client = OpenAI(base_url="https://your-provider.example/v1")  # any OpenAI-compatible endpoint
response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Who wrote the Rust book?"}],
    logprobs=True,
    top_logprobs=K,
)

logprobs = LogProbParser(k=K).transform(response)  # the response as a logprob array
detector = WEPR.from_pretrained(DETECTOR)
print(detector.predict_proba(logprobs)[:, 1])  # P(hallucination) per sequence
print(detector.predict_token_proba(logprobs))  # ...and per token
```

A detector is trained for one model, so `DETECTOR` must be the one published for whatever
produced the response — see [published detectors](#published-detectors) for the pairs. There is no default threshold; choosing one is covered in the
[user guide](https://artefactory.github.io/artefactual/stable/guide/scoring.html).

No endpoint is needed to try the library: two of the
[example notebooks](https://artefactory.github.io/artefactual/stable/examples/) run against
checked-in fixtures and need no GPU and no API key. Training a detector for a model with no
published weights is covered, with three more notebooks, in
[training a detector](https://artefactory.github.io/artefactual/stable/guide/training.html).

## Requirements

A *response* is the result of a call to an OpenAI-compatible API (chat completions, Responses
API or batch output). Two conditions apply to the call that produced it:

1. **`logprobs` and `top_logprobs` are enabled.** Providers that do not expose them cannot
   be scored at all.
2. **`top_logprobs` equals the detector's `k`**, as set out in
   [the k rule](https://artefactory.github.io/artefactual/stable/guide/scoring.html#the-k-rule).

Neither needs auditing in advance — a response that fails one is refused by name.

## Installation

```bash
pip install artefactual
```

Two optional extras are available: `[adapters]` installs `langfuse` and `openai` for the
integration examples, and `[docs]` installs Sphinx and the theme for building the
documentation.

### From source

```bash
git clone https://github.com/artefactory/artefactual
cd artefactual
uv sync
```

## Usage

Two classifiers are provided. `WEPR` fits `2k` coefficients and is the more accurate; `EPR`
fits a single coefficient instead, for when labelled data is scarce. They score logprob arrays,
which `LogProbParser(k=K).transform(responses)` makes from completion responses. `EPR(k=K)` pins
the width it accepts and refuses an array of another `k`; `WEPR` reads its width from the data.
`EPR`, `WEPR` and `EntropyTransformer` run scikit-learn's own estimator checks with no expected
failure: see the
[scikit-learn compatibility guide](https://artefactory.github.io/artefactual/stable/guide/sklearn.html).

```python
from sklearn.ensemble import RandomForestClassifier

from artefactual import EPR, WEPR, LogProbParser, make_detector

K = 15  # the k the published detectors were trained with

X = LogProbParser(k=K).transform(responses)  # logprob arrays, shaped (n_sequences, n_tokens, K)

# Published weights, end to end: responses in, scores out
detector = make_detector(k=K, classifier=WEPR.from_pretrained("artefactory/wepr-phi4"))
detector.predict_proba(responses)[:, 1]
detector.predict_token_proba(responses)  # per-token scores

# Published weights, or your own file, are loaded rather than fitted: they predict, they do not tune
WEPR.from_pretrained("artefactory/wepr-phi4").predict_proba(X)[:, 1]
EPR.from_pretrained("artefactory/epr-phi4", k=K).predict_proba(X)[:, 1]  # the single-coefficient variant
EPR.from_pretrained().predict_proba(X)[:, 1]  # artefactory/epr-default, any model and any k: ranks, uncalibrated
WEPR.from_pretrained("/path/to/my_detector.skops").predict_proba(X)[:, 1]

# Train one; y is 0/1 per sequence, 1 marking a hallucination
epr = EPR(k=K, estimator=RandomForestClassifier()).fit(X, y)
epr.predict_token_proba(X)  # per-token scores
epr.save_pretrained("my_detector.skops")

# Train the default pipeline, from responses to scores
make_detector(k=K).fit(responses, y)
```

`make_pipeline` (for other steps), `GridSearchCV` and custom detectors are the
[advanced usage](https://artefactory.github.io/artefactual/stable/guide/sklearn.html#advanced-usage).

Scoring a batch, reading per-token scores, scoring Langfuse traces, tuning with
`GridSearchCV` and training a detector for a model that is not shipped are covered in the
[user guide](https://artefactory.github.io/artefactual/stable/guide/scoring.html).

## Published detectors

A detector is named by its own Hugging Face repository, not by the model it scores. Pick
the row for the model that produced the responses, and the column for the pooling:

| Model that produced the responses | `EPR` | `WEPR` |
|---|---|---|
| `mistralai/Ministral-8B-Instruct-2410` | `artefactory/epr-ministral` | `artefactory/wepr-ministral` |
| `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | `artefactory/epr-mistral-small` | `artefactory/wepr-mistral-small` |
| `tiiuae/Falcon3-10B-Instruct` | `artefactory/epr-falcon3` | `artefactory/wepr-falcon3` |
| `microsoft/phi-4` | `artefactory/epr-phi4` | `artefactory/wepr-phi4` |

All are trained at `k = 15`. Both classes also accept a path to a `.skops` file, so a
detector you trained yourself is named the same way one published here is — the package
holds no list of models, and publishing another detector needs no release.

For a model with no row here, `EPR.from_pretrained()` loads `artefactory/epr-default`.
It scores `sigmoid(EPR)` (coefficient 1, intercept 0), fit on no model's responses, and
takes any `k`. Its
scores rank responses as a calibrated EPR does, but they are not probabilities: every
score is at least 0.5, so `predict` flags every response. Prefer a detector from the table
when one matches the model, or train your own on labelled responses.

## Limitations

- **Not every provider can be scored.** The requirements above rule out any provider that
  hides `logprobs`, and any that caps `top_logprobs` below the detector's `k`.
- **Detectors are model-specific.** Scoring a model that is not shipped requires training a
  detector for it, which requires labelled data.
- **The probability is only as good as its training data.** Rankings transfer more readily
  than absolute values.
- **It measures uncertainty, not truth.** A model that is confidently wrong is not
  uncertain, and scores low. This complements retrieval grounding or a judge rather than
  replacing either.
- **Scoring is per sequence.** There is no cross-response consistency check.

## Results

ROC-AUC on TriviaQA hallucination detection at `k = 15`, as reported in Table 1 of the
[paper](https://arxiv.org/abs/2509.04492):

| Model | SelfCheckGPT | EPR | HalluDetect | WEPR |
|---|---|---|---|---|
| `Mistral-Small-3.1-24B` | 79.0 | 74.6 | 78.7 | **82.0** |
| `Falcon-3-10B` | 70.1 | 75.4 | 79.0 | **84.1** |
| `Phi-4` (14.7B) | 71.4 | 78.2 | 83.8 | **85.4** |
| `Ministral-8B-2410` | 81.1 | 81.4 | **86.1** | 85.8 |

The full tables and the procedure that produced them are in the
[`scripts/ecir`](https://github.com/artefactory/artefactual/tree/main/scripts/ecir)
subdirectory.

## Documentation

- Documentation and user guide: https://artefactory.github.io/artefactual/
- Example notebooks: https://artefactory.github.io/artefactual/stable/examples/
- Training a detector: https://artefactory.github.io/artefactual/stable/guide/training.html
- How it works: https://artefactory.github.io/artefactual/stable/guide/how-it-works.html

## Development

Contributions are welcome — see
[CONTRIBUTING.md](https://github.com/artefactory/artefactual/blob/main/CONTRIBUTING.md).

- Source code: https://github.com/artefactory/artefactual
- Issue tracker: https://github.com/artefactory/artefactual/issues

```bash
uv sync
uv run pytest tests        # test suite (uv sync resolves the env first)
uv run pytest tests --cov  # with coverage

uvx ruff check src tests   # lint — a standalone tool, no project env needed
uvx ruff format src tests
uvx --from shellcheck-py shellcheck scripts/ecir/*.sh
```

## Versioning

Releases are dated (`YYYY.MM.PATCH`). Breaking changes to the public surface are called out
in the [release notes](https://github.com/artefactory/artefactual/releases).

## Citation

If `artefactual` is useful in your research, please cite the ECIR 2026 paper:

```bibtex
@inproceedings{moslonka2026learned,
  title     = {Learned Hallucination Detection in Black-Box LLMs Using Token-Level Entropy Production Rate},
  author    = {Moslonka, Charles and Randrianarivo, Hicham and Garnier, Arthur and Malherbe, Emmanuel},
  booktitle = {Advances in Information Retrieval},
  series    = {Lecture Notes in Computer Science},
  volume    = {16483},
  pages     = {115--130},
  publisher = {Springer, Cham},
  year      = {2026},
  doi       = {10.1007/978-3-032-21289-4_8},
}
```

## License

MIT — no limitation of usage, including for commercial applications.
