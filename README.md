# Streaming Speaker Diarisation

A research and engineering prototype for streaming speaker diarisation,
combining neural speaker representations, hierarchical clustering
and optimal assignment for temporal speaker identity consistency.

The project includes a browser-based audio interface and a Python
backend for processing incoming speech and estimating speaker identities
as new audio observations become available.

## Overview

Speaker diarisation aims to determine who spoke and when within
an audio recording, without necessarily knowing the identity
of the speakers beforehand.

This project explores the problem in a streaming scenario,
where audio arrives incrementally and speaker assignments must
remain consistent across successive processing steps.

The current implementation assumes a known number of speakers.

## Technical Features

- Streaming audio acquisition through the Web Audio API.
- Bidirectional communication using WebSockets.
- Neural voice activity detection using Silero VAD.
- Speaker representation extraction using ECAPA-TDNN.
- Overlapping speech windows and batched neural inference.
- Agglomerative hierarchical clustering with cosine distance.
- Temporal cluster label reconciliation through optimal assignment.
- Configurable historical embedding storage.
- Browser-based waveform and speaker activity visualisation.

## System Architecture

```mermaid
flowchart TD
    A[Microphone] --> B[Web Audio API]
    B --> C[AudioWorklet]
    C --> D[WebSocket]
    D --> E[FastAPI Backend]
    E --> F[Audio Resampling]
    F --> G[Voice Activity Detection]
    G --> H[Overlapping Speech Windows]
    H --> I[Neural Speaker Representations]
    I --> J[Historical Embedding Buffer]
    J --> K[Hierarchical Clustering]
    K --> L[Optimal Label Assignment]
    L --> M[Temporal Speaker Labels]
    M --> N[Browser Visualisation]
```

Audio is collected in one-second blocks and transmitted to the
backend for processing. Speech regions are identified using VAD
and divided into overlapping windows for speaker representation
extraction.

The resulting embeddings are accumulated across processing
steps and clustered using agglomerative hierarchical clustering.

## Temporal Speaker Identity Consistency

One of the main challenges of applying clustering algorithms
to streaming speaker diarisation is the arbitrary permutation
of cluster labels between successive clustering operations.

Even when the underlying partition remains unchanged,
the numerical identifiers assigned to speakers may change.

For example:

| Observation | Previous clustering | Current clustering |
|-------------|---------------------|--------------------|
| Embedding 1 | 0 | 1 |
| Embedding 2 | 0 | 1 |
| Embedding 3 | 1 | 0 |
| Embedding 4 | 1 | 0 |

To address this problem, the system constructs an agreement
matrix between historical and current cluster assignments:

$$
M_{ij} =
\sum_{n=1}^{N}
\mathbb{1}(y_n^{\mathrm{prev}}=i)
\mathbb{1}(y_n^{\mathrm{cur}}=j)
$$

An optimal assignment is then computed to maximise agreement
between successive clustering operations:

$$
\pi^* =
\underset{\pi}{\arg\max}
\sum_i M_{i,\pi(i)}
$$

The assignment problem is solved using SciPy's
`linear_sum_assignment` implementation.

This approach aims to reduce arbitrary speaker label
permutations without requiring the clustering algorithm
itself to preserve cluster identifiers.

## Neural Speaker Representations

The main implementation uses the following pretrained models:

| Component | Model |
|-----------|-------|
| Voice activity detection | Silero VAD |
| Speaker representation | SpeechBrain ECAPA-TDNN |

The repository also contains an experimental Audio Spectrogram
Transformer (AST) variant, which uses classification logits
from a custom checkpoint as speaker representations.

The AST variant has not yet been systematically evaluated
against the main ECAPA-TDNN implementation.

## Repository Structure

```text
speaker_recognition_real_time/
├── backend/
│   ├── main.py
│   ├── speaker_diarizer.py
│   └── static/
│       ├── index.html
│       ├── client.js
│       ├── audio-processor.js
│       └── style.css
└── diarizers/
    ├── speechbrain_hierical.py
    ├── ast_hierical.py
    └── wavlm_hierical.py
```

The `backend` directory contains the main streaming
application and browser interface.

The `diarizers` directory contains experimental
implementations. The WavLM variant is currently incomplete
and still uses the ECAPA-TDNN model.

## Getting Started

### Dependencies

The main application uses:

- Python
- PyTorch
- torchaudio
- SpeechBrain
- NumPy
- SciPy
- scikit-learn
- FastAPI
- Uvicorn

Pretrained models are downloaded when the diariser
is initialised.

A reproducible, version-pinned environment is not yet provided.
Compatibility with recent library versions has not been verified.

### Running the Application

From the repository root, with the required dependencies installed:

```bash
python -m uvicorn backend.main:app
```

Open the local application in a browser:

```text
http://127.0.0.1:8000
```

Select the expected number of speakers and start audio capture.

Microphone access requires a compatible browser and
an appropriate security context.

## Current Limitations

This repository represents an experimental streaming prototype.

- The number of speakers must be specified beforehand.
- Simultaneous speakers are not explicitly modelled.
- The default backend retains the complete embedding history.
- Clustering is recomputed as new observations arrive.
- Speaker label reconciliation has unresolved edge cases.
- The browser currently displays dominant speaker activity
  rather than exact sample-level diarisation boundaries.
- Diarisation accuracy, computational performance and
  end-to-end latency have not yet been formally benchmarked.

Real-time performance has not yet been validated.

## Planned Experimental Evaluation

Future experiments will investigate the trade-off between
diarisation accuracy, temporal identity consistency,
computational complexity and memory consumption.

The evaluation will consider:

- Diarisation Error Rate (DER).
- Speaker identity switches.
- Real-Time Factor (RTF).
- End-to-end processing latency.
- Memory consumption.
- Scalability with recording duration.
- Comparison of neural speaker representations.
- Comparison of full-history and bounded-history clustering.

## Development Roadmap

- [ ] Consolidate the experimental implementations.
- [ ] Establish a reproducible baseline.
- [ ] Evaluate on public speaker diarisation benchmarks.
- [ ] Improve temporal speaker identity consistency.
- [ ] Investigate bounded-memory clustering strategies.
- [ ] Benchmark alternative neural speaker representations.
- [ ] Implement a C++ inference and processing pipeline.
- [ ] Evaluate model quantisation and inference optimisation.
- [ ] Benchmark sustained real-time performance.

## Technologies

**Machine Learning:** PyTorch, SpeechBrain, Transformers, Silero VAD

**Algorithms:** Hierarchical clustering, cosine distance,
optimal assignment, temporal signal processing

**Software Engineering:** Python, FastAPI, WebSockets,
JavaScript, Web Audio API

## Acknowledgements

This project builds on existing research and open-source
implementations, including:

- [SpeechBrain](https://github.com/speechbrain/speechbrain)
- [ECAPA-TDNN](https://arxiv.org/abs/2005.07143)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778)
- [scikit-learn](https://scikit-learn.org/)
- [SciPy](https://scipy.org/)

## Author

**Álvaro Gutiérrez García**

[GitHub](https://github.com/agutig) |
[LinkedIn](https://www.linkedin.com/in/alvaro-gutierrez-garcia-/)
