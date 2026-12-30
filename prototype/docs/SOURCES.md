# Evidence and verification checklist
The supplied four-page proposal, Cost-Aware Routing for Multi-Hop Retrieval, defines the study. Pages 1–3 specify objectives, data, methods, measures, router and risks. The 48-hour schedule replaces the proposal's older calendar. Seeds, software, split fractions, prompts, fusion, thresholds beyond 0.5 and decision margins are implementation choices.

- [Original HippoRAG paper](https://arxiv.org/html/2405.14831v1), Tables 1–2 and experimental setup. Verify units and distinguish original from local LLM.
- [Official releases](https://github.com/OSU-NLP-Group/HippoRAG/releases) and [v1 source](https://github.com/OSU-NLP-Group/HippoRAG/tree/v1.0.0). Resolve full commit locally. Legacy paths, downloadable extraction artifacts and arm64 compatibility require checkout verification.
- [MuSiQue](https://github.com/StonyBrookNLP/musique) for source decompositions and scoring. [IRCoT](https://github.com/StonyBrookNLP/ircot) for the iterative method.
- [Contriever model card](https://huggingface.co/facebook/contriever) for pooling. [hnswlib](https://github.com/nmslib/hnswlib) for index settings.
- [Ollama Mac](https://ollama.com/download/mac), [Qwen2.5](https://ollama.com/library/qwen2.5), [structured outputs](https://docs.ollama.com/capabilities/structured-outputs), [chat API](https://docs.ollama.com/api/chat) and [uv](https://docs.astral.sh/uv/getting-started/installation/).
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) for limits, availability and interactive-use restrictions.

Verify exact versions, model licenses, dataset redistribution terms and runtime behavior at kickoff. This package contains no downloaded benchmark data or third-party source.
