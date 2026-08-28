# Aura AI — From-Scratch LLM

This repository contains a **decoder-only Transformer language model implemented from scratch in PyTorch**. It does **not** call Gemini, OpenAI, Anthropic, or another hosted AI API.

The model learns from the text you put into `data/train.txt`, saves its learned weights to `checkpoints/aura.pt`, and can then be run locally or on your own server.

## Important reality check

A genuinely capable "answer anything" LLM cannot be produced by a small GitHub ZIP alone. Models with broad language understanding require enormous datasets, very large parameter counts, and substantial GPU compute. This project is the actual learning/training pipeline, but the included corpus is intentionally tiny so the repository stays usable.

**Do not expect the starter checkpoint to perform like ChatGPT.** To make Aura substantially smarter, train it on a large, legally usable corpus of high-quality text, conversations, code, and instruction examples, then scale the model and training compute.

## Architecture

- UTF-8 byte tokenizer: every byte is representable, so there is no unknown-token problem.
- Decoder-only causal Transformer.
- Multi-head causal self-attention.
- MLP blocks with GELU.
- Layer normalization and residual connections.
- Weight tying between token embeddings and output head.
- Autoregressive next-token training.
- Temperature, top-k sampling, and repetition penalty at generation time.
- Local HTTP server for connecting your own website.

The tokenization approach is deliberately simple. Production tokenizers often train subword vocabularies; the Hugging Face documentation describes BPE and other tokenizer-training approaches and emphasizes that tokenizer training is separate from model training. citeturn0search0turn0search4

## 1. Install

Use Python 3.10+ and create a virtual environment.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\\Scripts\\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Then:

```bash
pip install -r requirements.txt
```

## 2. Train Aura from scratch

The included `data/train.txt` is only a starter corpus.

```bash
python train.py
```

The default model is intentionally modest. If you have a GPU, you can increase `n_layer`, `n_embd`, `block_size`, `batch_size`, and `max_steps` in `config.json`.

The best checkpoint is written to:

```text
checkpoints/aura.pt
```

## 3. Chat locally

After training:

```bash
python chat.py
```

## 4. Run the self-hosted server

```bash
python server.py --checkpoint checkpoints/aura.pt --port 8000
```

Health check:

```text
http://localhost:8000/health
```

Chat endpoint:

```text
POST http://localhost:8000/chat
```

Example request:

```json
{
  "messages": [
    {"role": "user", "content": "Hello Aura!"}
  ]
}
```

Example response:

```json
{
  "message": "Hello! I am Aura..."
}
```

This is your own server endpoint. There is **no third-party AI API** involved.

## 5. Connect your existing Aura website

Change the API URL in your website to your own server:

```js
const response = await fetch("https://YOUR-AURA-SERVER/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    messages: chatMessages
  })
});

const data = await response.json();
console.log(data.message);
```

The included `web/index.html` is a tiny standalone test chat page.

## 6. Making the model much smarter

The most important part is the training corpus. Replace or expand `data/train.txt` with high-quality data you have the rights to use.

Useful categories include:

1. General educational text.
2. Natural conversations.
3. Question-and-answer examples.
4. Explanations of concepts.
5. Programming and documentation that you are allowed to train on.
6. Writing examples.
7. Multilingual examples if you want multilingual behavior.
8. Carefully reviewed instruction/response pairs.

Keep examples in a consistent conversational format:

```text
<|user|> Explain photosynthesis simply.
<|assistant|> Photosynthesis is the process...
```

More data is not automatically better. Low-quality, duplicated, contradictory, or copyrighted material that you do not have permission to use can make a model worse and can create legal problems.

## 7. Scaling the model

For a real large language model, the configuration must become dramatically larger and training must use far more data and compute. A small model cannot be turned into a frontier model just by changing one setting.

For example, a serious training project needs:

- a large cleaned corpus;
- a trained subword tokenizer;
- distributed GPU training;
- validation and evaluation datasets;
- checkpointing and recovery;
- instruction tuning;
- safety testing;
- inference optimization;
- monitoring and abuse protection.

## 8. GitHub deployment

GitHub is the source-code host. It does not automatically run a Python model continuously.

Push this repository to GitHub, then run the server on infrastructure that supports Python/Docker. The included `Dockerfile` can be used by a compatible hosting provider.

Do **not** commit private datasets, secrets, or huge checkpoint files to a public repository. For large model checkpoints, use an appropriate artifact/model-storage system or private repository.

## License

The code in this repository is provided as a learning/project template. Add a license file before publishing if you want to specify how others may use the code.
