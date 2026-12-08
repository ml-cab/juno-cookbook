# lora-tuner

LoRA fine-tuning with [Juno](https://github.com/ml-cab/juno) inside the same JVM: no separate
process, no Python. The frozen base weights are never modified; only the low-rank A/B adapter
matrices of the attention `wq` and `wv` projections are trained and saved to a `.lora` file.
For `rank=8` on TinyLlama 1.1B that is 720,896 trainable parameters (a 2.8 MB F32 adapter).

Two ways are shown:

- `LoRATuner` (this module): one handle that trains and chats through the same handler, so the
  trained weights are visible to the next `chat` call at once.
- `LoraTrainer` (Juno's `juno-player`) to train and save, then `LocalChat.loraPlay` (module
  `local-chat`) to load the adapter in a fresh model, as an application that trains once and
  serves later does. `LoraTrainThenPlayTest` runs this workflow.

## LoRATuner: train, then chat

```java
try (LoRATuner tuner = LoRATuner.builder(Path.of("/path/to/model.gguf")).build()) {
    tuner.trainQA("What is your name?", "Juno");
    tuner.save();                                   // <model-stem>.lora beside the model
    System.out.println(tuner.chat("What is your name?"));
}
```

Load a saved adapter and chat only:

```java
try (LoRATuner tuner = LoRATuner.builder(modelPath).adapterPath(Path.of("model.lora")).build()) {
    String reply = tuner.chat("What is your name?");
}
```

| Builder method | Default | Description |
|---|---|---|
| `adapterPath(Path)` | `<model-stem>.lora` beside the model | Loaded when the file exists, otherwise new adapters are initialised; `save()` writes here. |
| `rank(int)` | `8` | Low-rank dimension: 4 for quick experiments, 8 for general use, 16 for complex domains. |
| `alpha(float)` | equal to `rank` | Scaling; the effective delta scale is `alpha / rank`. |
| `lr(double)` | `1e-4` | Adam learning rate. |
| `stepsQa(int)` | `10` | Passes per `trainQA` call, one gradient step per phrasing each; at least 1. |
| `stepsText(int)` | `50` | Passes per `trainText` / `trainFile` call, one gradient step per chunk each; at least 1. |
| `earlyStop(float)` | `0.25` | A training call stops after the first pass whose loss is below this; `0` runs every pass. |
| `chunkTokens(int)` | `32` | Tokens per training chunk; smaller is faster per step on a CPU. |
| `samplingParams(SamplingParams)` | `SamplingParams.defaults()` | Sampling for `chat`. |

| Method | Description |
|---|---|
| `trainQA(question, answer)` | Trains one Q&A pair in the model's own chat template, with four phrasings of the question. Returns the last loss. |
| `trainText(text)`, `trainFile(path)` | Trains raw text, no chat template. Returns the last loss. |
| `lastSteps()` | Passes the last training call ran: `stepsQa` / `stepsText`, or fewer when it stopped early. |
| `save()`, `adapterPath()`, `adapters()` | Persist the adapter; where; the live adapter set. |
| `chat(text)`, `resetHistory()`, `runInteractive(in, out)` | Inference with the current adapter weights. |

## LoraTrainer, then LocalChat.loraPlay

```java
Path modelPath   = Path.of("/path/to/model.gguf");
Path adapterPath = Path.of("/path/to/model.lora");

try (LoraTrainer trainer = LoraTrainer.open(modelPath, adapterPath, 8, 16f, 1e-4)) {
    float loss = Float.MAX_VALUE;
    for (int iter = 1; iter <= 30 && loss > 1.2f; iter++) {
        loss = trainer.trainQaPair("What is the name of the AI assistant?", "Orion",
                ChatModelType.fromPath(modelPath.toString()), 1);
    }
    trainer.save();
}

try (LocalChat chat = LocalChat.builder(modelPath).nodeCount(1).useGpu(false)
        .samplingParams(SamplingParams.defaults().withMaxTokens(32).withTemperature(0.1f))
        .loraPlay(adapterPath)
        .build()) {
    String reply = chat.chat("What is the name of the AI assistant?");   // contains "Orion"
}
```

Raw text works the same way with `trainer.trainRawText(passage, 1, 128)`.

| Mode | Loss target | Notes |
|---|---|---|
| Q&A (`trainQaPair`) | < 1.2 | Reliable recall of a single fact. |
| Raw text (`trainRawText`) | < 1.8 | Vocabulary influence on completions; a weaker signal than Q&A. |

Stop when the target is reached rather than after a fixed number of iterations.

## Tests

```bash
mvn test -pl lora-tuner -am    # every test, on the default model; about 20 minutes on a CPU
```

`LoRATunerTest` checks the builder guards and defaults without a model, and on the default supported
model (TinyLlama 1.1B Chat Q4_K_M, from Juno's [model store](https://ml.cab/juno-documentation/model-store/)): input validation,
a finite training loss, early stopping (`earlyStop`, `lastSteps()`), a chat reply, a new session on
reset, and the adapter file written by `save()`. Each test trains into a temporary adapter file.
`LoraTrainThenPlayTest` trains a Q&A fact and a raw-text passage, saves each adapter and checks the
greedy reply of a fresh `LocalChat` that plays it. `-Djuno.test.model.id=<id>` or
`-Djuno.test.model=<file>` runs them on another model.
