# local-chat

In-process inference with [Juno](https://github.com/ml-cab/juno): no external server, no forked
processes. The model runs inside the same JVM.

`LocalChat` is a thin wrapper around Juno's `GenerationLoop`. It loads a GGUF model with the same
wiring as `./juno local`, keeps a multi-turn session whose KV cache is reused across turns, and
exposes a single `chat(String)` method. It can apply a trained LoRA adapter at inference
(`loraPlay`), the programmatic form of `./juno local --lora-play`.

## Basic single-turn inference

```java
try (LocalChat chat = LocalChat.builder(Path.of("/path/to/model.gguf")).build()) {
    String reply = chat.chat("What is 2 + 2?");
    System.out.println(reply);
}
```

| Builder method | Default | Description |
|---|---|---|
| `nodeCount(int)` | `3` | In-process pipeline shards. Use `1` for the smallest memory footprint. |
| `useGpu(boolean)` | `true` | Use CUDA when it is available; falls back to the CPU otherwise. |
| `samplingParams(SamplingParams)` | `SamplingParams.defaults()` | Temperature, top-k, top-p, max tokens. |
| `systemPrompt(String)` | context-retention prompt | Prepended to every request. `null` or blank disables it. |
| `loraPlay(Path)` | `null` (base model) | Apply a trained `.lora` adapter at inference. |

## Multi-turn chat

The KV cache is keyed on the session ID, so earlier turns are not prefilled again.

```java
try (LocalChat chat = LocalChat.builder(Path.of("/path/to/model.gguf"))
        .nodeCount(1)
        .useGpu(false)
        .samplingParams(SamplingParams.defaults().withMaxTokens(128).withTemperature(0.7f))
        .build()) {

    chat.chat("My name is Viktor. Remember that.");
    String reply = chat.chat("What is my name?");   // contains "Viktor"
}
```

```java
chat.resetHistory();                          // evicts the KV cache, starts a new session
chat.runInteractive(System.in, System.out);   // terminal loop; "exit" or "quit" ends it
```

## Deterministic mode

```java
SamplingParams det = SamplingParams.deterministic().withMaxTokens(32);
try (LocalChat chat = LocalChat.builder(modelPath).samplingParams(det).build()) {
    String first  = chat.chat("Capital of France?");
    chat.resetHistory();
    String second = chat.chat("Capital of France?");   // first.equals(second)
}
```

## With a LoRA adapter

```java
try (LocalChat chat = LocalChat.builder(modelPath)
        .loraPlay(Path.of("/path/to/model.lora"))
        .build()) {
    String reply = chat.chat("What is the name of the AI assistant?");
}
```

The adapter comes from `LoraTrainer.save()`, `LoRATuner.save()` (module `lora-tuner`) or the
`/save` command of `./juno lora`.

## Tests

```bash
mvn test -pl local-chat -am    # builder checks and the model-backed chat tests, a few minutes on a CPU
```

`LocalChatBuilderTest` checks the builder guards without a model. `LocalChatTest` runs on the
default supported model (TinyLlama 1.1B Chat Q4_K_M, from Juno's [model store](https://ml.cab/juno-documentation/model-store/))
and checks a single-turn reply, recall of a fact across turns, that a reset forgets it, that
deterministic sampling repeats itself, history bookkeeping, `runInteractive`, and blank-input
rejection. The conversation tests decode greedily, so with the pinned model each reply is the same
on every run; the recall prompts are chosen for that model.
