# model-store

The models the showcases are tested on, and the code that puts one on disk. The model-backed tests
of `local-chat` and `lora-tuner` take their model from here; an application can do the same. The
Juno hardware validation kit ([juno-test-kit](https://github.com/ml-cab/juno-test-kit)) ships the
same list and uses the same model directory and `verified.json`, so a model either one downloaded
serves both.

Documentation: [Model Store](https://ml.cab/juno-documentation/model-store/).

## Concepts

- **Model repository**: where models are downloaded from: an id, a title and a base URL. The
  default repository is `HF`, the Hugging Face Hub at `https://huggingface.co`; a model is checked
  out of it at `<url>/<repo>/resolve/<revision>/<file>`.
- **Supported model**: one file in a named repository, pinned to a commit, a size and a SHA-256.
- **Default model**: the one used when none is named, `tinyllama-1.1b`
  (`tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`, 637 MiB).

The list is [`models.json`](src/main/resources/cab/ml/juno/cookbook/models/models.json):

| Id | Model | Repository |
|---|---|---|
| `tinyllama-1.1b` (default) | TinyLlama 1.1B Chat Q4_K_M | `HF` |
| `qwen2.5-3b` | Qwen2.5-3B Instruct Q4_K_M | `HF` |
| `phi-3.5-mini` | Phi-3.5-mini Instruct Q4_K_M | `HF` |
| `mistral-7b` | Mistral 7B Instruct v0.1 Q4_K_M | `HF` |
| `qwen3-1.7b` | Qwen3-1.7B Q4_K_M | `HF` |
| `moondream2` | moondream2 Q5_K (vision, llamafile) | `HF` |

## Model directory

`~/.cache/juno/models/kit`, or `-Djuno.models.dir=<dir>`. Its `verified.json` lists the defaults,
every repository, every supported model with its SHA-256 and checkout URL (`models`), and every file
hashed so far by path, size and modification time (`files`), so a file is hashed once. Writers merge:
a model another tool listed stays.

## Use

```java
ModelStore store = ModelStore.open();
Path tiny = store.ensureDefault(System.out);                              // verified, downloaded if missing
Path qwen = store.ensure(store.catalog().byId("qwen2.5-3b"), System.out);

try (LocalChat chat = LocalChat.builder(tiny).build()) {
    System.out.println(chat.chat("Hello!"));
}
```

`present(model)` only looks (name and size) and writes nothing. `ensure(model, out)` returns the
file when its SHA-256 matches; otherwise it downloads the file from the model's repository and
checks the download, which is deleted and reported as an `IOException` when its hash differs.

## Tests

```bash
mvn test -pl model-store
```

No network: a local HTTP server stands in for the repository. `ModelCatalogTest` checks the defaults,
a pinned Hugging Face checkout URL for every model and the catalog's rejection rules;
`ModelStoreTest` checks verification, download, a refused download, `verified.json` and its earlier
format.
