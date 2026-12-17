# juno-cookbook

Showcases for [Juno](https://github.com/ml-cab/juno), the distributed LLM inference and LoRA
fine-tuning engine for the JVM. Each showcase is one module of this Maven project and consumes Juno
the way an application does: through `juno-bom` and the published `cab.ml` artifacts.

| Module | What it shows | Needs at run time |
|---|---|---|
| [`local-chat`](local-chat/README.md) | `LocalChat`: a GGUF model loaded into the same JVM, multi-turn chat with KV-cache reuse, optional LoRA adapter at inference | a GGUF model |
| [`lora-tuner`](lora-tuner/README.md) | `LoRATuner`: LoRA fine-tuning in the same JVM, then chat with the trained adapter; train with `LoraTrainer` and play the adapter with `LocalChat` | a GGUF model |
| [`spring-proxy`](spring-proxy/README.md) | A Spring Boot REST front-end that forwards every Juno API endpoint (OpenAI-compatible and native, blocking and SSE) to a running Juno API server, and one typed endpoint through `JunoHttpClient` | a running Juno API server |
| [`private-rag`](private-rag/README.md) | `PrivateRag`: questions over a folder of documents in one JVM; an embedding model retrieves, a reranker reorders (fused with the retrieval order), a chat model answers as JSON citing the passages | an embedding model, a reranker, a GGUF chat model (all from Juno's model store) |
| [`adapter-router`](adapter-router/README.md) | A Spring Boot front-end for several LoRA adapters: each chat request goes to the Juno server of the adapter whose profile is nearest by an embedding model, or to the base model below a floor; an optional semantic answer cache | Juno API servers (one per adapter), adapter profiles, an embedding model |
| [`ticket-triage`](ticket-triage/README.md) | `TicketTriage`: support tickets sorted into queues in one JVM; routing by the nearest labelled examples, near-duplicates and topics of a batch, and a chat model's vote (`n` seeded choices, held to the queue names by `logit_bias`); disagreements go to a person | an embedding model, a GGUF chat model (both from Juno's model store) |

The user documentation describes each showcase:
[Part 14. Cookbook](https://ml.cab/juno-documentation/cookbook/).

## Requirements

- JDK 25+
- Maven 3.8+
- For the `local-chat` and `lora-tuner` tests: network access on the first build, which downloads
  the default model, `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf` (637 MiB), into
  `~/.cache/juno/models`, through Juno's model store
  ([Model Store](https://ml.cab/juno-documentation/model-store/)). To use the showcases with
  another model, any GGUF model Juno supports works
  ([Supported Models](https://ml.cab/juno-documentation/supported-models/); for LoRA,
  [Architecture Support](https://ml.cab/juno-documentation/architecture-support/)).

No GPU is required. `local-chat` uses CUDA when it is available and falls back to the CPU.

## Build

```bash
mvn clean verify                    # every module, every test
mvn clean verify -pl spring-proxy   # one module
```

`spring-proxy` produces an executable jar, `spring-proxy/target/spring-proxy-0.1.3.jar`.

## Tests

Every test runs; none is skipped. The tests that need a model run on the default supported model,
which Juno's model store (`cab.ml.juno.player.models.ModelStore`) takes from `~/.cache/juno/models`,
verifying its SHA-256 and downloading it
from Hugging Face when it is missing. A model that cannot be found, downloaded or verified fails
those tests.

```bash
mvn clean verify                                        # every test, default model
mvn clean verify -pl local-chat,spring-proxy              # without the LoRA training (minutes on a CPU)
mvn test -Djuno.test.model.id=moondream2                # the other model of Juno's list
mvn test -Djuno.test.model=/path/to/model.gguf          # a file of your own
mvn test -Djuno.models.dir=/data/models                 # another model directory
```

The `lora-tuner` tests train adapters and take about 20 minutes on a CPU with TinyLlama. The
`spring-proxy` tests need no model: an in-process HTTP server stands in for Juno.

Surefire runs the tests with Juno's runtime flags (`--add-modules jdk.incubator.vector
--enable-native-access=ALL-UNNAMED`, property `juno.jvm.flags` in `pom.xml`). Pass the same flags
to `java` when you run your own application on Juno: without the Vector API module, CPU matrix
multiplication takes the slower float path.

## Juno version

Every module is built against the Juno release in the `juno.version` property of the root
`pom.xml` (currently `0.1.3`), imported through the BOM:

```xml
<dependencyManagement>
  <dependencies>
    <dependency>
      <groupId>cab.ml</groupId>
      <artifactId>juno-bom</artifactId>
      <version>0.1.3</version>
      <type>pom</type>
      <scope>import</scope>
    </dependency>
  </dependencies>
</dependencyManagement>
```

To build against a local Juno checkout, run `mvn install -DskipTests` in it, then build here with
`-Djuno.version=<its version>`.

## Layout

```
juno-cookbook/
  pom.xml                          parent: modules, juno-bom, test and compiler settings
  local-chat/
    src/main/java/cab/ml/juno/cookbook/LocalChat.java
    src/test/java/cab/ml/juno/cookbook/   LocalChatTest (model), LocalChatBuilderTest, TestModel
  lora-tuner/
    src/main/java/cab/ml/juno/cookbook/LoRATuner.java
    src/test/java/cab/ml/juno/cookbook/   LoRATunerTest, LoraTrainThenPlayTest (model), TestModel
  spring-proxy/
    src/main/java/cab/ml/juno/cookbook/proxy/   SpringProxyApplication, JunoProxyController, ...
    src/main/resources/application.properties
    src/test/java/cab/ml/juno/cookbook/proxy/   JunoProxyControllerTest, PingControllerTest
    test-endpoints.sh              curl smoke test against a running proxy
```

Artifacts: `cab.ml:juno-cookbook` (parent) and `cab.ml.cookbook:local-chat`, `lora-tuner`,
`spring-proxy`.

## License

Apache 2.0. See [LICENSE](LICENSE).
