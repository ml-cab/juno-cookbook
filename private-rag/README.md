# private-rag

Questions over a folder of Markdown or text files, answered inside one JVM with no external service. Three
models from Juno's model store run side by side as three `JunoPlayer`s: an embedding model retrieves passages,
a reranker reorders them (fused with the retrieval order), and a chat model answers from the best ones and
cites them. The user documentation: [Private RAG](https://ml.cab/juno-documentation/private-rag/).

```java
try (PrivateRag rag = PrivateRag.open("all-minilm-l6-v2", "bge-reranker-base", Path.of("tinyllama.gguf"))) {
    rag.ingest(Path.of("handbook"));
    PrivateRag.Answer a = rag.answer("Where can I leave my bicycle?");
    a.text();        // "Bike parking is in the basement, reached by the ramp on the north side."
    a.citations();   // [office.md#parking-and-bikes, ...]
}
```

## Run

```bash
mvn -pl private-rag package
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  -cp "private-rag/target/classes:$(mvn -q -pl private-rag dependency:build-classpath -Dmdep.outputFile=/dev/stdout)" \
  cab.ml.juno.cookbook.rag.PrivateRagMain private-rag/src/test/resources/handbook \
  ~/.cache/juno/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf "Where can I leave my bicycle?"
```

On a 12-core laptop CPU, with the test handbook (6 files, 17 passages):

```
Ingested 17 passages in 537 ms
Answer:    Bike parking is in the basement, reached by the ramp on the north side.
Citations: [office.md#parking-and-bikes, leave.md#annual-leave, security.md#visitors]
    0.033  office.md#parking-and-bikes
    0.032  leave.md#annual-leave
    0.032  security.md#visitors
    0.031  office.md#location-and-hours
    0.031  expenses.md#travel
Java heap in use: 1823 MiB
```

Memory with the three models loaded: 1.8 GiB of Java heap, 3.3 GB resident (all-MiniLM-L6-v2, bge-reranker-base,
TinyLlama 1.1B Q4_K_M). The scores printed are the fused ranks (reciprocal rank fusion), not probabilities.

## How it answers

Passages: one per `##` section of a Markdown file (`file#section-slug`), one per paragraph otherwise (`file#n`).
The question is embedded and the 20 nearest passages retrieved, joined by keyword search when the question
holds an identifier such as an error code (Juno's `retrieval` module, automatic mode); the reranker scores each with the question; the
two orders are fused and the best 5 kept. The chat model then answers in two short greedy calls: the citations
as JSON under a grammar (one to three of the 5 ids, nothing else is possible), then one sentence from the cited
passages.

## Tests

`mvn clean verify -pl private-rag` (about a minute and a half on a CPU): rank fusion and the citation grammar
(chunking, the indexes and the model check are tested in Juno's `retrieval` module); on the store models, retrieval
on 14 questions worded without the handbook's own phrases (answering section in the top 5 for all, first for at
least 12), over the handbook plus an IT page on three questions that hinge on a code (top 5 for all, first for
at least 2) and three answers (citations only among
the passages given, the expected figure in the answer).
