# adapter-router

A Spring Boot service in front of several Juno servers, one per LoRA adapter plus one for the base
model. Each chat request is embedded with the embedding model the adapters were profiled with and
forwarded to the server of the adapter whose profile is nearest; below a cosine floor the base model
answers. Optional semantic answer cache. The user documentation:
[Adapter Router](https://ml.cab/juno-documentation/adapter-router/).

```
client --> adapter-router (:8080) --> Juno + billing.lora  (:8082)
                 |                --> Juno + cooking.lora  (:8083)
                 | embedding      --> Juno, base model     (:8081)  below the floor
```

## Run

1. Train each adapter with a profile, all with one embedding model:
   `./juno lora --model-path <base>.gguf --lora-path billing.lora --profile-model all-minilm-l6-v2`,
   then `/train-file-qa ...` and `/save` (writes `billing.profile.json`).
2. Serve the base model and each adapter from its own Juno process:
   `./juno local --model-path <base>.gguf --api-port 8081` and
   `./juno local --model-path <base>.gguf --lora-play billing.lora --api-port 8082`.
   Each process holds its own copy of the base model: N adapters cost N + 1 times its memory.
   Or serve them all from one process (one copy of the base model) and set
   `router.routing=per-request` with `router.serve-url`:
   `./juno local --model-path <base>.gguf --api-port 8081 --lora-serve billing=billing.lora,cooking=cooking.lora`.
3. Start the router:

```bash
mvn -pl adapter-router package
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  -jar adapter-router/target/adapter-router-0.1.3.jar \
  --router.base-url=http://localhost:8081 \
  --router.adapters[0].name=billing \
  --router.adapters[0].profile=/adapters/billing.profile.json \
  --router.adapters[0].url=http://localhost:8082
```

```bash
curl -s localhost:8080/router/route -H 'Content-Type: application/json' \
  -d '{"text":"Can you send me a copy of the March invoice?"}'
curl -si localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"m","messages":[{"role":"user","content":"Can you send me a copy of the March invoice?"}]}'
# X-Juno-Adapter: billing
```

## Configuration

`src/main/resources/application.properties` lists every property: `router.routing` (`processes`, or
`per-request` with `router.serve-url`),
`router.encoder` (an id of Juno's model list or a GGUF path), `router.floor` (default 0.27, measured
on the test adapters; measure yours with `/router/route`), `router.cache-threshold` (0 = off),
`router.base-url`, `router.adapters[i].name|profile|url`. The router refuses to start on profiles of
different embedding models.

## Tests

`mvn clean verify -pl adapter-router`: routing accuracy on held-out questions of three test adapters
(at least 27 of 30), off-topic fallback, encoder refusals, forwarding to stand-in Juno servers, the
cache on and off. The embedding model (all-MiniLM-L6-v2, 25 MB) comes from Juno's model store.
