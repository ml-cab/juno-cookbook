# spring-proxy

A Spring Boot REST front-end that **forwards every Juno API endpoint** (see
[Part 5. REST API](https://ml.cab/juno-documentation/juno-native-api/)) to a configurable upstream
Juno API server. The Spring
controller is a wire-faithful reverse proxy: request and response bodies are streamed
byte-for-byte and the upstream `Content-Type` decides whether the response is a
blocking JSON envelope or an SSE stream. OpenAI SDKs and `curl` clients work
unchanged against it.

## Requirements

- JDK 25+ (juno-player is compiled for Java 25).
- Maven 3.9+.
- A running Juno API server, for example `./juno local --model-path /path/to/model.gguf --api-port 8081`.

## Architecture

```
client  --HTTP-->  spring-proxy (Spring Boot, :8080)  --HTTP-->  Juno (--api-port 8081)
                            |
                            +-- /ping                     -> "OK" (handled locally)
                            +-- /v1/chat/completions      -> proxied (blocking + SSE)
                            +-- /v1/models                -> proxied
                            +-- /v1/models/{model}        -> proxied (dotted IDs OK)
                            +-- /v1/inference             -> proxied (native blocking)
                            +-- /v1/inference/stream      -> proxied (native SSE)
                            +-- /v1/chat                  -> calls JunoHttpClient
                                                             (juno-player on the classpath)
```

The proxy uses the JDK's `java.net.http.HttpClient` for byte-level fidelity. A
`cab.ml.juno.player.JunoHttpClient` bean is also wired and exercised through
`POST /v1/chat`, which serves as a small typed integration sample using the
juno-player API directly.

## Configuration

Set in `application.properties`, system properties, or environment variables.

| Property                          | Default                  | Description                                          |
|-----------------------------------|--------------------------|------------------------------------------------------|
| `server.port`                     | `8080`                   | Spring Boot listen port.                             |
| `juno.upstream.url`               | `http://localhost:8081`  | Base URL of the Juno API server.                 |
| `juno.upstream.connect-timeout-ms`| `5000`                   | Connect timeout for upstream calls (ms).             |
| `juno.upstream.request-timeout-ms`| `300000`                 | Per-request timeout, including streaming reads (ms). |

Example overrides:

```bash
JUNO_UPSTREAM_URL=http://gpu-host:8081 mvn spring-boot:run -pl spring-proxy
# or
java -jar spring-proxy/target/spring-proxy-0.1.2.jar --juno.upstream.url=http://gpu-host:8081
```

## Endpoints

| Method | Path                       | Behavior                                                                 |
|--------|----------------------------|--------------------------------------------------------------------------|
| GET    | `/ping`                    | Returns `OK` (local; no upstream call).                                  |
| POST   | `/v1/chat/completions`     | Proxied to juno. Accepts blocking JSON or SSE based on request `stream`. |
| GET    | `/v1/models`               | Proxied to juno.                                                         |
| GET    | `/v1/models/{model}`       | Proxied to juno; `{model}` accepts dots/dashes (e.g. `tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf`). |
| POST   | `/v1/inference`            | Proxied to juno (native blocking shape).                                 |
| POST   | `/v1/inference/stream`     | Proxied to juno (native SSE stream).                                     |
| POST   | `/v1/chat`                 | In-process call via `JunoHttpClient.blockingOpenAiChat`. JSON body: `{"model": "...", "prompt": "...", "maxTokens": 128, "temperature": 0.7}` → `{"model": "...", "text": "..."}`. |

## Build

From the `juno-cookbook` root:

```bash
mvn clean package -pl spring-proxy
```

## Run

```bash
# 1. Start a Juno API server (separate terminal)
./juno local --model-path /path/to/model.gguf --api-port 8081

# 2. Start the proxy (from the juno-cookbook root)
mvn spring-boot:run -pl spring-proxy
# or
java -jar spring-proxy/target/spring-proxy-0.1.2.jar
```

## Verify

```bash
# Local liveness
curl http://localhost:8080/ping

# Forwarded model list
curl http://localhost:8080/v1/models

# Forwarded blocking completion (OpenAI shape)
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "What is Java?"}]
  }'

# Forwarded streaming completion (OpenAI SSE)
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
    "messages": [{"role": "user", "content": "Tell me a joke."}],
    "stream": true
  }'

# Convenience endpoint backed by JunoHttpClient
curl http://localhost:8080/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"model":"tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf","prompt":"Ping","maxTokens":32}'
```

OpenAI SDKs work without modification — point `base_url` at `http://localhost:8080/v1`.

## Test

### Unit / integration

```bash
mvn test -pl spring-proxy
```

No model is needed: tests run against an in-process `com.sun.net.httpserver.HttpServer` standing in
for the Juno API server. They cover:

- `/ping` still returns `OK`
- `/v1/models` and `/v1/models/{model}` (with dotted IDs) are forwarded
- `/v1/chat/completions` blocking JSON, including request-body and custom-header propagation
- `/v1/chat/completions` SSE byte-stream pass-through
- `/v1/inference` blocking JSON and `/v1/inference/stream` SSE

### End-to-end smoke (`test-endpoints.sh`)

Runs `curl` against every endpoint of a *running* proxy. Auto-discovers
a loaded model from `GET /v1/models` so it works against any juno upstream out
of the box.

```bash
# Start Juno and the proxy (separate terminals), then:
spring-proxy/test-endpoints.sh

# Override base URL / model / prompt:
BASE_URL=http://gpu-host:8080 spring-proxy/test-endpoints.sh
MODEL=tinyllama-1.1b-chat-v1.0.Q4_K_M-merged.gguf spring-proxy/test-endpoints.sh
PROMPT='Explain JVM virtual threads.' spring-proxy/test-endpoints.sh
```

Exit code is `0` when every endpoint returns the expected status (and the
expected body fragment for endpoints that ship a deterministic envelope), `1`
otherwise. Each line prints a 200-byte body snippet to make failures
immediately diagnosable.

## Code

| Class | Role |
|---|---|
| `SpringProxyApplication` | Spring Boot entry point. |
| `JunoProxyController` | The forwarding endpoints and `POST /v1/chat`. |
| `JunoConfig` | The `java.net.http.HttpClient` and `JunoHttpClient` beans. |
| `JunoUpstreamProperties` | `juno.upstream.*` settings. |
| `PingController` | `GET /ping`. |

Package: `cab.ml.juno.cookbook.proxy`.
