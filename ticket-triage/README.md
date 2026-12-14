# ticket-triage

Support tickets sorted into queues inside one JVM, with no external service. Two models from Juno's model store
run side by side as two `JunoPlayer`s, and each gives its own opinion:

- an **embedding model** routes a ticket to the queue whose labelled examples it is nearest to (one centroid per
  queue, no generation), finds near-duplicates in a batch and lists its topics;
- a **chat model** votes: its answer is held to the queue names by a logit bias, and five seeded choices give a
  majority and how many agree.

A ticket goes to a queue when both name it and at least 3 of the 5 votes agree; otherwise it goes to `human`,
a person. The user documentation: [Ticket Triage](https://ml.cab/juno-documentation/ticket-triage/).

```java
try (TicketTriage triage = TicketTriage.open("all-minilm-l6-v2", Path.of("tinyllama.gguf"),
        TicketTriage.SUPPORT_QUEUES)) {
    triage.learn(Map.of("payment", paymentExamples, "delivery", deliveryExamples,
            "account", accountExamples, "bug", bugExamples));
    TicketTriage.Decision d = triage.triage("The app crashes every time I open the settings page.", 7);
    d.queue();    // "bug"
    d.reason();   // "5 of 5 votes and the nearest examples agree"
    LoraDatasetReport batch = triage.batch(tickets);   // duplicates() and clusters() of a batch
}
```

## Run

```bash
mvn -pl ticket-triage package
R=ticket-triage/src/test/resources/tickets
java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  -cp "ticket-triage/target/classes:$(mvn -q -pl ticket-triage dependency:build-classpath -Dmdep.outputFile=/dev/stdout)" \
  cab.ml.juno.cookbook.triage.TicketTriageMain --labelled $R/labelled.tsv --batch $R/batch.txt
```

Without `--chat <model.gguf>` the chat model is the default model of Juno's list (TinyLlama 1.1B Chat Q4_K_M).
On a 12-core laptop CPU (Intel Core i5-1240P), with the module's fixture (40 labelled examples, a batch of 14):

```
payment   nearest payment  0.71  vote payment 5/5  My card was charged twice for the same order this morning.
delivery  nearest delivery 0.67  vote delivery 5/5  The tracking for my parcel has not moved since Monday.
human     nearest account  0.68  vote delivery 5/5  I forgot my password and the reset email never arrives.
bug       nearest bug      0.59  vote bug 5/5  The app crashes every time I open the settings page.
human     nearest payment  0.41  vote delivery 5/5  Please send me an invoice with our VAT number.
...
duplicate 0.986: "My card was charged twice for the same order this morning." / "Hi, my card was charged twice ..."
duplicate 0.984: "I forgot my password and the reset email never arrives." / "... the reset e-mail never arrives."
...
topic of 4: I forgot my password and the reset e-mail never arrives.
topic of 4: Export to PDF produces a blank file, please help.
topic of 3: My card was charged twice for the same order this morning.
topic of 3: The tracking for my parcel has not moved since Monday.

learned 40 examples in 649 ms; routed 14 tickets in 83 ms (168.2 per second); voted in 36376 ms (0.38 tickets per
second); batch report in 57 ms
```

Routing by the embedding model costs one small encoder pass per ticket, about 170 tickets per second here. The
vote costs a prompt pass for each of the five choices on the chat model, about 2.6 seconds per ticket here: route
everything, and vote where a second opinion is worth it.

## How it decides

- **Nearest examples.** Each queue is the normalized mean of its labelled examples' unit vectors; a ticket goes
  to the queue with the highest cosine. The router keeps the id of the embedding model its centroids came from
  and refuses a vector of any other model.
- **The vote.** The prompt lists the queues with one line each. Each queue name is a single token of the chat
  model's vocabulary (`payment`, `delivery`, `account`, `bug` are, for TinyLlama; `billing` is not, and is
  refused at startup), those tokens get a logit bias of +100 and the answer is one token long, so every answer
  is a queue name. Five choices run in one request with seed `s`; choice `i` is the answer a single request
  with seed `s + i` gives, so a vote is reproducible.
- **The decision.** Fewer than 3 of 5 votes agreeing, or a vote for another queue than the nearest examples,
  sends the ticket to `human`, with the reason.
- **Batch.** Near-duplicates are pairs with cosine of at least 0.95; topics are k-means clusters, as many as
  there are queues, each listed with the ticket nearest its centre (Juno's `LoraDatasetReport`, the same report
  `./juno lora` writes for a training set).

On the fixture's 40 held-out tickets the nearest examples route 40 right. The vote of the 1.1B chat model is
right on 30; the other 10 disagree with the nearest examples and go to `human`, so every ticket sent to a queue
is in the right one. The small model is sure of itself even when it is wrong (its five choices agree on almost
every ticket), so on this model it is the cross-check with the nearest examples, not the agreement count, that
catches its mistakes; a larger chat model votes better.

## The same over REST

Against `./juno local --api-port 8080` with the same model, one vote is one request with `n` and `logit_bias`
(token ids of TinyLlama's vocabulary: 19179 `payment`, 28289 `delivery`, 3633 `account`, 6494 `bug`):

```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [
    {"role": "system", "content": "You sort customer support tickets into queues: payment, delivery, account, bug. Reply with the queue name."},
    {"role": "user", "content": "The app crashes every time I open the settings page."}],
  "n": 5, "seed": 7, "max_tokens": 1, "temperature": 1.0,
  "logit_bias": {"19179": 100, "28289": 100, "3633": 100, "6494": 100}}' \
  | jq -r '.choices[].message.content | ltrimstr(" ")'
```

Each answer is one token, written with the leading space of a word start (`" bug"`); the five lines are the vote.

## Tests

`mvn clean verify -pl ticket-triage` (about two minutes on a CPU): the router, the vote tally and the decision
rule on synthetic vectors; on the store models, routing of the 40 held-out tickets (at least 38 right), the
planted duplicates found and nothing else, one topic per queue, every vote answer a queue name, the decision
rule on every held-out ticket, a vote equal choice by choice to single seeded requests, and a queue name of
several tokens refused.
