package cab.ml.juno.cookbook.rag;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;
import cab.ml.juno.retrieval.Chunker;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Mode;
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.retrieval.PlayerEmbedder;
import cab.ml.juno.retrieval.PlayerReranker;
import cab.ml.juno.retrieval.Retriever;
import cab.ml.juno.retrieval.RetrieverOptions;
import cab.ml.juno.sampler.GbnfGrammar;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;

/**
 * Answers questions over a folder of documents, privately, in one JVM. Retrieval is Juno's {@link Retriever}: the
 * {@link #RETRIEVE} best passages by the embedding model, joined by keyword search when the question holds an
 * identifier (a code, a flag, a name: {@link Mode#AUTO}), then reordered with a reranker that reads each passage with
 * the question, the orders fused by reciprocal rank ({@link #FUSION_K}) and the best {@link #KEEP} kept. A chat model
 * answers from those only: its citations as JSON under a grammar (one to three ids of the passages it was given), and
 * its answer as one sentence. Three {@link JunoPlayer}s; the vectors stay in memory with the id of the model that made
 * them.
 *
 * <p>Why fusion: when no passage looks relevant to the reranker, its scores sit together near its floor and their
 * order says nothing, while the embedding model may still have found the passage; fusing the ranks keeps that.
 */
public final class PrivateRag implements AutoCloseable {

	public static final String DEFAULT_EMBEDDING = "all-minilm-l6-v2";
	public static final String DEFAULT_RERANKER = "bge-reranker-base";
	public static final int RETRIEVE = 20;
	public static final int KEEP = 5;
	static final int ANSWER_TOKENS = 96;
	static final int CITATION_TOKENS = 80; // the grammar ends the reply after at most three ids
	/** Reciprocal rank fusion constant: score = sum over the orders of 1 / (FUSION_K + rank). */
	static final int FUSION_K = 60;

	/**
	 * @param passages the passages the chat model was given, best first, each with its fused score
	 */
	public record Answer(String text, List<String> citations, List<Hit> passages) {
	}

	private static final ObjectMapper JSON = new ObjectMapper();

	private final JunoPlayer embedder;
	private final JunoPlayer reranker;
	private final JunoPlayer chat;
	private final Retriever retriever;

	private PrivateRag(SupportedModel embedding, JunoPlayer embedder, JunoPlayer reranker, JunoPlayer chat) {
		this.embedder = embedder;
		this.reranker = reranker;
		this.chat = chat;
		this.retriever = Retriever.builder(PlayerEmbedder.of(embedding, embedder))
				.reranker(PlayerReranker.of(reranker))
				.options(new RetrieverOptions(RETRIEVE, KEEP, FUSION_K, Mode.AUTO))
				.build();
	}

	/**
	 * @param embeddingId an embedding model of Juno's model list (its query and document prefixes are used)
	 * @param rerankerId  a reranker of Juno's model list
	 * @param chatModel   the chat model's GGUF
	 */
	public static PrivateRag open(String embeddingId, String rerankerId, Path chatModel)
			throws IOException, InterruptedException {
		ModelStore store = ModelStore.open();
		SupportedModel emb = store.catalog().byId(embeddingId);
		SupportedModel rr = store.catalog().byId(rerankerId);
		if (!"embedding".equals(emb.capability()) || !"rerank".equals(rr.capability()))
			throw new IllegalArgumentException(embeddingId + " must be an embedding model and " + rerankerId
					+ " a reranker of Juno's model list");
		JunoPlayer e = JunoPlayer.builder(store.ensure(emb, System.out)).build();
		JunoPlayer r = JunoPlayer.builder(store.ensure(rr, System.out)).build();
		JunoPlayer c = JunoPlayer.builder(chatModel).build();
		return new PrivateRag(emb, e, r, c);
	}

	/** Reads every {@code .md} and {@code .txt} file under {@code folder}, in name order, and indexes its passages. */
	public void ingest(Path folder) throws IOException {
		List<Path> files;
		try (Stream<Path> s = Files.walk(folder)) {
			files = s.filter(Files::isRegularFile).filter(p -> {
				String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
				return n.endsWith(".md") || n.endsWith(".txt");
			}).sorted().toList();
		}
		for (Path f : files)
			for (Passage p : Chunker.chunks(f.getFileName().toString(), Files.readString(f)))
				retriever.add(p);
	}

	public int size() {
		return retriever.size();
	}

	/** The best {@link #KEEP} passages for the question, each with its fused score. */
	public List<Hit> rank(String question) {
		return retriever.search(question);
	}

	/**
	 * Rank, then answer, greedy, in two short calls: the citations under a grammar (one to three ids of the kept
	 * passages, as JSON), then the answer as one sentence of free text from the cited passages. A grammar over the
	 * answer text itself would make every token expensive to constrain.
	 */
	public Answer answer(String question) {
		List<Hit> passages = rank(question);
		StringBuilder context = new StringBuilder();
		for (Hit h : passages)
			context.append('[').append(h.passage().id()).append("] ").append(h.passage().text()).append("\n\n");
		String citeRaw = chat.chat(List.of(
				ChatMessage.system("You pick the passages of a company handbook that answer a question. Reply in JSON "
						+ "with \"citations\": the ids in brackets of the passages that answer it."),
				ChatMessage.user(context + "Question: " + question)),
				SamplingParams.deterministic().withMaxTokens(CITATION_TOKENS)
						.withGrammar(GbnfGrammar.parse(citationGrammar(passages)))).text();
		List<String> citations = new ArrayList<>();
		try {
			JSON.readTree(citeRaw).path("citations").forEach(c -> {
				if (!citations.contains(c.asText()))
					citations.add(c.asText());
			});
		} catch (IOException e) {
			throw new IllegalStateException("the chat model's reply is not the JSON its grammar allows: " + citeRaw, e);
		}
		// answer from the cited passages only (all of them if none was cited): consistent with the citations, and
		// a small model is less likely to take its answer from a neighbouring passage
		StringBuilder cited = new StringBuilder();
		for (Hit h : passages)
			if (citations.isEmpty() || citations.contains(h.passage().id()))
				cited.append(h.passage().text()).append("\n\n");
		String text = chat.chat(List.of(
				ChatMessage.system("You answer questions about a company handbook using only the passages given, in "
						+ "one short sentence with the exact figures from the passages."),
				ChatMessage.user(cited + "Question: " + question)),
				// a small chat model tends to go on with a question of its own: stop there
				SamplingParams.deterministic().withMaxTokens(ANSWER_TOKENS).withStopStrings("\nQuestion:")).text().strip();
		if (text.regionMatches(true, 0, "Answer:", 0, 7))
			text = text.substring(7).strip();
		return new Answer(text, List.copyOf(citations), passages);
	}

	/** {@code {"citations": [one to three ids of the given passages]}} */
	static String citationGrammar(List<Hit> passages) {
		StringBuilder ids = new StringBuilder();
		for (Hit h : passages)
			ids.append(ids.length() == 0 ? "" : " | ").append("\"\\\"").append(h.passage().id()).append("\\\"\"");
		return "root ::= \"{\\\"citations\\\": [\" cite ( \", \" cite )? ( \", \" cite )? \"]}\"\n"
				+ "cite ::= " + ids + "\n";
	}

	@Override
	public void close() {
		chat.close();
		reranker.close();
		embedder.close();
	}
}
