package cab.ml.juno.cookbook.rag;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.stream.Stream;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.player.RerankModel;
import cab.ml.juno.player.models.ModelStore;
import cab.ml.juno.player.models.SupportedModel;
import cab.ml.juno.sampler.GbnfGrammar;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;

/**
 * Answers questions over a folder of documents, privately, in one JVM: an embedding model retrieves the
 * {@link #RETRIEVE} nearest passages, a reranker reads each with the question, the two orders are fused
 * (reciprocal rank fusion, {@link #FUSION_K}) and the best {@link #KEEP} kept; a chat model answers from those
 * only: its citations as JSON under a grammar (one to three ids of the passages it was given), and its answer as
 * one sentence. Three {@link JunoPlayer}s; the vectors stay in memory with the id of the model that made them.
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
	/** Reciprocal rank fusion constant: score = sum over the two orders of 1 / (FUSION_K + rank). */
	static final int FUSION_K = 60;

	/** A passage and its score (cosine from retrieval, relevance logit from the reranker). */
	public record Hit(Chunk chunk, double score) {
	}

	/**
	 * @param passages the passages the chat model was given, best first
	 */
	public record Answer(String text, List<String> citations, List<Hit> passages) {
	}

	private static final ObjectMapper JSON = new ObjectMapper();

	private final JunoPlayer embedder;
	private final JunoPlayer reranker;
	private final JunoPlayer chat;
	private final String queryPrefix;
	private final String documentPrefix;
	private final VectorIndex index;

	private PrivateRag(JunoPlayer embedder, JunoPlayer reranker, JunoPlayer chat, String queryPrefix,
			String documentPrefix) {
		this.embedder = embedder;
		this.reranker = reranker;
		this.chat = chat;
		this.queryPrefix = queryPrefix == null ? "" : queryPrefix;
		this.documentPrefix = documentPrefix == null ? "" : documentPrefix;
		this.index = new VectorIndex(embedder.modelId());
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
		return new PrivateRag(e, r, c, emb.queryPrefix(), emb.documentPrefix());
	}

	/** Reads every {@code .md} and {@code .txt} file under {@code folder}, in name order, and embeds its passages. */
	public void ingest(Path folder) throws IOException {
		List<Path> files;
		try (Stream<Path> s = Files.walk(folder)) {
			files = s.filter(Files::isRegularFile).filter(p -> {
				String n = p.getFileName().toString().toLowerCase(Locale.ROOT);
				return n.endsWith(".md") || n.endsWith(".txt");
			}).sorted().toList();
		}
		for (Path f : files)
			for (Chunk c : Chunker.chunks(f.getFileName().toString(), Files.readString(f)))
				index.add(c, embedder.embed(documentPrefix + c.text()));
	}

	public int size() {
		return index.size();
	}

	/** The {@code k} passages nearest to the question by the embedding model. */
	public List<Hit> retrieve(String question, int k) {
		return index.search(embedder.modelId(), embedder.embed(queryPrefix + question), k);
	}

	/** The best {@code keep} of {@code hits}, each read together with the question by the reranker. */
	public List<Hit> rerank(String question, List<Hit> hits, int keep) {
		List<RerankModel.Ranked> ranked = reranker.rerank(question, hits.stream().map(h -> h.chunk().text()).toList());
		List<Hit> out = new ArrayList<>();
		for (RerankModel.Ranked r : ranked.subList(0, Math.min(keep, ranked.size())))
			out.add(new Hit(hits.get(r.index()).chunk(), r.score()));
		return out;
	}

	/**
	 * The best {@code keep} passages for the question: retrieved, reranked, and the two orders fused; each hit's
	 * score is its fused score.
	 */
	public List<Hit> rank(String question, int keep) {
		List<Hit> retrieved = retrieve(question, RETRIEVE);
		return fuse(retrieved, rerank(question, retrieved, retrieved.size()), keep);
	}

	static List<Hit> fuse(List<Hit> first, List<Hit> second, int keep) {
		java.util.Map<String, Double> score = new java.util.HashMap<>();
		java.util.Map<String, Chunk> chunk = new java.util.HashMap<>();
		for (List<Hit> order : List.of(first, second))
			for (int i = 0; i < order.size(); i++) {
				score.merge(order.get(i).chunk().id(), 1.0 / (FUSION_K + i + 1), Double::sum);
				chunk.put(order.get(i).chunk().id(), order.get(i).chunk());
			}
		List<Hit> out = new ArrayList<>();
		score.forEach((id, s) -> out.add(new Hit(chunk.get(id), s)));
		// ties: the first order decides
		List<String> firstOrder = first.stream().map(h -> h.chunk().id()).toList();
		out.sort(java.util.Comparator.comparingDouble(Hit::score).reversed()
				.thenComparingInt(h -> firstOrder.indexOf(h.chunk().id())));
		return List.copyOf(out.subList(0, Math.min(keep, out.size())));
	}

	/**
	 * Rank, then answer, greedy, in two short calls: the citations under a grammar (one to three ids of the kept
	 * passages, as JSON), then the answer as one sentence of free text from the cited passages. A grammar over the
	 * answer text itself would make every token expensive to constrain.
	 */
	public Answer answer(String question) {
		List<Hit> passages = rank(question, KEEP);
		StringBuilder context = new StringBuilder();
		for (Hit h : passages)
			context.append('[').append(h.chunk().id()).append("] ").append(h.chunk().text()).append("\n\n");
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
			if (citations.isEmpty() || citations.contains(h.chunk().id()))
				cited.append(h.chunk().text()).append("\n\n");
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
			ids.append(ids.length() == 0 ? "" : " | ").append("\"\\\"").append(h.chunk().id()).append("\\\"\"");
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
