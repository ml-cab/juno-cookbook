package cab.ml.juno.cookbook.triage;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import cab.ml.juno.coordinator.GenerationResult;
import cab.ml.juno.player.JunoPlayer;
import cab.ml.juno.sampler.SamplingParams;
import cab.ml.juno.tokenizer.ChatMessage;
import cab.ml.juno.tokenizer.Tokenizer;

/**
 * Asks a chat model which queue a ticket belongs to, with its answer held to the queue names: each name is one
 * token of the model's vocabulary, those tokens get a logit bias of {@link #BIAS} and the answer is one token
 * long, so every answer is a queue name. A bias holds only the first token of an answer, which is why every name
 * must be a single token; a name of several tokens is refused (it would need a grammar instead).
 *
 * <p>{@link #vote} draws {@code n} seeded choices in one request ({@link JunoPlayer#choices}); with seed
 * {@code s}, choice {@code i} is the answer a single request with seed {@code s + i} gives, so a vote is
 * reproducible.
 */
public final class GenerativeClassifier {

	/** Added to each queue name's logit: far above any other token's. */
	public static final float BIAS = 100f;
	/** Sampled at temperature 1 among the queue names: the vote then reflects the model's own preference. */
	static final float TEMPERATURE = 1.0f;

	private final JunoPlayer chat;
	private final List<String> labels;
	private final SamplingParams params;
	private final String instruction;

	/**
	 * @param chat         a chat model
	 * @param descriptions each queue's name (one token of the model) and what belongs in it, in listed order
	 * @throws IllegalArgumentException when a queue name is not a single token of the chat model
	 */
	public GenerativeClassifier(JunoPlayer chat, Map<String, String> descriptions) {
		this.chat = chat;
		this.labels = List.copyOf(descriptions.keySet());
		Map<String, Integer> tokens = labelTokens(chat.tokenizer(), labels);
		Map<Integer, Float> bias = new LinkedHashMap<>();
		tokens.forEach((label, id) -> {
			bias.put(id, BIAS);
		});
		this.params = SamplingParams.defaults().withTemperature(TEMPERATURE).withRepetitionPenalty(1.0f)
				.withMaxTokens(1).withLogitBias(bias);
		StringBuilder sb = new StringBuilder("You sort customer support tickets into queues. The queues are:\n");
		descriptions.forEach((q, d) -> sb.append("- ").append(q).append(": ").append(d).append('\n'));
		sb.append("Reply with the name of the one queue the ticket belongs to.");
		this.instruction = sb.toString();
	}

	/**
	 * The token of each label, as the model writes it at the start of a word.
	 *
	 * @throws IllegalArgumentException for a label the model writes as several tokens
	 */
	static Map<String, Integer> labelTokens(Tokenizer tokenizer, List<String> labels) {
		Map<String, Integer> out = new LinkedHashMap<>();
		for (String label : labels) {
			int[] ids = tokenizer.encode(label);
			if (ids.length > 0 && ids[0] == tokenizer.bosTokenId())
				ids = Arrays.copyOfRange(ids, 1, ids.length);
			if (ids.length != 1 || !tokenizer.decodeToken(ids[0]).strip().equals(label))
				throw new IllegalArgumentException("queue name '" + label + "' is " + ids.length
						+ " tokens of this model; a logit bias holds one token, so pick a name that is a single token");
			if (out.containsValue(ids[0]))
				throw new IllegalArgumentException("queue name '" + label + "' has the token of another queue name");
			out.put(label, ids[0]);
		}
		return out;
	}

	public List<String> labels() {
		return labels;
	}

	/** One answer, sampled with {@code seed}. */
	public String classify(String ticket, long seed) {
		return label(chat.chat(messages(ticket), params.withSeed(seed)));
	}

	/** {@code n} answers in one request, seeds {@code seed} .. {@code seed + n - 1}, and the queue most named. */
	public Vote vote(String ticket, int n, long seed) {
		List<String> answers = new ArrayList<>(n);
		for (GenerationResult r : chat.choices(messages(ticket), n, params.withSeed(seed)))
			answers.add(label(r));
		return Vote.tally(answers, labels);
	}

	private List<ChatMessage> messages(String ticket) {
		return List.of(ChatMessage.system(instruction), ChatMessage.user(ticket));
	}

	private String label(GenerationResult r) {
		String text = r.text().strip();
		if (!labels.contains(text))
			throw new IllegalStateException("the chat model answered '" + r.text() + "', not a queue name: the bias "
					+ "did not hold");
		return text;
	}
}
