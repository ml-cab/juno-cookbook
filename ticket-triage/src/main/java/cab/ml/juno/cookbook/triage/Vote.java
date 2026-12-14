package cab.ml.juno.cookbook.triage;

import java.util.List;

/**
 * The chat model's answers over several seeded choices and the queue most of them named.
 *
 * @param queue    the queue named most often; on a tie, the one listed first among the labels
 * @param agreeing how many answers named it
 * @param answers  every answer, in choice order (choice {@code i} ran with seed {@code s + i})
 */
public record Vote(String queue, int agreeing, List<String> answers) {

	/** Share of the answers that named {@link #queue}: the vote's confidence. */
	public double agreement() {
		return answers.isEmpty() ? 0 : (double) agreeing / answers.size();
	}

	/**
	 * @param labels the queue names in their listed order (the tie-break)
	 * @throws IllegalArgumentException for an answer that is not one of the labels
	 */
	public static Vote tally(List<String> answers, List<String> labels) {
		if (answers.isEmpty())
			throw new IllegalArgumentException("a vote needs at least one answer");
		int[] counts = new int[labels.size()];
		for (String a : answers) {
			int i = labels.indexOf(a);
			if (i < 0)
				throw new IllegalArgumentException("answer '" + a + "' is not one of " + labels);
			counts[i]++;
		}
		int best = 0;
		for (int i = 1; i < counts.length; i++)
			if (counts[i] > counts[best])
				best = i;
		return new Vote(labels.get(best), counts[best], List.copyOf(answers));
	}
}
