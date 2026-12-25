package cab.ml.juno.cookbook.rag;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.retrieval.Hit;

/**
 * Private RAG on the fixture handbook (a fictional company, so the chat model cannot know the answers): questions
 * worded without the handbook's own phrases reach the right section, and answers cite only passages they were
 * given. Models from Juno's model store: all-MiniLM-L6-v2, bge-reranker-base and the default chat model.
 */
@DisplayName("PrivateRag on the fixture handbook")
class PrivateRagTest {

	/** question, the section that answers it */
	static final String[][] QUESTIONS = {
			{ "How many days off do I get each year?", "leave.md#annual-leave" },
			{ "Can I stay at home with my newborn, and for how long?", "leave.md#parental-leave" },
			{ "Do I need a note from the doctor if I am ill for two days?", "leave.md#sick-days" },
			{ "How much can I spend on food per day when travelling for work?", "expenses.md#travel" },
			{ "Will the company pay for a new chair for working from home?", "expenses.md#equipment" },
			{ "What happens if I hand in a receipt two months late?", "expenses.md#submitting-claims" },
			{ "When does the duty week pass to the next person?", "oncall.md#rotation" },
			{ "How am I paid for being reachable at night for incidents?", "oncall.md#compensation" },
			{ "My computer was stolen, whom do I call?", "security.md#laptops" },
			{ "Where should I store my login secrets?", "security.md#passwords-and-keys" },
			{ "Why is the coffee maker out of order on Monday mornings?", "office.md#lunch-and-kitchen" },
			{ "Where can I leave my bicycle?", "office.md#parking-and-bikes" },
			{ "How much money do I have for training courses?", "learning.md#budget" },
			{ "Who helps me find my way when I start?", "learning.md#mentoring" } };

	/** questions that hinge on a code: the keyword path of the automatic mode joins for these */
	static final String[][] CODES = {
			{ "The VPN client says VPN-809, what is wrong?", "it.md#vpn-errors" },
			{ "The printer shows PRN_E42, what do I do?", "it.md#printer-codes" },
			{ "Why does the door show ACC-403 when I hold my badge to it?", "it.md#badge-access" } };

	static PrivateRag rag;

	@BeforeAll
	static void open() throws Exception {
		rag = PrivateRag.open(PrivateRag.DEFAULT_EMBEDDING, PrivateRag.DEFAULT_RERANKER, TestModel.path());
		rag.ingest(Path.of(PrivateRagTest.class.getResource("/handbook").toURI()));
	}

	@AfterAll
	static void close() {
		if (rag != null)
			rag.close();
	}

	@Test
	@DisplayName("retrieval: the answering section is in the fused top 5 for every question, first for >= 12 of 14")
	void retrieval() {
		assertThat(rag.size()).isEqualTo(17);
		int first = 0;
		List<String> misses = new ArrayList<>();
		for (String[] q : QUESTIONS) {
			List<String> ids = rag.rank(q[0]).stream().map(h -> h.passage().id()).toList();
			System.out.println("RANK " + q[1] + " <- " + ids + "  " + q[0]);
			if (!ids.contains(q[1]))
				misses.add(q[0]);
			if (ids.get(0).equals(q[1]))
				first++;
		}
		System.out.println("FIRST " + first + " of " + QUESTIONS.length);
		assertThat(misses).isEmpty();
		assertThat(first).isGreaterThanOrEqualTo(12);
	}

	@Test
	@DisplayName("codes: over the handbook plus an IT page, a question holding a code finds its section in the top 5"
			+ " always, first for >= 2 of 3")
	void codes() throws Exception {
		// its own corpus: the handbook bar above stays on the handbook alone
		try (PrivateRag codes = PrivateRag.open(PrivateRag.DEFAULT_EMBEDDING, PrivateRag.DEFAULT_RERANKER,
				TestModel.path())) {
			codes.ingest(Path.of(PrivateRagTest.class.getResource("/handbook").toURI()));
			codes.ingest(Path.of(PrivateRagTest.class.getResource("/handbook-codes").toURI()));
			assertThat(codes.size()).isEqualTo(20);
			int first = 0;
			List<String> misses = new ArrayList<>();
			for (String[] q : CODES) {
				List<String> ids = codes.rank(q[0]).stream().map((Hit h) -> h.passage().id()).toList();
				System.out.println("CODE " + q[1] + " <- " + ids + "  " + q[0]);
				if (!ids.contains(q[1]))
					misses.add(q[0]);
				if (ids.get(0).equals(q[1]))
					first++;
			}
			assertThat(misses).isEmpty();
			assertThat(first).isGreaterThanOrEqualTo(2);
		}
	}

	@Test
	@org.junit.jupiter.api.Timeout(value = 4, unit = java.util.concurrent.TimeUnit.MINUTES)
	@DisplayName("answers: citations (JSON) name only passages given; the answer has the fact where asserted")
	void answers() {
		String[][] facts = { { "How many days off do I get each year?", "27" },
				{ "How much can I spend on food per day when travelling for work?", "48" },
				{ "My computer was stolen, whom do I call?", "4410" } };
		for (String[] f : facts) {
			PrivateRag.Answer a = rag.answer(f[0]);
			System.out.println("ANSWER " + a.text() + "  " + a.citations() + "  " + f[0]);
			assertThat(a.citations()).isNotEmpty();
			assertThat(a.passages().stream().map(h -> h.passage().id()).toList()).containsAll(a.citations());
			assertThat(a.text()).contains(f[1]);
		}
	}
}
