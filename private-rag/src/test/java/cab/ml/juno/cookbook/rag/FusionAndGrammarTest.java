package cab.ml.juno.cookbook.rag;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.retrieval.Fusion;
import cab.ml.juno.retrieval.Hit;
import cab.ml.juno.retrieval.Passage;
import cab.ml.juno.sampler.GbnfGrammar;

@DisplayName("Rank fusion and the answer grammar")
class FusionAndGrammarTest {

	static Hit hit(String id) {
		return new Hit(new Passage(id, "f", id), 0);
	}

	@Test
	@DisplayName("fusion: a passage second by embedding and buried by a saturated reranker still makes the top 5")
	void fusionKeepsAStrongEmbeddingMatch() {
		List<Hit> emb = List.of(hit("a"), hit("claims"), hit("b"), hit("c"), hit("d"), hit("e"), hit("f"));
		List<Hit> rr = List.of(hit("b"), hit("f"), hit("c"), hit("e"), hit("d"), hit("a"), hit("claims"));
		int k = PrivateRag.FUSION_K;
		assertThat(Fusion.rrf(k, List.of(emb, rr), 5)).extracting(h -> h.passage().id()).contains("claims");
		assertThat(Fusion.rrf(k, List.of(emb, rr), 7)).hasSize(7);
		// agreeing orders fuse to the same order
		assertThat(Fusion.rrf(k, List.of(emb, emb), 3)).extracting(h -> h.passage().id()).containsExactly("a", "claims",
				"b");
	}

	@Test
	@DisplayName("grammar: parses with real passage ids (dots, hashes, dashes)")
	void grammarParses() {
		String g = PrivateRag.citationGrammar(List.of(hit("leave.md#annual-leave"), hit("expenses.md#travel")));
		assertThat(g).contains("\"\\\"leave.md#annual-leave\\\"\"");
		GbnfGrammar.parse(g);
	}
}
