package cab.ml.juno.cookbook.rag;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import cab.ml.juno.sampler.GbnfGrammar;

@DisplayName("Rank fusion and the answer grammar")
class FusionAndGrammarTest {

	static PrivateRag.Hit hit(String id) {
		return new PrivateRag.Hit(new Chunk(id, "f", id), 0);
	}

	@Test
	@DisplayName("fusion: a passage second by embedding and buried by a saturated reranker still makes the top 5")
	void fusionKeepsAStrongEmbeddingMatch() {
		List<PrivateRag.Hit> emb = List.of(hit("a"), hit("claims"), hit("b"), hit("c"), hit("d"), hit("e"), hit("f"));
		List<PrivateRag.Hit> rr = List.of(hit("b"), hit("f"), hit("c"), hit("e"), hit("d"), hit("a"), hit("claims"));
		assertThat(PrivateRag.fuse(emb, rr, 5)).extracting(h -> h.chunk().id()).contains("claims");
		assertThat(PrivateRag.fuse(emb, rr, 7)).hasSize(7);
		// agreeing orders fuse to the same order
		assertThat(PrivateRag.fuse(emb, emb, 3)).extracting(h -> h.chunk().id()).containsExactly("a", "claims", "b");
	}

	@Test
	@DisplayName("grammar: parses with real passage ids (dots, hashes, dashes)")
	void grammarParses() {
		String g = PrivateRag.citationGrammar(List.of(hit("leave.md#annual-leave"), hit("expenses.md#travel")));
		assertThat(g).contains("\"\\\"leave.md#annual-leave\\\"\"");
		GbnfGrammar.parse(g);
	}
}
