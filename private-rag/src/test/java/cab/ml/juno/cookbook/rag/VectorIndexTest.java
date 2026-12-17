package cab.ml.juno.cookbook.rag;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("VectorIndex: cosine search over the vectors of one embedding model")
class VectorIndexTest {

	@Test
	@DisplayName("nearest first; a vector of another model or length is refused")
	void search() {
		VectorIndex ix = new VectorIndex("enc");
		ix.add(new Chunk("a#1", "a", "x"), new float[] { 1, 0 });
		ix.add(new Chunk("b#1", "b", "y"), new float[] { 0, 1 });
		ix.add(new Chunk("c#1", "c", "z"), new float[] { 0.8f, 0.6f });
		assertThat(ix.search("enc", new float[] { 1, 0 }, 2)).extracting(h -> h.chunk().id()).containsExactly("a#1", "c#1");
		assertThatThrownBy(() -> ix.search("other", new float[] { 1, 0 }, 2)).hasMessageContaining("enc")
				.hasMessageContaining("other");
		assertThatThrownBy(() -> ix.add(new Chunk("d#1", "d", "w"), new float[] { 1, 0, 0 }))
				.hasMessageContaining("3");
		assertThat(ix.size()).isEqualTo(3);
	}
}
