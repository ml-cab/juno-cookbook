package cab.ml.juno.cookbook.rag;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("Chunker: Markdown sections and text paragraphs become cited chunks")
class ChunkerTest {

	@Test
	@DisplayName("a Markdown file: one chunk per ## section, id file#slug, the section heading kept in the text")
	void markdownSections() {
		List<Chunk> c = Chunker.chunks("leave.md", """
				# Leave

				## Annual leave
				Every employee receives 27 days.

				## Sick days, short and long
				Up to three days need no certificate.
				""");
		assertThat(c).extracting(Chunk::id).containsExactly("leave.md#annual-leave", "leave.md#sick-days-short-and-long");
		assertThat(c.get(0).text()).isEqualTo("Annual leave. Every employee receives 27 days.");
	}

	@Test
	@DisplayName("a text file, or Markdown without ## sections: one chunk per paragraph, id file#n")
	void paragraphs() {
		List<Chunk> c = Chunker.chunks("notes.txt", "First paragraph\nstill first.\n\nSecond one.\n");
		assertThat(c).extracting(Chunk::id).containsExactly("notes.txt#1", "notes.txt#2");
		assertThat(c.get(0).text()).isEqualTo("First paragraph still first.");
	}

	@Test
	@DisplayName("a section longer than the word limit is split into numbered parts")
	void longSection() {
		String body = "word ".repeat(Chunker.MAX_WORDS * 2 + 10).strip();
		List<Chunk> c = Chunker.chunks("a.md", "## Big\n" + body + "\n");
		assertThat(c).extracting(Chunk::id).containsExactly("a.md#big", "a.md#big-2", "a.md#big-3");
		assertThat(c).allMatch(x -> x.text().split(" ").length <= Chunker.MAX_WORDS + 1);
	}
}
