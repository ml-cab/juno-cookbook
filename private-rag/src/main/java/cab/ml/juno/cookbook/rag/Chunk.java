package cab.ml.juno.cookbook.rag;

/**
 * A retrievable passage: its id (cited in answers), the file it came from, and its text.
 *
 * @param id     {@code file#section-slug} for a Markdown section, {@code file#n} for the n-th paragraph
 * @param source the file name
 */
public record Chunk(String id, String source, String text) {
}
