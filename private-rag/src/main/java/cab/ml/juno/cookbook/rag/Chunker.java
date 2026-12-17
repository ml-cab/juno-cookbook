package cab.ml.juno.cookbook.rag;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

/**
 * Splits a document into passages. Markdown with {@code ##} sections: one passage per section, its heading kept
 * at the front of the text, id {@code file#slug}. Anything else: one passage per paragraph (blank-line separated),
 * id {@code file#n}. A passage longer than {@link #MAX_WORDS} words is split into parts {@code -2}, {@code -3},
 * ..., so every passage fits the embedding model and the reranker.
 */
public final class Chunker {

	static final int MAX_WORDS = 200;

	private Chunker() {
	}

	public static List<Chunk> chunks(String fileName, String content) {
		String text = content.replace("\r\n", "\n");
		List<Chunk> out = new ArrayList<>();
		if (fileName.toLowerCase(Locale.ROOT).endsWith(".md") && text.contains("\n## ") || text.startsWith("## ")) {
			for (String section : ("\n" + text).split("\n## ")) {
				if (section.isBlank() || !section.contains("\n") && section.startsWith("# "))
					continue;
				int nl = section.indexOf('\n');
				String heading = (nl < 0 ? section : section.substring(0, nl)).strip();
				if (heading.startsWith("# ") || heading.isEmpty())
					continue;
				String body = nl < 0 ? "" : oneLine(section.substring(nl + 1));
				addParts(out, fileName, fileName + "#" + slug(heading), heading + ". " + body);
			}
		} else {
			int n = 0;
			for (String para : text.split("\n\\s*\n"))
				if (!para.isBlank())
					addParts(out, fileName, fileName + "#" + (++n), oneLine(para));
		}
		return out;
	}

	private static void addParts(List<Chunk> out, String source, String id, String text) {
		String[] words = text.strip().split("\\s+");
		if (words.length <= MAX_WORDS) {
			out.add(new Chunk(id, source, text.strip()));
			return;
		}
		for (int i = 0, part = 1; i < words.length; i += MAX_WORDS, part++)
			out.add(new Chunk(part == 1 ? id : id + "-" + part, source,
					String.join(" ", Arrays.copyOfRange(words, i, Math.min(words.length, i + MAX_WORDS)))));
	}

	private static String oneLine(String s) {
		return s.strip().replaceAll("\\s*\n\\s*", " ");
	}

	static String slug(String heading) {
		return heading.toLowerCase(Locale.ROOT).replaceAll("[^a-z0-9]+", "-").replaceAll("^-|-$", "");
	}
}
