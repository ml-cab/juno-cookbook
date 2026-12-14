package cab.ml.juno.cookbook.triage;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Reads the two plain-text inputs: labelled tickets ({@code queue<TAB>set<TAB>text}, {@code set} is {@code train}
 * or {@code held}) and a batch (one ticket per line). Blank lines and lines starting with {@code #} are skipped.
 */
public final class TicketFiles {

	/** A ticket with the queue it belongs to; {@code held} = kept out of training, for scoring. */
	public record Labelled(String queue, boolean held, String text) {
	}

	private TicketFiles() {
	}

	public static List<Labelled> labelled(Path file) throws IOException {
		List<Labelled> out = new ArrayList<>();
		for (String line : lines(file)) {
			String[] f = line.split("\t", 3);
			if (f.length != 3 || !(f[1].equals("train") || f[1].equals("held")))
				throw new IllegalArgumentException(file + ": expected queue<TAB>train|held<TAB>text, got: " + line);
			out.add(new Labelled(f[0].strip(), f[1].equals("held"), f[2].strip()));
		}
		return out;
	}

	public static List<String> batch(Path file) throws IOException {
		return lines(file).stream().map(String::strip).toList();
	}

	private static List<String> lines(Path file) throws IOException {
		return Files.readAllLines(file).stream().filter(l -> !l.isBlank() && !l.startsWith("#")).toList();
	}
}
