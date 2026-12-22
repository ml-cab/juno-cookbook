package cab.ml.juno.cookbook.rag;

import java.nio.file.Path;

/**
 * {@code PrivateRagMain <folder> <chat-model.gguf> "<question>"}: ingests the folder, answers the question, prints
 * the answer, its citations and the passages it was given, and the Java heap in use with all three models loaded.
 */
public final class PrivateRagMain {

	private PrivateRagMain() {
	}

	public static void main(String[] args) throws Exception {
		if (args.length < 3) {
			System.err.println("usage: PrivateRagMain <folder> <chat-model.gguf> \"<question>\"");
			System.exit(2);
		}
		try (PrivateRag rag = PrivateRag.open(PrivateRag.DEFAULT_EMBEDDING, PrivateRag.DEFAULT_RERANKER,
				Path.of(args[1]))) {
			long t0 = System.nanoTime();
			rag.ingest(Path.of(args[0]));
			System.out.printf("Ingested %d passages in %d ms%n", rag.size(), (System.nanoTime() - t0) / 1_000_000);
			PrivateRag.Answer a = rag.answer(args[2]);
			System.out.println("Answer:    " + a.text());
			System.out.println("Citations: " + a.citations());
			for (cab.ml.juno.retrieval.Hit h : a.passages())
				System.out.printf("  %7.3f  %s%n", h.score(), h.passage().id());
			Runtime rt = Runtime.getRuntime();
			System.gc();
			System.out.printf("Java heap in use: %d MiB%n", (rt.totalMemory() - rt.freeMemory()) >> 20);
		}
	}
}
