package cab.ml.juno.cookbook.models;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;

/** Indented on write; unknown fields ignored on read, so a file another tool extended stays readable. */
final class Json {

	static final ObjectMapper MAPPER = new ObjectMapper().enable(SerializationFeature.INDENT_OUTPUT)
			.disable(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES);

	private Json() {
	}

	/** Writes through a temporary file and a move, so an interrupted write never leaves a truncated file. */
	static void write(Path file, Object value) throws IOException {
		Path tmp = file.resolveSibling(file.getFileName() + ".tmp");
		MAPPER.writeValue(tmp.toFile(), value);
		Files.move(tmp, file, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
	}
}
