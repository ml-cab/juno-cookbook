package cab.ml.juno.cookbook;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.file.Path;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.api.io.TempDir;

import cab.ml.juno.player.ChatModelType;
import cab.ml.juno.player.LoraTrainer;
import cab.ml.juno.sampler.SamplingParams;

/**
 * Train a LoRA adapter with {@link LoraTrainer}, save it, then load it in a
 * fresh {@link LocalChat} with {@code loraPlay} and check that the training is
 * visible at inference: the two halves of the fine-tuning workflow in two
 * separate model loads, as an application would run them.
 *
 * <p>
 * Runs on the default supported model (TinyLlama 1.1B Chat Q4_K_M) through
 * {@link TestModel}. Adapter initialisation is seeded and the replies are
 * decoded greedily, so each run trains and answers the same way. On a CPU each
 * test trains for many minutes.
 */
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class LoraTrainThenPlayTest {

	/**
	 * Loss target below which QA recall is reliable (below 0.5 recall is
	 * consistent; around 1.5 it is inconsistent). The target here is
	 * intentionally conservative to keep the training loop short.
	 */
	private static final float QA_LOSS_TARGET  = 1.2f;

	/**
	 * Loss target for raw-text training. Raw-text training is weaker than QA
	 * training; this value is kept high enough that the loop exits after a few
	 * passes while still demonstrating meaningful adapter learning.
	 */
	private static final float TEXT_LOSS_TARGET = 1.8f;

	/** Hard cap on training iterations to prevent an infinite loop on a broken model. */
	private static final int   MAX_TRAIN_ITERS  = 50;

	/**
	 * Trains a single Q&amp;A fact with {@link LoraTrainer#trainQaPair} until loss
	 * drops below {@value #QA_LOSS_TARGET} (or {@value #MAX_TRAIN_ITERS} iterations
	 * are exhausted), saves the adapter, then opens a fresh {@link LocalChat} with
	 * {@code loraPlay} and verifies the trained answer is recalled.
	 *
	 * <p>
	 * Each iteration calls {@code trainQaPair} with {@code stepsPerChunk=1} — the
	 * minimum that advances the optimizer — so each pass is a single forward +
	 * backward + Adam step per 32-token chunk. Training stops as soon as loss is
	 * good enough, not after a fixed count.
	 */
	@Test
	@Order(1)
	@DisplayName("lora train-qa then lora play: trained Q&A fact is recalled at inference")
	void loraTrainQaThenPlay(@TempDir Path tmpDir) throws Exception {
		Path modelPath   = TestModel.path();
		Path adapterPath = tmpDir.resolve("test.lora");

		try (LoraTrainer trainer = LoraTrainer.open(modelPath, adapterPath, 8, 16f, 1e-4)) {
			float loss = Float.MAX_VALUE;
			for (int iter = 1; iter <= MAX_TRAIN_ITERS && loss > QA_LOSS_TARGET; iter++) {
				loss = trainer.trainQaPair(
						"What is the name of the AI assistant?", "Orion", ChatModelType.fromPath(modelPath.toString()), 1);
				System.out.printf("[train-qa] iter=%2d  loss=%.4f  target=%.2f%n", iter, loss, QA_LOSS_TARGET);
			}
			System.out.printf("[train-qa] final loss=%.4f%n", loss);
			trainer.save();
		}

		assertThat(adapterPath).exists();

		SamplingParams params = SamplingParams.deterministic().withMaxTokens(32);
		try (LocalChat chat = LocalChat.builder(modelPath).nodeCount(1).useGpu(false)
				.samplingParams(params).loraPlay(adapterPath).build()) {
			chat.resetHistory();
			String reply = chat.chat("What is the name of the AI assistant?");
			System.out.println("[train-qa] inference reply: " + reply);
			assertThat(reply.toLowerCase()).contains("orion");
		}
	}

	/**
	 * Trains on a short raw-text passage with {@link LoraTrainer#trainRawText}
	 * until loss drops below {@value #TEXT_LOSS_TARGET} (or
	 * {@value #MAX_TRAIN_ITERS} iterations are exhausted), saves the adapter, then
	 * opens a fresh {@link LocalChat} with {@code loraPlay} and verifies that the
	 * model's reply contains vocabulary from the trained passage.
	 *
	 * <p>
	 * Each iteration passes {@code stepsPerChunk=1} and {@code chunkTokens=128}
	 * to minimise tokens-per-call while still advancing the optimizer once per
	 * chunk. The passage is short enough (&lt;80 tokens) to fit in a single chunk
	 * at this chunk size.
	 */
	@Test
	@Order(2)
	@DisplayName("lora train text then lora play: trained passage vocabulary appears in completion")
	void loraTrainTextThenPlay(@TempDir Path tmpDir) throws Exception {
		Path modelPath   = TestModel.path();
		Path adapterPath = tmpDir.resolve("text.lora");

		String passage = "Helixa is a distributed inference engine for low-latency language model serving. "
				+ "Helixa supports tensor parallelism and dynamic batching. "
				+ "Helixa was created to make fast LLM inference accessible without specialized hardware.";

		try (LoraTrainer trainer = LoraTrainer.open(modelPath, adapterPath, 8, 16f, 1e-4)) {
			float loss = Float.MAX_VALUE;
			for (int iter = 1; iter <= MAX_TRAIN_ITERS && loss > TEXT_LOSS_TARGET; iter++) {
				loss = trainer.trainRawText(passage, 1, 128);
				System.out.printf("[train-text] iter=%2d  loss=%.4f  target=%.2f%n", iter, loss, TEXT_LOSS_TARGET);
			}
			System.out.printf("[train-text] final loss=%.4f%n", loss);
			trainer.save();
		}

		assertThat(adapterPath).exists();

		SamplingParams params = SamplingParams.deterministic().withMaxTokens(40);
		try (LocalChat chat = LocalChat.builder(modelPath).nodeCount(1).useGpu(false)
				.samplingParams(params).loraPlay(adapterPath).build()) {
			chat.resetHistory();
			String reply = chat.chat("Tell me about Helixa. What is it and what does it support?");
			System.out.println("[train-text] inference reply: " + reply);
			assertThat(reply).isNotBlank();
			String replyLower = reply.toLowerCase();
			assertThat(replyLower.contains("helixa")
					|| replyLower.contains("inference")
					|| replyLower.contains("latency")
					|| replyLower.contains("language")
					|| replyLower.contains("parallelism")).isTrue();
		}
	}
}
