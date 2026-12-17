package cab.ml.juno.cookbook.router;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/** Routes chat requests to the Juno process serving the nearest LoRA adapter; see {@link RouterController}. */
@SpringBootApplication
public class AdapterRouterApplication {

	public static void main(String[] args) {
		SpringApplication.run(AdapterRouterApplication.class, args);
	}
}
