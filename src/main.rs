mod activation;
mod brain;
mod chat;
mod core_bank;
mod game;
mod controls;
mod layer;
mod network;
mod rl;
mod tensor;
mod v3;
mod v4;

use brain::Brain;
use core_bank::CoreBank;

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|arg| arg == "--v4-model-info") {
        let config = v4::ModelConfig::reference_150b();
        match config.parameter_count() {
            Ok(parameters) => {
                println!("Cortex Z V4 — reference dense Transformer");
                println!("Architecture: {} layers | hidden {} | FFN {} | {} query heads | {} KV heads",
                    config.num_layers, config.hidden_size, config.intermediate_size,
                    config.num_heads, config.num_kv_heads);
                println!("Vocabulary: {} | context: {}", config.vocab_size, config.max_seq_len);
                println!("Parameters: {parameters} ({:.3}B)", parameters as f64 / 1e9);
                println!("BF16 weights: {:.2} GB | 4-bit weights (ideal): {:.2} GB",
                    parameters as f64 * 2.0 / 1e9, parameters as f64 * 0.5 / 1e9);
                println!("Note: this is an architecture estimate, not a trained checkpoint.");
            }
            Err(error) => {
                eprintln!("Invalid V4 model configuration: {error}");
                std::process::exit(2);
            }
        }
        return;
    }

    if args.iter().any(|arg| arg == "--v4-cuda-smoke") {
        #[cfg(feature = "cuda")]
        {
            match v4::cuda::CudaBackend::new(0).and_then(|gpu| {
                println!("{}", gpu.device_summary()?);
                let result = gpu.swiglu(&[-2.0, -1.0, 0.0, 1.0, 2.0], &[1.0; 5])?;
                println!("SwiGLU CUDA output: {result:?}");
                Ok::<(), String>(())
            }) {
                Ok(()) => println!("CUDA backend smoke test passed."),
                Err(error) => {
                    eprintln!("CUDA smoke test failed: {error}");
                    std::process::exit(1);
                }
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            eprintln!("CUDA support is not enabled. Rebuild with: cargo run --release --features cuda -- --v4-cuda-smoke");
            std::process::exit(2);
        }
        return;
    }

    if let Some(index) = args.iter().position(|arg| arg == "--train-native") {
        let corpus = args.get(index + 1).map(String::as_str).unwrap_or("data/corpus.cztk");
        let checkpoint = args.get(index + 2).map(String::as_str).unwrap_or("data/cortex-v3.czlm");
        let mut config = v3::language::train::TrainConfig::default();
        config.epochs = args.get(index + 3).and_then(|v| v.parse().ok()).unwrap_or(1);
        config.embedding_dim = args.get(index + 4).and_then(|v| v.parse().ok()).unwrap_or(64);
        config.context_len = args.get(index + 5).and_then(|v| v.parse().ok()).unwrap_or(32);
        config.max_steps = args.get(index + 6).and_then(|v| v.parse().ok()).unwrap_or(0);
        if config.epochs == 0 || config.learning_rate <= 0.0 {
            eprintln!("epochs must be greater than zero");
            std::process::exit(2);
        }
        let result = (|| -> Result<(), String> {
            let mut model = v3::language::train::TinyLanguageModel::new(
                config.embedding_dim, config.context_len, config.seed)?;
            println!("Cortex Z V3 native training baseline");
            println!("Model: context-averaged embedding LM | vocab {} | dim {} | context {}",
                v3::language::tokenizer::VOCAB_SIZE, config.embedding_dim, config.context_len);
            let stats = model.train_corpus(corpus, &config)?;
            model.save(checkpoint)?;
            println!("Training complete: {} updates | {} tokens | mean loss {:.5}",
                stats.steps, stats.tokens_seen, stats.mean_loss);
            println!("Checkpoint saved: {}", checkpoint);
            println!("Note: this is a trainable baseline, not the planned Transformer/MoE model.");
            Ok(())
        })();
        if let Err(error) = result { eprintln!("Native training failed: {error}"); std::process::exit(1); }
        return;
    }

    if let Some(index) = args.iter().position(|arg| arg == "--generate-native") {
        let checkpoint = args.get(index + 1).map(String::as_str).unwrap_or("data/cortex-v3.czlm");
        let prompt = args.get(index + 2).map(String::as_str).unwrap_or("Hello");
        let count = args.get(index + 3).and_then(|v| v.parse().ok()).unwrap_or(80);
        match v3::language::train::TinyLanguageModel::load(checkpoint)
            .and_then(|model| model.generate(prompt, count)) {
            Ok(text) => println!("{text}"),
            Err(error) => { eprintln!("Native generation failed: {error}"); std::process::exit(1); }
        }
        return;
    }

    if let Some(index) = args.iter().position(|arg| arg == "--tokenize-corpus") {
        let input = args.get(index + 1).map(String::as_str).unwrap_or("data/training.jsonl");
        let output = args.get(index + 2).map(String::as_str).unwrap_or("data/corpus.cztk");
        match v3::language::corpus::encode_jsonl(input, output) {
            Ok(stats) => {
                println!("Cortex Z native tokenizer finished.");
                println!("Documents: {}", stats.documents);
                println!("Tokens: {}", stats.tokens);
                println!("Token corpus: {} ({} bytes)", output, stats.output_bytes);
                println!("Vocabulary: {} byte-level tokens", v3::language::tokenizer::VOCAB_SIZE);
            }
            Err(error) => {
                eprintln!("Tokenization failed: {error}");
                std::process::exit(1);
            }
        }
        return;
    }

    if let Some(index) = args.iter().position(|arg| arg == "--stream-stackoverflow") {
        let output = args.get(index + 1).map(String::as_str).unwrap_or("data/stackoverflow.jsonl");
        let max_mb = args.get(index + 2).and_then(|value| value.parse::<u64>().ok()).unwrap_or(1024);
        let max_questions = args.get(index + 3).and_then(|value| value.parse::<u64>().ok());
        if let Err(error) = v3::data::stack_overflow::stream_questions(output, max_mb, max_questions) {
            eprintln!("Stack Overflow stream failed: {error}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(index) = args.iter().position(|arg| arg == "--stream-wikipedia") {
        let output = args.get(index + 1).map(String::as_str).unwrap_or("data/wikipedia-en.jsonl");
        let max_mb = args.get(index + 2).and_then(|value| value.parse::<u64>().ok()).unwrap_or(1024);
        let max_articles = args.get(index + 3).and_then(|value| value.parse::<u64>().ok());
        if let Err(error) = v3::data::wikipedia::stream_random_articles(output, max_mb, max_articles) {
            eprintln!("Wikipedia stream failed: {error}");
            std::process::exit(1);
        }
        return;
    }

    if args.iter().any(|arg| arg == "--list-controls") {
        controls::print_profiles();
        return;
    }

    if let Some(index) = args.iter().position(|arg| arg == "--show-controls") {
        let game = args.get(index + 1).map(String::as_str).unwrap_or("");
        if let Err(error) = controls::print_profile(game) {
            eprintln!("{error}");
            std::process::exit(2);
        }
        return;
    }

    if args.iter().any(|arg| arg == "--list-games") {
        game::print_adapters();
        return;
    }

    if args.iter().any(|arg| arg == "--rl-demo") {
        run_rl_demo();
        return;
    }

    if args.iter().any(|arg| arg == "--brain-30m-demo") {
        run_parameter_demo("60-million-parameter SwiGLU", &[2, 4_000, 7_500, 1]);
        return;
    }

    if args.iter().any(|arg| arg == "--brain-50m-demo") {
        run_parameter_demo("100-million-parameter SwiGLU", &[2, 5_000, 10_000, 1]);
        return;
    }

    if args.iter().any(|arg| arg == "--brain-100m-demo") {
        run_parameter_demo("200-million-parameter SwiGLU", &[2, 10_000, 10_000, 1]);
        return;
    }

    if args.iter().any(|arg| arg == "--brain-500m-demo") {
        run_parameter_demo("500-million-parameter SwiGLU + AdamW", &[2, 15_811, 15_811, 1]);
        return;
    }

    if args.iter().any(|arg| arg == "--brain-1b-demo") {
        run_parameter_demo("1-billion-parameter SwiGLU + AdamW", &[2, 22_361, 22_361, 1]);
        return;
    }

    if args.iter().any(|arg| arg == "--big-brain-demo") {
        run_big_brain_demo();
        return;
    }

    if args.iter().any(|arg| arg == "--demo") {
        run_neural_demo();
        return;
    }

    if let Err(error) = chat::run() {
        eprintln!("Cortex Z failed: {error}");
        std::process::exit(1);
    }
}

fn run_parameter_demo(name: &str, architecture: &[usize]) {
    println!("Cortex Z — {name} neural core");
    println!("Building architecture {architecture:?}...");

    let brain = Brain::new(architecture, 0.001, 0xC0_27_E5);
    let parameters = brain.parameter_count();
    let output = brain.think(&[0.25, 0.75]);

    println!("Architecture: {:?}", brain.layer_sizes());
    println!("Trainable parameters: {parameters}");
    let weight_mib = parameters as f64 * 4.0 / (1024.0 * 1024.0);
    let adamw_mib = weight_mib * 3.0;
    println!("Weights: {:.2} MiB | AdamW moments: {:.2} MiB | total parameter+optimizer storage: {:.2} MiB",
        weight_mib, weight_mib * 2.0, adamw_mib);
    println!("Test inference output: {:?}", output);
    println!("Initialized capacity is not learned intelligence; train it on real experience.");
}

fn run_big_brain_demo() {
    run_parameter_demo("10-million-parameter SwiGLU", &[2, 2240, 2240, 1]);
}

fn run_rl_demo() {
    use rl::{Experience, QAgent};

    println!("Cortex Z — experience replay Q-learning demo");
    let mut agent = QAgent::new(&[2, 16, 2], 0.08, 0.8, 512, 16, 25, 1234)
        .expect("could not create Q-agent");

    let mut step = 0_u64;
    let mut last_loss = 0.0;
    for episode in 0..2_000 {
        let context = (episode % 2) as f32;
        let state = vec![context, 1.0 - context];
        let exploration = (1.0 - episode as f32 / 2_000.0).max(0.05);
        let explore_roll = ((step.wrapping_mul(1_103_515_245).wrapping_add(12_345) % 10_000) as f32) / 10_000.0;
        let action_roll = ((step.wrapping_mul(2_654_435_761).wrapping_add(97_531) % 10_000) as f32) / 10_000.0;
        let action = agent.act_with_random(&state, exploration, explore_roll, action_roll).unwrap();
        let reward = if action == context as usize { 1.0 } else { 0.0 };
        agent.remember(Experience {
            state,
            action,
            reward,
            next_state: vec![0.0, 0.0],
            terminal: true,
        }).unwrap();
        if let Some(loss) = agent.learn_from_replay().unwrap() { last_loss = loss; }
        step += 1;
        if episode % 500 == 0 {
            println!("episode {episode:4} | replay {} | loss {:.5} | epsilon {:.2}",
                agent.replay_len(), last_loss, exploration);
        }
    }

    for context in 0..2 {
        let state = vec![context as f32, 1.0 - context as f32];
        println!("context {context} -> Q-values {:?}", agent.q_values(&state).unwrap());
    }
    println!("Parameters: {} | replay experiences: {}", agent.parameter_count(), agent.replay_len());
}

fn run_neural_demo() {
    println!("Cortex Z — neural core demo");

    let original = Brain::new(&[2, 8, 1], 0.5, 42);
    let mut bank = CoreBank::new(original);
    bank.duplicate(0).expect("could not duplicate core");
    bank.duplicate(0).expect("could not duplicate core");
    println!("Core bank created: {} independent cores", bank.len());

    let mut brain = Brain::new(&[2, 8, 1], 0.5, 42);
    let before = brain.think(&[0.0, 1.0]);
    let old_parameters = brain.parameter_count();
    brain.expand_capacity(3200).expect("3200x total capacity expansion failed");
    let after = brain.think(&[0.0, 1.0]);

    println!("Expanded architecture: {:?}", brain.layer_sizes());
    println!("Parameters: {} -> {}", old_parameters, brain.parameter_count());
    println!("Output preservation error: {:.8}", (before[0] - after[0]).abs());

    let samples = [
        ([0.0, 0.0], [0.0]),
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0], [1.0]),
        ([1.0, 1.0], [0.0]),
    ];

    for epoch in 0..5_000 {
        for (input, target) in &samples {
            brain.learn(input, target);
        }
        if epoch % 1_000 == 0 {
            println!("epoch {epoch:5} | loss {:.6}", brain.average_loss(&samples));
        }
    }

    println!("\nXOR results:");
    for (input, expected) in &samples {
        let output = brain.think(input);
        println!("{:.0} XOR {:.0} -> {:.4} (expected {:.0})",
            input[0], input[1], output[0], expected[0]);
    }
}
