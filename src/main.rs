mod activation;
mod brain;
mod chat;
mod core_bank;
mod game;
mod controls;
mod layer;
mod network;
mod tensor;

use brain::Brain;
use core_bank::CoreBank;

fn main() {
    let args: Vec<String> = std::env::args().collect();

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

    if args.iter().any(|arg| arg == "--demo") {
        run_neural_demo();
        return;
    }

    if let Err(error) = chat::run() {
        eprintln!("Cortex Z failed: {error}");
        std::process::exit(1);
    }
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
    brain.expand_capacity(1600).expect("1600x total capacity expansion failed");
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

    for epoch in 0..10_000 {
        for (input, target) in &samples {
            brain.learn(input, target);
        }
        if epoch % 2_000 == 0 {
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
