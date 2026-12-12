mod activation;
mod brain;
mod core_bank;
mod layer;
mod network;
mod tensor;

use brain::Brain;
use core_bank::CoreBank;

fn main() {
    println!("Cortex Z — learning core");
    println!("Training a tiny XOR task to verify backpropagation...");

    // Build one core, then duplicate its full learned capacity in memory.
    let original = Brain::new(&[2, 8, 1], 0.5, 42);
    let mut bank = CoreBank::new(original);
    bank.duplicate(0).expect("could not duplicate core");
    bank.duplicate(0).expect("could not duplicate core");
    println!("Core bank created: {} independent cores", bank.len());

    let mut brain = Brain::new(&[2, 8, 1], 0.5, 42);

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

    println!("\nResults:");
    for (input, expected) in &samples {
        let output = brain.think(input);
        println!(
            "{:.0} XOR {:.0} -> {:.4} (expected {:.0})",
            input[0], input[1], output[0], expected[0]
        );
    }
}
