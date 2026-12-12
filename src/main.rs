mod activation;
mod brain;
mod layer;
mod network;
mod tensor;

use brain::Brain;

fn main() {
    println!("Cortex Z — learning core");
    println!("Training a tiny XOR task to verify backpropagation...");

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
