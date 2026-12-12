# Cortex Z

A general-purpose learning agent written in Rust.

Cortex Z is being built around a reusable learning core. Environments provide observations, accept actions, and return rewards or training signals; the core should not contain hardcoded chess or video-game strategies.

## Current status

- [x] CPU neural-network foundation
- [x] Dense layers and sigmoid activation
- [x] Forward propagation
- [x] Backpropagation with mean-squared-error loss
- [x] Deterministic initialization without external crates
- [ ] Reinforcement-learning loop
- [ ] Environment interface
- [ ] Checkpoint save/load
- [ ] Chess adapter
- [ ] Video-game adapter

## Run

```sh
cargo run --release
```

The first executable trains a small network on XOR. This is a sanity check for learning, not the final agent.

## Design principle

The learning engine is shared, but each environment needs an adapter that translates its observations and actions into representations the agent can use. Chess and arbitrary video games do not naturally share the same action space.
