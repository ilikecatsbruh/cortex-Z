//! Shared interface for every game Cortex Z can interact with.
//!
//! Game adapters translate a game's native state into observations and
//! translate the agent's chosen action back into game-specific controls.
//! The learning core must not contain game-specific rules.

use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum ObservationValue {
    Number(f32),
    Text(String),
    Flag(bool),
    Numbers(Vec<f32>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub game: String,
    pub fields: Vec<(String, ObservationValue)>,
}

impl Observation {
    pub fn new(game: impl Into<String>) -> Self {
        Self { game: game.into(), fields: Vec::new() }
    }

    pub fn with(mut self, name: impl Into<String>, value: ObservationValue) -> Self {
        self.fields.push((name.into(), value));
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    /// A discrete action identified by the adapter.
    Discrete(String),
    /// A set of normalized controls, normally in the range -1.0..=1.0.
    Controls(Vec<(String, f32)>),
    /// A game-specific structured command (for example a UCI chess move).
    Command(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepResult {
    pub observation: Observation,
    pub reward: f32,
    pub terminal: bool,
}

#[derive(Debug)]
pub struct AdapterError(pub String);

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AdapterError {}

/// Implement this for chess, Minecraft, shooters, and future environments.
pub trait GameAdapter {
    fn id(&self) -> &'static str;
    fn observe(&mut self) -> Result<Observation, AdapterError>;
    fn act(&mut self, action: Action) -> Result<StepResult, AdapterError>;
}

/// Metadata for adapters that are planned but not yet implemented.
#[derive(Clone, Copy, Debug)]
pub struct AdapterDescriptor {
    pub id: &'static str,
    pub status: AdapterStatus,
    pub integration: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterStatus {
    Prototype,
    Planned,
}

pub const ADAPTERS: &[AdapterDescriptor] = &[
    AdapterDescriptor { id: "chess-uci", status: AdapterStatus::Prototype, integration: "UCI engine bridge" },
    AdapterDescriptor { id: "minecraft", status: AdapterStatus::Planned, integration: "external screen recognition + keyboard/mouse input" },
    AdapterDescriptor { id: "ultrakill", status: AdapterStatus::Planned, integration: "external screen recognition + keyboard/mouse input" },
    AdapterDescriptor { id: "fortnite", status: AdapterStatus::Planned, integration: "user-authorized accessibility workflows only; no anti-cheat bypass or competitive automation" },
];

/// A tiny smoke-test adapter used by --list-games and interface tests.
pub fn print_adapters() {
    println!("Cortex Z game adapters:");
    for adapter in ADAPTERS {
        let status = match adapter.status {
            AdapterStatus::Prototype => "prototype",
            AdapterStatus::Planned => "planned",
        };
        println!("  {:12} [{status}] — {}", adapter.id, adapter.integration);
    }
}
