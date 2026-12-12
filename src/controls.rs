//! External desktop-control profiles.
//!
//! These are input descriptions only. They do not inject code into games,
//! inspect game memory, install mods, or send input automatically.

#[derive(Clone, Copy, Debug)]
pub struct Binding {
    pub action: &'static str,
    pub keyboard: &'static str,
    pub mouse: Option<&'static str>,
}

#[derive(Clone, Copy, Debug)]
pub struct ControlProfile {
    pub id: &'static str,
    pub edition: &'static str,
    pub bindings: &'static [Binding],
}

const MINECRAFT: &[Binding] = &[
    Binding { action: "move_forward", keyboard: "W", mouse: None },
    Binding { action: "move_left", keyboard: "A", mouse: None },
    Binding { action: "move_back", keyboard: "S", mouse: None },
    Binding { action: "move_right", keyboard: "D", mouse: None },
    Binding { action: "jump", keyboard: "Space", mouse: None },
    Binding { action: "sprint", keyboard: "Left Ctrl", mouse: None },
    Binding { action: "sneak", keyboard: "Left Shift", mouse: None },
    Binding { action: "attack_or_mine", keyboard: "Mouse 1", mouse: Some("left") },
    Binding { action: "use_or_place", keyboard: "Mouse 2", mouse: Some("right") },
    Binding { action: "inventory", keyboard: "E", mouse: None },
    Binding { action: "chat", keyboard: "T", mouse: None },
    Binding { action: "pause", keyboard: "Esc", mouse: None },
];

const ULTRAKILL: &[Binding] = &[
    Binding { action: "move_forward", keyboard: "W", mouse: None },
    Binding { action: "move_left", keyboard: "A", mouse: None },
    Binding { action: "move_back", keyboard: "S", mouse: None },
    Binding { action: "move_right", keyboard: "D", mouse: None },
    Binding { action: "jump", keyboard: "Space", mouse: None },
    Binding { action: "dash", keyboard: "Left Shift", mouse: None },
    Binding { action: "slide_or_slam", keyboard: "Left Ctrl", mouse: None },
    Binding { action: "primary_fire", keyboard: "Mouse 1", mouse: Some("left") },
    Binding { action: "secondary_fire", keyboard: "Mouse 2", mouse: Some("right") },
    Binding { action: "next_variation", keyboard: "E", mouse: None },
    Binding { action: "weapon_wheel", keyboard: "Q (hold)", mouse: None },
    Binding { action: "punch", keyboard: "F", mouse: None },
    Binding { action: "change_fist", keyboard: "G", mouse: None },
    Binding { action: "whiplash", keyboard: "R", mouse: None },
    Binding { action: "pause", keyboard: "Esc", mouse: None },
];

const FORTNITE: &[Binding] = &[
    Binding { action: "move_forward", keyboard: "W", mouse: None },
    Binding { action: "move_left", keyboard: "A", mouse: None },
    Binding { action: "move_back", keyboard: "S", mouse: None },
    Binding { action: "move_right", keyboard: "D", mouse: None },
    Binding { action: "jump", keyboard: "Space", mouse: None },
    Binding { action: "sprint", keyboard: "Left Shift", mouse: None },
    Binding { action: "crouch_or_slide", keyboard: "Left Ctrl / C", mouse: None },
    Binding { action: "fire", keyboard: "Mouse 1", mouse: Some("left") },
    Binding { action: "aim", keyboard: "Mouse 2", mouse: Some("right") },
    Binding { action: "reload", keyboard: "R", mouse: None },
    Binding { action: "interact", keyboard: "E", mouse: None },
    Binding { action: "map", keyboard: "M", mouse: None },
    Binding { action: "inventory", keyboard: "Tab", mouse: None },
    Binding { action: "pause", keyboard: "Esc", mouse: None },
];


const ROBLOX: &[Binding] = &[
    Binding { action: "move_forward", keyboard: "W / Up", mouse: None },
    Binding { action: "move_left", keyboard: "A", mouse: None },
    Binding { action: "move_back", keyboard: "S / Down", mouse: None },
    Binding { action: "move_right", keyboard: "D", mouse: None },
    Binding { action: "jump", keyboard: "Space", mouse: None },
    Binding { action: "camera_look", keyboard: "Hold Mouse 2 + move", mouse: Some("right-drag") },
    Binding { action: "camera_zoom", keyboard: "Mouse wheel / I / O", mouse: None },
    Binding { action: "mouse_lock", keyboard: "Left Shift (if enabled)", mouse: None },
    Binding { action: "chat", keyboard: "/", mouse: None },
    Binding { action: "player_list", keyboard: "Tab", mouse: None },
    Binding { action: "backpack", keyboard: "` (backquote)", mouse: None },
    Binding { action: "equip_tool", keyboard: "0-9", mouse: None },
    Binding { action: "use_tool", keyboard: "Mouse 1", mouse: Some("left") },
    Binding { action: "drop_tool", keyboard: "Backspace", mouse: None },
    Binding { action: "pause", keyboard: "Esc", mouse: None },
];

pub const PROFILES: &[ControlProfile] = &[
    ControlProfile { id: "roblox-pc", edition: "Roblox experiences · PC keyboard/mouse defaults", bindings: ROBLOX },
    ControlProfile { id: "minecraft-java", edition: "Minecraft Java Edition · keyboard/mouse", bindings: MINECRAFT },
    ControlProfile { id: "ultrakill", edition: "ULTRAKILL · keyboard/mouse", bindings: ULTRAKILL },
    ControlProfile { id: "fortnite-pc", edition: "Fortnite PC · keyboard/mouse (reference defaults)", bindings: FORTNITE },
];

pub fn print_profiles() {
    println!("Cortex Z external control profiles:");
    for profile in PROFILES {
        println!("  {} — {}", profile.id, profile.edition);
    }
    println!("Use --show-controls <profile> to inspect its bindings.");
    println!("Profiles describe controls; they do not activate automation.");
}

pub fn find_profile(id: &str) -> Option<&'static ControlProfile> {
    PROFILES.iter().find(|profile| profile.id == id)
}

pub fn find_binding(profile_id: &str, action: &str) -> Option<&'static Binding> {
    find_profile(profile_id)?.bindings.iter().find(|binding| binding.action == action)
}

pub fn print_profile(id: &str) -> Result<(), String> {
    let profile = find_profile(id)
        .ok_or_else(|| format!("Unknown profile '{id}'. Use --list-controls."))?;

    println!("{} ({})", profile.id, profile.edition);
    for binding in profile.bindings {
        println!("  {:20} {}", binding.action, binding.keyboard);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_game_profiles_have_movement_and_pause() {
        for profile in PROFILES {
            for action in ["move_forward", "move_left", "move_back", "move_right", "jump", "pause"] {
                assert!(
                    profile.bindings.iter().any(|binding| binding.action == action),
                    "{} is missing {}",
                    profile.id,
                    action
                );
            }
        }
    }

    #[test]
    fn reference_bindings_match_supplied_defaults() {
        assert_eq!(find_binding("roblox-pc", "jump").unwrap().keyboard, "Space");
        assert_eq!(find_binding("roblox-pc", "camera_look").unwrap().keyboard, "Hold Mouse 2 + move");
        assert_eq!(find_binding("roblox-pc", "pause").unwrap().keyboard, "Esc");
        assert_eq!(find_binding("minecraft-java", "jump").unwrap().keyboard, "Space");
        assert_eq!(find_binding("minecraft-java", "sneak").unwrap().keyboard, "Left Shift");
        assert_eq!(find_binding("ultrakill", "dash").unwrap().keyboard, "Left Shift");
        assert_eq!(find_binding("ultrakill", "whiplash").unwrap().keyboard, "R");
        assert_eq!(find_binding("fortnite-pc", "reload").unwrap().keyboard, "R");
        assert_eq!(find_binding("fortnite-pc", "map").unwrap().keyboard, "M");
    }
}
