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


const TERRARIA: &[Binding] = &[
    Binding { action: "move_left", keyboard: "A", mouse: None },
    Binding { action: "move_right", keyboard: "D", mouse: None },
    Binding { action: "jump_or_fly", keyboard: "Space", mouse: None },
    Binding { action: "drop_through_platforms", keyboard: "S", mouse: None },
    Binding { action: "grapple", keyboard: "E", mouse: None },
    Binding { action: "quick_mount", keyboard: "R", mouse: None },
    Binding { action: "use_attack_mine_build", keyboard: "Mouse 1", mouse: Some("left") },
    Binding { action: "interact", keyboard: "Mouse 2", mouse: Some("right") },
    Binding { action: "smart_cursor", keyboard: "Left Ctrl", mouse: None },
    Binding { action: "select_hotbar_slot", keyboard: "1-0", mouse: None },
    Binding { action: "cycle_hotbar", keyboard: "Scroll wheel", mouse: None },
    Binding { action: "throw_item", keyboard: "T", mouse: None },
    Binding { action: "quick_heal", keyboard: "H", mouse: None },
    Binding { action: "quick_mana", keyboard: "J", mouse: None },
    Binding { action: "quick_buff", keyboard: "B", mouse: None },
    Binding { action: "inventory", keyboard: "Esc", mouse: None },
    Binding { action: "toggle_map", keyboard: "Tab", mouse: None },
    Binding { action: "fullscreen_map", keyboard: "M", mouse: None },
    Binding { action: "zoom_in", keyboard: "+", mouse: None },
    Binding { action: "zoom_out", keyboard: "-", mouse: None },
    Binding { action: "camera_mode", keyboard: "F1", mouse: None },
    Binding { action: "toggle_hud", keyboard: "F11", mouse: None },
    Binding { action: "multiplayer_chat", keyboard: "Enter", mouse: None },
];

const CS2: &[Binding] = &[
    Binding { action: "move_forward", keyboard: "W", mouse: None },
    Binding { action: "move_left", keyboard: "A", mouse: None },
    Binding { action: "move_back", keyboard: "S", mouse: None },
    Binding { action: "move_right", keyboard: "D", mouse: None },
    Binding { action: "jump", keyboard: "Space", mouse: None },
    Binding { action: "crouch", keyboard: "Left Ctrl", mouse: None },
    Binding { action: "walk_silently", keyboard: "Left Shift", mouse: None },
    Binding { action: "fire", keyboard: "Mouse 1", mouse: Some("left") },
    Binding { action: "secondary_fire", keyboard: "Mouse 2", mouse: Some("right") },
    Binding { action: "reload", keyboard: "R", mouse: None },
    Binding { action: "primary_weapon", keyboard: "1", mouse: None },
    Binding { action: "secondary_weapon", keyboard: "2", mouse: None },
    Binding { action: "melee_weapon", keyboard: "3", mouse: None },
    Binding { action: "cycle_grenades", keyboard: "4", mouse: None },
    Binding { action: "bomb_c4", keyboard: "5", mouse: None },
    Binding { action: "last_used_weapon", keyboard: "Q", mouse: None },
    Binding { action: "drop_weapon", keyboard: "G", mouse: None },
    Binding { action: "inspect_weapon", keyboard: "F", mouse: None },
    Binding { action: "use_defuse_open", keyboard: "E", mouse: None },
    Binding { action: "buy_menu", keyboard: "B", mouse: None },
    Binding { action: "autobuy", keyboard: "F3", mouse: None },
    Binding { action: "rebuy", keyboard: "F4", mouse: None },
    Binding { action: "team_chat", keyboard: "U", mouse: None },
    Binding { action: "all_chat", keyboard: "Y", mouse: None },
    Binding { action: "push_to_talk", keyboard: "K", mouse: None },
    Binding { action: "ping", keyboard: "Middle Click", mouse: Some("middle") },
    Binding { action: "radio_menu", keyboard: "Z / X / C", mouse: None },
    Binding { action: "scoreboard", keyboard: "Tab", mouse: None },
    Binding { action: "pause", keyboard: "Esc", mouse: None },
    Binding { action: "console", keyboard: "` (tilde; if enabled)", mouse: None },
];

pub const PROFILES: &[ControlProfile] = &[
    ControlProfile { id: "roblox-pc", edition: "Roblox experiences · PC keyboard/mouse defaults", bindings: ROBLOX },
    ControlProfile { id: "minecraft-java", edition: "Minecraft Java Edition · keyboard/mouse", bindings: MINECRAFT },
    ControlProfile { id: "ultrakill", edition: "ULTRAKILL · keyboard/mouse", bindings: ULTRAKILL },
    ControlProfile { id: "fortnite-pc", edition: "Fortnite PC · keyboard/mouse (reference defaults)", bindings: FORTNITE },
    ControlProfile { id: "terraria-pc", edition: "Terraria · PC keyboard/mouse defaults", bindings: TERRARIA },
    ControlProfile { id: "cs2-pc", edition: "Counter-Strike 2 · PC keyboard/mouse defaults", bindings: CS2 },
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
    fn all_game_profiles_have_valid_movement_and_menu_controls() {
        for profile in PROFILES {
            let required: &[&str] = if profile.id == "terraria-pc" {
                // Terraria is a 2D platformer; it has left/right movement and
                // Escape opens inventory rather than a conventional pause menu.
                &["move_left", "move_right", "jump_or_fly", "inventory"]
            } else {
                &["move_forward", "move_left", "move_back", "move_right", "jump", "pause"]
            };
            for action in required {
                assert!(
                    profile.bindings.iter().any(|binding| binding.action == *action),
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
        assert_eq!(find_binding("terraria-pc", "grapple").unwrap().keyboard, "E");
        assert_eq!(find_binding("terraria-pc", "quick_heal").unwrap().keyboard, "H");
        assert_eq!(find_binding("terraria-pc", "fullscreen_map").unwrap().keyboard, "M");
        assert_eq!(find_binding("cs2-pc", "reload").unwrap().keyboard, "R");
        assert_eq!(find_binding("cs2-pc", "walk_silently").unwrap().keyboard, "Left Shift");
        assert_eq!(find_binding("cs2-pc", "scoreboard").unwrap().keyboard, "Tab");
    }
}
