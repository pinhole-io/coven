use super::*;

type TestResult = std::result::Result<(), Box<dyn std::error::Error>>;

#[test]
fn bot_id_validates_charset_length_and_rejects_reserved_names() -> TestResult {
    assert_eq!(BotId::new("a")?.as_str(), "a");
    let max_id = "a234567890-234567890-23456789012";
    assert_eq!(max_id.len(), 32);
    assert_eq!(BotId::new(max_id)?.as_str(), max_id);

    for reserved in ["owner", "chief", "mine"] {
        assert_eq!(
            BotId::new(reserved),
            Err(BotIdError::Reserved {
                name: reserved.to_owned()
            })
        );
        assert!(serde_json::from_str::<BotId>(&format!("\"{reserved}\"")).is_err());
    }

    assert_eq!(BotId::new(""), Err(BotIdError::Empty));
    assert_eq!(
        BotId::new("x".repeat(33)),
        Err(BotIdError::TooLong { len: 33 })
    );
    assert_eq!(
        BotId::new("Upper"),
        Err(BotIdError::InvalidChar { ch: 'U' })
    );
    assert_eq!(
        BotId::new("snake_case"),
        Err(BotIdError::InvalidChar { ch: '_' })
    );
    Ok(())
}

#[test]
fn vm_mode_defaults_match_2026_12_images_and_memory_sizing() -> TestResult {
    assert_eq!(VmMode::Coding.default_image(), "debian-coding:2026.12");
    assert_eq!(VmMode::Coding.default_memory_mib(), 2048);

    assert_eq!(
        VmMode::Browser.default_image(),
        "debian-xfce-chromium:2026.12"
    );
    assert_eq!(VmMode::Browser.default_memory_mib(), 2048);

    assert_eq!(VmMode::Hybrid.default_image(), "debian-workstation:2026.12");
    assert_eq!(VmMode::Hybrid.default_memory_mib(), 4096);

    let bad_coding_profile =
        BotSpec::new(BotId::new("coder-1")?, "Coder", VmMode::Coding).with_profile_id("prof-1");
    assert!(bad_coding_profile.validate().is_err());
    Ok(())
}
