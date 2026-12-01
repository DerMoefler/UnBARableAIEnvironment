from src.environment.startscript_builder import (
    StartScriptBuilder,
    StartScriptConfig,
)


def test_ai_startscript_includes_unit_names_from_both_teams() -> None:
    config = StartScriptConfig(
        own_units=(("armpw", 2), ("armham", 1)),
        enemy_units=(("corak", 2), ("corthud", 1)),
        self_play=True,
    )

    script = StartScriptBuilder(config).build()

    expected_option = (
        'unbarable_unit_def_names = "armham|armpw|corak|corthud";'
    )
    assert script.count(expected_option) == 2
