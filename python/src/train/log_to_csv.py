#!/usr/bin/env python3

import argparse
import ast
import csv
import re
from datetime import datetime
from pathlib import Path
from typing import Any


# Entfernt den Log-Präfix:
#
# 2026-12-01 14:10:01,551 - INFO - ... - main - Nachricht
LOG_PREFIX_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} "
    r"\d{2}:\d{2}:\d{2},\d{3})"
    r"\s+-\s+.*?\s+-\s+(?P<message>.*)$"
)


# Akzeptiert unter anderem:
#
# 12
# -12
# 12.5
# -0.003
# 5e-5
# -1.2E+03
FLOAT_PATTERN = (
    r"[-+]?"
    r"(?:"
    r"\d+(?:\.\d*)?"
    r"|"
    r"\.\d+"
    r")"
    r"(?:[eE][-+]?\d+)?"
)


BASE_CSV_COLUMNS = [
    # Allgemeine Trainingsinformationen
    "run_name",
    "device",
    "config_path",
    "run_directory",
    "environment_count",
    "unit_def_ids",
    "obs_dim",
    "target_feature_dim",
    "max_enemy_slots",
    "actions",
    "share_obs_dim",

    # Rollout- und PPO-Konfiguration
    "rollout_capacity",
    "episodes_per_update",
    "ppo_epoch",
    "mini_batches",
    "actor_learning_rate",
    "critic_learning_rate",

    # Episodendaten
    "episode",
    "total_episodes",
    "start_timestamp",
    "end_timestamp",
    "duration_seconds",
    "average_reward_per_turn",
    "total_episode_reward",
    "player_turns",
    "outcome",
    "terminated",
    "truncated",

    # Team-0-Daten
    "team_episode_reward",
    "won",
    "lost",
    "final_ally_alive",
    "final_enemy_alive",
    "enemy_damage_done",
    "own_damage_taken",
]


PPO_CSV_COLUMNS = [
    "ppo_update_performed",
    "ppo_update_episodes",
    "ppo_update_buffers",
    "ppo_update_ending_episode",

    "value_loss",
    "policy_loss",
    "entropy",
    "action_entropy",
    "target_entropy",
    "target_entropy_attack",
    "attack_fraction",
    "actor_grad",
    "critic_grad",
    "ratio",
]


VALIDATION_CSV_COLUMNS = [
    "episode_complete",
    "status_consistent",
    "validation_warning",
    "episode_gap_before",
]


def parse_bool(value: str) -> bool | str:
    """Wandelt True/False in Python-Bool-Werte um."""
    normalized = value.strip().lower()

    if normalized == "true":
        return True

    if normalized == "false":
        return False

    return value


def parse_float(value: str) -> float | None:
    """Parst einen Float, ohne bei ungültigen Werten abzubrechen."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def extract_message(line: str) -> tuple[str | None, str | None]:
    """
    Gibt Timestamp und eigentliche Lognachricht zurück.

    Nicht zum Standardformat passende Zeilen, etwa mehrzeilige
    Dictionary-Ausgaben, werden ignoriert.
    """
    match = LOG_PREFIX_RE.match(line.rstrip())

    if not match:
        return None, None

    return (
        match.group("timestamp"),
        match.group("message").strip(),
    )


def parse_timestamp(timestamp: str) -> datetime:
    return datetime.strptime(
        timestamp,
        "%Y-%m-%d %H:%M:%S,%f",
    )


def calculate_duration(
    start_timestamp: str | None,
    end_timestamp: str | None,
) -> float | str:
    if not start_timestamp or not end_timestamp:
        return ""

    try:
        start = parse_timestamp(start_timestamp)
        end = parse_timestamp(end_timestamp)

        return round(
            (end - start).total_seconds(),
            3,
        )
    except ValueError:
        return ""


def parse_key_value_fields(message: str) -> dict[str, str]:
    """
    Extrahiert key=value-Paare aus einer Lognachricht.

    Beispiel:

    PPO: value_loss=1.2 policy_loss=-0.1 ratio=1.001
    """
    return {
        match.group(1): match.group(2)
        for match in re.finditer(
            r"([A-Za-z_][A-Za-z0-9_]*)=(\S+)",
            message,
        )
    }


def validate_episode(episode: dict[str, Any]) -> None:
    """
    Ergänzt Validierungsinformationen.

    Die Originalwerte werden nicht verändert. Inkonsistenzen werden
    stattdessen in validation_warning dokumentiert.
    """
    warnings: list[str] = []

    episode_complete = bool(
        episode.get("completed")
        and episode.get("end_timestamp")
    )

    episode["episode_complete"] = episode_complete

    won = episode.get("won")
    lost = episode.get("lost")
    outcome = episode.get("outcome")

    status_consistent = True

    if won is True and lost is True:
        status_consistent = False
        warnings.append("won_and_lost_are_both_true")

    if won is False and lost is False:
        if outcome in {"won", "lost"}:
            status_consistent = False
            warnings.append(
                "terminal_outcome_without_team_result"
            )

    if outcome == "won" and won is False:
        status_consistent = False
        warnings.append(
            "outcome_won_but_won_flag_false"
        )

    if outcome == "lost" and lost is False:
        status_consistent = False
        warnings.append(
            "outcome_lost_but_lost_flag_false"
        )

    final_ally_alive = episode.get(
        "final_ally_alive"
    )
    final_enemy_alive = episode.get(
        "final_enemy_alive"
    )

    if (
        outcome == "won"
        and isinstance(final_enemy_alive, int)
        and final_enemy_alive > 0
    ):
        status_consistent = False
        warnings.append(
            "won_with_enemies_alive"
        )

    if (
        outcome == "lost"
        and isinstance(final_ally_alive, int)
        and final_ally_alive > 0
    ):
        # Das kann je nach Spielregel legitim sein, etwa durch
        # Objectives oder Timeouts. Deshalb nur als Hinweis.
        warnings.append(
            "lost_with_allies_alive"
        )

    if (
        final_ally_alive == 0
        and final_enemy_alive == 0
    ):
        warnings.append(
            "both_teams_eliminated"
        )

    episode["status_consistent"] = (
        status_consistent
    )
    episode["validation_warning"] = "|".join(
        warnings
    )


def finalize_episode(
    episodes: list[dict[str, Any]],
    episode: dict[str, Any] | None,
    *,
    include_incomplete: bool,
) -> bool:
    """
    Validiert und speichert eine Episode.

    Rückgabe:
        True, wenn die Episode gespeichert wurde.
    """
    if episode is None:
        return False

    validate_episode(episode)

    if (
        not include_incomplete
        and not episode.get("episode_complete")
    ):
        return False

    episodes.append(episode)
    return True


def parse_log(
    log_path: Path,
    *,
    include_incomplete: bool = False,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, int],
]:
    metadata: dict[str, Any] = {}
    episodes: list[dict[str, Any]] = []

    diagnostics = {
        "incomplete_episodes_discarded": 0,
        "episode_gaps": 0,
        "inconsistent_episodes": 0,
    }

    current_episode: dict[str, Any] | None = None
    previous_episode_number: int | None = None

    with log_path.open(
        "r",
        encoding="utf-8",
        errors="replace",
    ) as log_file:
        for raw_line in log_file:
            timestamp, message = extract_message(
                raw_line
            )

            if message is None:
                continue

            # -----------------------------------------------------
            # Metadaten am Anfang der Logdatei
            # -----------------------------------------------------

            match = re.search(
                r"Using device:\s*(.+)$",
                message,
            )

            if match:
                metadata["device"] = (
                    match.group(1).strip()
                )
                continue

            match = re.search(
                r"run_name=(.+)$",
                message,
            )

            if match:
                metadata["run_name"] = (
                    match.group(1).strip()
                )
                continue

            match = re.search(
                r"config_path=(.+)$",
                message,
            )

            if match:
                metadata["config_path"] = (
                    match.group(1).strip()
                )
                continue

            match = re.search(
                r"run_directory=(.+)$",
                message,
            )

            if match:
                metadata["run_directory"] = (
                    match.group(1).strip()
                )
                continue

            match = re.search(
                r"EnvironmentPool created with "
                r"(\d+) environment\(s\)",
                message,
            )

            if match:
                metadata["environment_count"] = int(
                    match.group(1)
                )
                continue

            match = re.search(
                r"Auto-discovered unit_def_ids"
                r".*?:\s*(\(.+\))$",
                message,
            )

            if match:
                metadata["unit_def_ids"] = (
                    match.group(1)
                )
                continue

            match = re.search(
                r"Created observation adapter:.*?"
                r"obs_dim=(\d+)\s+"
                r"target_feature_dim=(\d+)\s+"
                r"max_enemy_slots=(\d+)",
                message,
            )

            if match:
                metadata["obs_dim"] = int(
                    match.group(1)
                )
                metadata[
                    "target_feature_dim"
                ] = int(match.group(2))
                metadata["max_enemy_slots"] = int(
                    match.group(3)
                )
                continue

            match = re.search(
                r"Created policy runner:\s*"
                r"obs_dim=(\d+)\s+"
                r"actions=(\d+)",
                message,
            )

            if match:
                metadata["obs_dim"] = int(
                    match.group(1)
                )
                metadata["actions"] = int(
                    match.group(2)
                )
                continue

            match = re.search(
                r"Critic input:\s*"
                r"share_obs_dim=(\d+)",
                message,
            )

            if match:
                metadata["share_obs_dim"] = int(
                    match.group(1)
                )
                continue

            # Alte Logmeldung:
            #
            # Created RolloutBuffer: team_id=0 capacity=6000
            match = re.search(
                r"Created RolloutBuffer:.*?"
                r"capacity=(\d+)",
                message,
            )

            if match:
                metadata["rollout_capacity"] = int(
                    match.group(1)
                )
                continue

            # Neue Logmeldung:
            #
            # Configured episode rollout buffers:
            # capacity=1000 episodes_per_update=8
            match = re.search(
                r"Configured episode rollout buffers:"
                r".*?capacity=(\d+)"
                r".*?episodes_per_update=(\d+)",
                message,
            )

            if match:
                metadata["rollout_capacity"] = int(
                    match.group(1)
                )
                metadata["episodes_per_update"] = int(
                    match.group(2)
                )
                continue

            match = re.search(
                r"PPO rollout configuration:"
                r".*?episodes_per_update=(\d+)",
                message,
            )

            if match:
                metadata["episodes_per_update"] = int(
                    match.group(1)
                )
                continue

            # Unterstützt beispielsweise:
            #
            # PPO configuration:
            # episodes_per_update=8 ppo_epoch=5
            # mini_batches=8
            if message.startswith(
                "PPO configuration:"
            ):
                values = parse_key_value_fields(
                    message
                )

                if "episodes_per_update" in values:
                    metadata[
                        "episodes_per_update"
                    ] = int(
                        values[
                            "episodes_per_update"
                        ]
                    )

                if "ppo_epoch" in values:
                    metadata["ppo_epoch"] = int(
                        values["ppo_epoch"]
                    )

                if "mini_batches" in values:
                    metadata["mini_batches"] = int(
                        values["mini_batches"]
                    )

                continue

            match = re.search(
                rf"Learning rate:\s*"
                rf"actor=({FLOAT_PATTERN}),?\s+"
                rf"critic=({FLOAT_PATTERN})",
                message,
            )

            if match:
                metadata[
                    "actor_learning_rate"
                ] = float(match.group(1))
                metadata[
                    "critic_learning_rate"
                ] = float(match.group(2))
                continue

            # -----------------------------------------------------
            # Beginn einer Episode
            # -----------------------------------------------------

            match = re.search(
                r"Starting episode\s+"
                r"(\d+)\s+of\s+(\d+)",
                message,
            )

            if match:
                new_episode_number = int(
                    match.group(1)
                )

                if current_episode is not None:
                    stored = finalize_episode(
                        episodes,
                        current_episode,
                        include_incomplete=(
                            include_incomplete
                        ),
                    )

                    if not stored:
                        diagnostics[
                            "incomplete_episodes_discarded"
                        ] += 1

                    if (
                        not current_episode.get(
                            "status_consistent",
                            True,
                        )
                    ):
                        diagnostics[
                            "inconsistent_episodes"
                        ] += 1

                episode_gap_before = 0

                if previous_episode_number is not None:
                    expected_episode = (
                        previous_episode_number + 1
                    )

                    if (
                        new_episode_number
                        > expected_episode
                    ):
                        episode_gap_before = (
                            new_episode_number
                            - expected_episode
                        )
                        diagnostics[
                            "episode_gaps"
                        ] += episode_gap_before

                current_episode = {
                    "episode": new_episode_number,
                    "total_episodes": int(
                        match.group(2)
                    ),
                    "start_timestamp": timestamp,
                    "episode_gap_before": (
                        episode_gap_before
                    ),
                    "completed": False,
                    "ppo_update_performed": False,
                }

                previous_episode_number = (
                    new_episode_number
                )
                continue

            if current_episode is None:
                continue

            # -----------------------------------------------------
            # Episodendaten
            # -----------------------------------------------------

            match = re.search(
                r"Episode\s+(\d+)\s+of\s+"
                r"(\d+)\s+completed",
                message,
            )

            if match:
                completed_episode_number = int(
                    match.group(1)
                )

                if (
                    completed_episode_number
                    != current_episode["episode"]
                ):
                    warning = (
                        "completed_episode_number_mismatch"
                    )

                    existing_warning = (
                        current_episode.get(
                            "validation_warning",
                            "",
                        )
                    )

                    current_episode[
                        "validation_warning"
                    ] = "|".join(
                        value
                        for value in [
                            existing_warning,
                            warning,
                        ]
                        if value
                    )

                current_episode["completed"] = True
                current_episode[
                    "end_timestamp"
                ] = timestamp
                current_episode[
                    "duration_seconds"
                ] = calculate_duration(
                    current_episode.get(
                        "start_timestamp"
                    ),
                    timestamp,
                )
                continue

            match = re.search(
                rf"Average Reward per Turn:\s*"
                rf"({FLOAT_PATTERN})",
                message,
            )

            if match:
                current_episode[
                    "average_reward_per_turn"
                ] = float(match.group(1))
                continue

            match = re.search(
                rf"Total Episode Reward:\s*"
                rf"({FLOAT_PATTERN})",
                message,
            )

            if match:
                current_episode[
                    "total_episode_reward"
                ] = float(match.group(1))
                continue

            match = re.search(
                r"Player Turns:\s*(\d+)",
                message,
            )

            if match:
                current_episode["player_turns"] = int(
                    match.group(1)
                )
                continue

            match = re.search(
                r"Episode end:\s*"
                r"outcome=(\S+)\s+"
                r"terminated=(True|False)\s+"
                r"truncated=(True|False)",
                message,
            )

            if match:
                current_episode["outcome"] = (
                    match.group(1)
                )
                current_episode[
                    "terminated"
                ] = parse_bool(match.group(2))
                current_episode[
                    "truncated"
                ] = parse_bool(match.group(3))
                continue

            match = re.search(
                rf"Team 0 Episode Reward:\s*"
                rf"({FLOAT_PATTERN})",
                message,
            )

            if match:
                current_episode[
                    "team_episode_reward"
                ] = float(match.group(1))
                continue

            match = re.search(
                r"Team 0 Won:\s*(True|False)",
                message,
            )

            if match:
                current_episode["won"] = parse_bool(
                    match.group(1)
                )
                continue

            match = re.search(
                r"Team 0 Lost:\s*(True|False)",
                message,
            )

            if match:
                current_episode["lost"] = parse_bool(
                    match.group(1)
                )
                continue

            match = re.search(
                r"Team 0 Final Ally Alive:\s*(\d+)",
                message,
            )

            if match:
                current_episode[
                    "final_ally_alive"
                ] = int(match.group(1))
                continue

            match = re.search(
                r"Team 0 Final Enemy Alive:\s*(\d+)",
                message,
            )

            if match:
                current_episode[
                    "final_enemy_alive"
                ] = int(match.group(1))
                continue

            match = re.search(
                rf"Team 0 Enemy Damage Done:\s*"
                rf"({FLOAT_PATTERN})",
                message,
            )

            if match:
                current_episode[
                    "enemy_damage_done"
                ] = float(match.group(1))
                continue

            match = re.search(
                rf"Team 0 Own Damage Taken:\s*"
                rf"({FLOAT_PATTERN})",
                message,
            )

            if match:
                current_episode[
                    "own_damage_taken"
                ] = float(match.group(1))
                continue

            match = re.search(
                r"Team 0 Action Counts:\s*"
                r"(\[.*?\])",
                message,
            )

            if match:
                try:
                    action_counts = ast.literal_eval(
                        match.group(1)
                    )

                    if not isinstance(
                        action_counts,
                        (list, tuple),
                    ):
                        raise ValueError(
                            "Action Counts is not a list"
                        )

                    current_episode[
                        "observed_action_count"
                    ] = len(action_counts)

                    for index, count in enumerate(
                        action_counts
                    ):
                        current_episode[
                            f"action_{index}_count"
                        ] = int(count)

                    configured_action_count = (
                        metadata.get("actions")
                    )

                    if (
                        configured_action_count
                        is not None
                        and len(action_counts)
                        != configured_action_count
                    ):
                        current_episode[
                            "action_count_warning"
                        ] = (
                            "expected_"
                            f"{configured_action_count}"
                            "_actions_but_found_"
                            f"{len(action_counts)}"
                        )

                except (
                    ValueError,
                    SyntaxError,
                    TypeError,
                ):
                    current_episode[
                        "action_count_warning"
                    ] = (
                        "could_not_parse_action_counts"
                    )

                continue

            # -----------------------------------------------------
            # PPO-Update-Metadaten
            # -----------------------------------------------------

            match = re.search(
                r"Completed PPO update:\s*"
                r"episodes=(\d+)\s+"
                r"buffers=(\d+)\s+"
                r"ending_episode=(\d+)",
                message,
            )

            if match:
                current_episode[
                    "ppo_update_performed"
                ] = True
                current_episode[
                    "ppo_update_episodes"
                ] = int(match.group(1))
                current_episode[
                    "ppo_update_buffers"
                ] = int(match.group(2))
                current_episode[
                    "ppo_update_ending_episode"
                ] = int(match.group(3))
                continue

            # Die aktuelle PPO-Zeile enthält mehr Felder als früher:
            #
            # PPO: value_loss=...
            # policy_loss=...
            # entropy=...
            # action_entropy=...
            # target_entropy=...
            # target_entropy_attack=...
            # attack_fraction=...
            # actor_grad=...
            # critic_grad=...
            # ratio=...
            if message.startswith("PPO:"):
                values = parse_key_value_fields(
                    message
                )

                ppo_field_mapping = {
                    "value_loss": "value_loss",
                    "policy_loss": "policy_loss",
                    "entropy": "entropy",
                    "action_entropy": (
                        "action_entropy"
                    ),
                    "target_entropy": (
                        "target_entropy"
                    ),
                    "target_entropy_attack": (
                        "target_entropy_attack"
                    ),
                    "attack_fraction": (
                        "attack_fraction"
                    ),
                    "actor_grad": "actor_grad",
                    "critic_grad": "critic_grad",
                    "ratio": "ratio",
                }

                parsed_any_ppo_value = False

                for log_name, csv_name in (
                    ppo_field_mapping.items()
                ):
                    if log_name not in values:
                        continue

                    parsed_value = parse_float(
                        values[log_name]
                    )

                    if parsed_value is None:
                        continue

                    current_episode[csv_name] = (
                        parsed_value
                    )
                    parsed_any_ppo_value = True

                if parsed_any_ppo_value:
                    current_episode[
                        "ppo_update_performed"
                    ] = True

                continue

    # Letzte Episode behandeln.
    if current_episode is not None:
        stored = finalize_episode(
            episodes,
            current_episode,
            include_incomplete=include_incomplete,
        )

        if not stored:
            diagnostics[
                "incomplete_episodes_discarded"
            ] += 1

        if (
            not current_episode.get(
                "status_consistent",
                True,
            )
        ):
            diagnostics[
                "inconsistent_episodes"
            ] += 1

    return metadata, episodes, diagnostics


def determine_action_count(
    metadata: dict[str, Any],
    episodes: list[dict[str, Any]],
) -> int:
    """
    Bestimmt die Anzahl der Action-Spalten.

    Priorität:
    1. actions aus der Policy-Runner-Logmeldung
    2. höchste tatsächlich gefundene Action-ID
    """
    configured_action_count = metadata.get(
        "actions"
    )

    if isinstance(configured_action_count, int):
        return configured_action_count

    maximum_action_index = -1

    for episode in episodes:
        for key in episode:
            match = re.fullmatch(
                r"action_(\d+)_count",
                key,
            )

            if match:
                maximum_action_index = max(
                    maximum_action_index,
                    int(match.group(1)),
                )

    return maximum_action_index + 1


def build_csv_columns(
    action_count: int,
) -> list[str]:
    action_columns = [
        f"action_{index}_count"
        for index in range(action_count)
    ]

    return [
        *BASE_CSV_COLUMNS,
        *action_columns,
        "observed_action_count",
        "action_count_warning",
        *PPO_CSV_COLUMNS,
        *VALIDATION_CSV_COLUMNS,
    ]


def write_csv(
    output_path: Path,
    metadata: dict[str, Any],
    episodes: list[dict[str, Any]],
) -> None:
    action_count = determine_action_count(
        metadata,
        episodes,
    )

    csv_columns = build_csv_columns(
        action_count
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=csv_columns,
            delimiter=";",
            extrasaction="ignore",
        )

        writer.writeheader()

        for episode in episodes:
            row: dict[str, Any] = {}

            row.update(metadata)
            row.update(episode)

            # Nicht gesetzte Action-Counts bleiben leer.
            # Sie werden nicht automatisch als 0 interpretiert,
            # da eine fehlende Logmeldung etwas anderes als
            # "Action wurde nie gewählt" bedeutet.
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Konvertiert ein BAR-PPO-Trainingslog "
            "in eine CSV-Datei."
        )
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Pfad zur Trainings-Logdatei",
    )

    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        help=(
            "Ausgabe-CSV; Standard: "
            "gleicher Name mit .csv"
        ),
    )

    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help=(
            "Nimmt auch angefangene, aber nicht mit "
            "'Episode ... completed' abgeschlossene "
            "Episoden in die CSV auf."
        ),
    )

    args = parser.parse_args()

    input_path: Path = args.input

    if not input_path.exists():
        raise SystemExit(
            f"Fehler: Datei nicht gefunden: "
            f"{input_path}"
        )

    if not input_path.is_file():
        raise SystemExit(
            f"Fehler: Kein gültiger Dateipfad: "
            f"{input_path}"
        )

    output_path: Path = (
        args.output
        if args.output is not None
        else input_path.with_suffix(".csv")
    )

    metadata, episodes, diagnostics = parse_log(
        input_path,
        include_incomplete=args.include_incomplete,
    )

    write_csv(
        output_path,
        metadata,
        episodes,
    )

    inconsistent_count = sum(
        1
        for episode in episodes
        if episode.get("status_consistent")
        is False
    )

    ppo_update_count = sum(
        1
        for episode in episodes
        if episode.get(
            "ppo_update_performed"
        )
        is True
    )

    print(f"Logdatei:       {input_path}")
    print(f"CSV-Datei:      {output_path}")
    print(f"Episoden:       {len(episodes)}")
    print(
        "Run-Name:       "
        f"{metadata.get('run_name', 'nicht gefunden')}"
    )
    print(
        "Beobachtungen:  "
        f"{metadata.get('obs_dim', 'nicht gefunden')}"
    )
    print(
        "Aktionen:       "
        f"{metadata.get('actions', 'nicht gefunden')}"
    )
    print(
        "PPO-Updates:    "
        f"{ppo_update_count}"
    )
    print(
        "Inkonsistent:   "
        f"{inconsistent_count}"
    )
    print(
        "Verworfen:      "
        f"{diagnostics['incomplete_episodes_discarded']} "
        "unvollständige Episoden"
    )
    print(
        "Fehlende IDs:   "
        f"{diagnostics['episode_gaps']} Episoden"
    )


if __name__ == "__main__":
    main()