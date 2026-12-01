#!/usr/bin/env python3

import argparse
import ast
import csv
import re
from pathlib import Path


# Entfernt den Log-Präfix:
# 2026-12-01 14:10:01,551 - INFO - ... - main -
LOG_PREFIX_RE = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2} "
    r"\d{2}:\d{2}:\d{2},\d{3})"
    r"\s+-\s+.*?\s+-\s+(?P<message>.*)$"
)


CSV_COLUMNS = [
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
    "rollout_capacity",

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

    # Action Counts
    "action_0_count",
    "action_1_count",
    "action_2_count",
    "action_3_count",
    "action_4_count",

    # PPO-Daten
    "value_loss",
    "policy_loss",
    "entropy",
    "actor_grad",
    "critic_grad",
    "ratio",
]


def parse_bool(value: str):
    """Wandelt True/False in Python-Bool-Werte um."""
    value = value.strip().lower()

    if value == "true":
        return True
    if value == "false":
        return False

    return value


def extract_message(line: str):
    """
    Gibt Timestamp und eigentliche Lognachricht zurück.
    Mehrzeilige Einträge wie Python-Dictionaries werden ignoriert.
    """
    match = LOG_PREFIX_RE.match(line.rstrip())

    if not match:
        return None, None

    return match.group("timestamp"), match.group("message").strip()


def timestamp_to_seconds(timestamp: str):
    """Wird nur intern zur Berechnung der Episodendauer verwendet."""
    from datetime import datetime

    dt = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S,%f")
    return dt


def calculate_duration(start_timestamp, end_timestamp):
    if not start_timestamp or not end_timestamp:
        return ""

    try:
        start = timestamp_to_seconds(start_timestamp)
        end = timestamp_to_seconds(end_timestamp)
        return round((end - start).total_seconds(), 3)
    except ValueError:
        return ""


def parse_log(log_path: Path):
    metadata = {}
    episodes = []

    current_episode = None

    with log_path.open("r", encoding="utf-8", errors="replace") as log_file:
        for raw_line in log_file:
            timestamp, message = extract_message(raw_line)

            if message is None:
                continue

            # ---------------------------------------------------------
            # Metadaten am Anfang der Logdatei
            # ---------------------------------------------------------

            match = re.search(r"Using device:\s*(.+)$", message)
            if match:
                metadata["device"] = match.group(1).strip()
                continue

            match = re.search(r"run_name=(.+)$", message)
            if match:
                metadata["run_name"] = match.group(1).strip()
                continue

            match = re.search(r"config_path=(.+)$", message)
            if match:
                metadata["config_path"] = match.group(1).strip()
                continue

            match = re.search(r"run_directory=(.+)$", message)
            if match:
                metadata["run_directory"] = match.group(1).strip()
                continue

            match = re.search(
                r"EnvironmentPool created with (\d+) environment\(s\)",
                message,
            )
            if match:
                metadata["environment_count"] = int(match.group(1))
                continue

            match = re.search(
                r"Auto-discovered unit_def_ids.*?:\s*(\(.+\))$",
                message,
            )
            if match:
                metadata["unit_def_ids"] = match.group(1)
                continue

            match = re.search(
                r"Created observation adapter:.*?"
                r"obs_dim=(\d+)\s+"
                r"target_feature_dim=(\d+)\s+"
                r"max_enemy_slots=(\d+)",
                message,
            )
            if match:
                metadata["obs_dim"] = int(match.group(1))
                metadata["target_feature_dim"] = int(match.group(2))
                metadata["max_enemy_slots"] = int(match.group(3))
                continue

            match = re.search(
                r"Created policy runner:\s*"
                r"obs_dim=(\d+)\s+actions=(\d+)",
                message,
            )
            if match:
                # obs_dim darf hier denselben Wert erneut bekommen.
                metadata["obs_dim"] = int(match.group(1))
                metadata["actions"] = int(match.group(2))
                continue

            match = re.search(r"Critic input:\s*share_obs_dim=(\d+)", message)
            if match:
                metadata["share_obs_dim"] = int(match.group(1))
                continue

            match = re.search(
                r"Created RolloutBuffer:.*?capacity=(\d+)",
                message,
            )
            if match:
                metadata["rollout_capacity"] = int(match.group(1))
                continue

            # ---------------------------------------------------------
            # Beginn einer Episode
            # ---------------------------------------------------------

            match = re.search(
                r"Starting episode\s+(\d+)\s+of\s+(\d+)",
                message,
            )
            if match:
                # Falls eine vorherige Episode unvollständig war,
                # wird sie trotzdem gespeichert.
                if current_episode is not None:
                    episodes.append(current_episode)

                current_episode = {
                    "episode": int(match.group(1)),
                    "total_episodes": int(match.group(2)),
                    "start_timestamp": timestamp,
                }
                continue

            # Episodendaten nur erfassen, wenn eine Episode aktiv ist.
            if current_episode is None:
                continue

            match = re.search(
                r"Episode\s+(\d+)\s+of\s+(\d+)\s+completed",
                message,
            )
            if match:
                current_episode["end_timestamp"] = timestamp
                current_episode["duration_seconds"] = calculate_duration(
                    current_episode.get("start_timestamp"),
                    timestamp,
                )
                continue

            match = re.search(
                r"Average Reward per Turn:\s*"
                r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                message,
            )
            if match:
                current_episode["average_reward_per_turn"] = float(
                    match.group(1)
                )
                continue

            match = re.search(
                r"Total Episode Reward:\s*"
                r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                message,
            )
            if match:
                current_episode["total_episode_reward"] = float(
                    match.group(1)
                )
                continue

            match = re.search(r"Player Turns:\s*(\d+)", message)
            if match:
                current_episode["player_turns"] = int(match.group(1))
                continue

            match = re.search(
                r"Episode end:\s*"
                r"outcome=(\S+)\s+"
                r"terminated=(True|False)\s+"
                r"truncated=(True|False)",
                message,
            )
            if match:
                current_episode["outcome"] = match.group(1)
                current_episode["terminated"] = parse_bool(match.group(2))
                current_episode["truncated"] = parse_bool(match.group(3))
                continue

            match = re.search(
                r"Team 0 Episode Reward:\s*"
                r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                message,
            )
            if match:
                current_episode["team_episode_reward"] = float(
                    match.group(1)
                )
                continue

            match = re.search(r"Team 0 Won:\s*(True|False)", message)
            if match:
                current_episode["won"] = parse_bool(match.group(1))
                continue

            match = re.search(r"Team 0 Lost:\s*(True|False)", message)
            if match:
                current_episode["lost"] = parse_bool(match.group(1))
                continue

            match = re.search(
                r"Team 0 Final Ally Alive:\s*(\d+)",
                message,
            )
            if match:
                current_episode["final_ally_alive"] = int(match.group(1))
                continue

            match = re.search(
                r"Team 0 Final Enemy Alive:\s*(\d+)",
                message,
            )
            if match:
                current_episode["final_enemy_alive"] = int(match.group(1))
                continue

            match = re.search(
                r"Team 0 Enemy Damage Done:\s*"
                r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                message,
            )
            if match:
                current_episode["enemy_damage_done"] = float(
                    match.group(1)
                )
                continue

            match = re.search(
                r"Team 0 Own Damage Taken:\s*"
                r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)",
                message,
            )
            if match:
                current_episode["own_damage_taken"] = float(
                    match.group(1)
                )
                continue

            match = re.search(
                r"Team 0 Action Counts:\s*(\[.*?\])",
                message,
            )
            if match:
                try:
                    action_counts = ast.literal_eval(match.group(1))

                    for index, count in enumerate(action_counts):
                        current_episode[f"action_{index}_count"] = count
                except (ValueError, SyntaxError):
                    pass

                continue

            # ---------------------------------------------------------
            # PPO-Werte markieren das Ende des Episodenblockss
            # ---------------------------------------------------------

            match = re.search(
                r"PPO:\s*"
                r"value_loss=(\S+)\s+"
                r"policy_loss=(\S+)\s+"
                r"entropy=(\S+)\s+"
                r"actor_grad=(\S+)\s+"
                r"critic_grad=(\S+)\s+"
                r"ratio=(\S+)",
                message,
            )
            if match:
                try:
                    current_episode["value_loss"] = float(match.group(1))
                    current_episode["policy_loss"] = float(match.group(2))
                    current_episode["entropy"] = float(match.group(3))
                    current_episode["actor_grad"] = float(match.group(4))
                    current_episode["critic_grad"] = float(match.group(5))
                    current_episode["ratio"] = float(match.group(6))
                except ValueError:
                    pass

                # Episode ist vollständig und kann gespeichert werden.
                episodes.append(current_episode)
                current_episode = None
                continue

    # Letzte Episode speichern, falls das Log vor der PPO-Zeile abbricht.
    if current_episode is not None:
        episodes.append(current_episode)

    return metadata, episodes


def write_csv(output_path: Path, metadata: dict, episodes: list):
    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=CSV_COLUMNS,
            delimiter=";",
            extrasaction="ignore",
        )

        writer.writeheader()

        for episode in episodes:
            row = {}

            # Metadaten in jede Episodenzeile übernehmen.
            row.update(metadata)
            row.update(episode)

            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Konvertiert ein BAR-PPO-Trainingslog in eine CSV-Datei."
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
        help="Ausgabe-CSV; Standard: gleicher Name mit .csv",
    )

    args = parser.parse_args()

    input_path = args.input

    if not input_path.exists():
        raise SystemExit(f"Fehler: Datei nicht gefunden: {input_path}")

    if not input_path.is_file():
        raise SystemExit(f"Fehler: Kein gültiger Dateipfad: {input_path}")

    output_path = args.output

    if output_path is None:
        output_path = input_path.with_suffix(".csv")

    metadata, episodes = parse_log(input_path)
    write_csv(output_path, metadata, episodes)

    print(f"Logdatei:       {input_path}")
    print(f"CSV-Datei:      {output_path}")
    print(f"Episoden:       {len(episodes)}")
    print(f"Run-Name:       {metadata.get('run_name', 'nicht gefunden')}")
    print(f"Beobachtungen:  {metadata.get('obs_dim', 'nicht gefunden')}")
    print(f"Aktionen:       {metadata.get('actions', 'nicht gefunden')}")


if __name__ == "__main__":
    main()