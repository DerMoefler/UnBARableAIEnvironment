from __future__ import annotations

import argparse
import html
import json
import logging
import socket
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer,
)
from pathlib import Path
from typing import Any
from urllib.parse import (
    quote,
    unquote,
    urlparse,
)


logger = logging.getLogger(
    __name__
)


DEFAULT_EXPERIMENTS_DIRECTORY = Path(
    "experiments"
)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8080
DEFAULT_REFRESH_SECONDS = 10


@dataclass(frozen=True)
class Leaderboard:
    experiment_name: str
    path: Path
    version: int
    entries: tuple[
        dict[str, Any],
        ...
    ]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Serve experiment leaderboards "
            "to devices in the local network."
        )
    )

    parser.add_argument(
        "--experiments-directory",
        type=Path,
        default=(
            DEFAULT_EXPERIMENTS_DIRECTORY
        ),
        help=(
            "Directory containing the experiment "
            "folders. Default: experiments"
        ),
    )

    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=(
            "Address on which the HTTP server "
            "listens. Use 0.0.0.0 for WLAN access."
        ),
    )

    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=(
            "TCP port used by the HTTP server. "
            "Default: 8080"
        ),
    )

    parser.add_argument(
        "--refresh-seconds",
        type=int,
        default=(
            DEFAULT_REFRESH_SECONDS
        ),
        help=(
            "Browser refresh interval in seconds. "
            "Use 0 to disable automatic refresh."
        ),
    )

    return parser.parse_args()


def validate_server_arguments(
    *,
    experiments_directory: Path,
    port: int,
    refresh_seconds: int,
) -> Path:
    resolved_directory = (
        experiments_directory
        .expanduser()
        .resolve()
    )

    if not resolved_directory.is_dir():
        raise FileNotFoundError(
            "Experiments directory not found: "
            f"{resolved_directory}"
        )

    if not 1 <= port <= 65535:
        raise ValueError(
            "port must be between 1 and 65535."
        )

    if refresh_seconds < 0:
        raise ValueError(
            "refresh_seconds must not be negative."
        )

    return resolved_directory


def load_leaderboard(
    path: Path,
) -> Leaderboard:
    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as leaderboard_file:
            data = json.load(
                leaderboard_file
            )

    except json.JSONDecodeError as exc:
        raise ValueError(
            "Leaderboard contains invalid JSON: "
            f"{path}: {exc}"
        ) from exc

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            "Leaderboard must contain a JSON "
            f"object: {path}"
        )

    version = data.get(
        "version",
        1,
    )

    if (
        not isinstance(version, int)
        or isinstance(version, bool)
    ):
        raise ValueError(
            "Leaderboard version must be "
            f"an integer: {path}"
        )

    raw_entries = data.get(
        "entries",
        [],
    )

    if not isinstance(
        raw_entries,
        list,
    ):
        raise ValueError(
            "Leaderboard entries must be "
            f"a JSON array: {path}"
        )

    entries: list[
        dict[str, Any]
    ] = []

    for index, raw_entry in enumerate(
        raw_entries
    ):
        if not isinstance(
            raw_entry,
            dict,
        ):
            logger.warning(
                "Ignoring invalid entry %d in %s",
                index,
                path,
            )

            continue

        entries.append(
            raw_entry
        )

    entries.sort(
        key=lambda entry: (
            -safe_integer(
                entry.get(
                    "score"
                )
            ),
            safe_integer(
                entry.get(
                    "steps"
                ),
                fallback=(
                    2**31 - 1
                ),
            ),
            str(
                entry.get(
                    "timestamp",
                    "",
                )
            ),
        )
    )

    return Leaderboard(
        experiment_name=(
            path.parent.name
        ),
        path=path,
        version=version,
        entries=tuple(
            entries
        ),
    )


def discover_leaderboards(
    experiments_directory: Path,
) -> tuple[
    Leaderboard,
    ...
]:
    leaderboards: list[
        Leaderboard
    ] = []

    paths = sorted(
        experiments_directory.glob(
            "*/leaderboard.json"
        ),
        key=lambda path: (
            path.parent.name.lower()
        ),
    )

    for path in paths:
        try:
            leaderboard = (
                load_leaderboard(
                    path
                )
            )

        except (
            OSError,
            ValueError,
        ):
            logger.exception(
                "Cannot load leaderboard: %s",
                path,
            )

            continue

        leaderboards.append(
            leaderboard
        )

    return tuple(
        leaderboards
    )


def get_leaderboard(
    experiments_directory: Path,
    experiment_name: str,
) -> Leaderboard | None:
    normalized_name = (
        experiment_name.strip()
    )

    if (
        not normalized_name
        or Path(
            normalized_name
        ).name
        != normalized_name
        or normalized_name
        in {
            ".",
            "..",
        }
    ):
        return None

    leaderboard_path = (
        experiments_directory
        / normalized_name
        / "leaderboard.json"
    )

    if not leaderboard_path.is_file():
        return None

    try:
        return load_leaderboard(
            leaderboard_path
        )

    except (
        OSError,
        ValueError,
    ):
        logger.exception(
            "Cannot load leaderboard: %s",
            leaderboard_path,
        )

        return None


def safe_integer(
    value: Any,
    *,
    fallback: int = 0,
) -> int:
    if isinstance(
        value,
        bool,
    ):
        return fallback

    try:
        return int(
            value
        )

    except (
        TypeError,
        ValueError,
    ):
        return fallback


def safe_float(
    value: Any,
    *,
    fallback: float = 0.0,
) -> float:
    if isinstance(
        value,
        bool,
    ):
        return fallback

    try:
        result = float(
            value
        )

    except (
        TypeError,
        ValueError,
    ):
        return fallback

    if result != result:
        return fallback

    if result in {
        float("inf"),
        float("-inf"),
    }:
        return fallback

    return result


def display_timestamp(
    value: Any,
) -> str:
    if not isinstance(
        value,
        str,
    ):
        return "–"

    try:
        parsed = datetime.fromisoformat(
            value.replace(
                "Z",
                "+00:00",
            )
        )

    except ValueError:
        return html.escape(
            value
        )

    return html.escape(
        parsed.astimezone().strftime(
            "%d.%m.%Y %H:%M"
        )
    )


def result_label(
    result: Any,
) -> tuple[str, str]:
    normalized_result = str(
        result
    ).lower()

    if normalized_result == "won":
        return (
            "Sieg",
            "result-won",
        )

    if normalized_result == "lost":
        return (
            "Niederlage",
            "result-lost",
        )

    if normalized_result == "truncated":
        return (
            "Zeitlimit",
            "result-truncated",
        )

    return (
        html.escape(
            str(result)
        ),
        "result-unknown",
    )


def render_page(
    *,
    title: str,
    body: str,
    refresh_seconds: int,
) -> bytes:
    refresh_meta = ""

    if refresh_seconds > 0:
        refresh_meta = (
            '<meta http-equiv="refresh" '
            f'content="{refresh_seconds}">'
        )

    document = f"""\
<!DOCTYPE html>
<html lang="de">
<head>
    <meta charset="utf-8">
    <meta
        name="viewport"
        content="width=device-width, initial-scale=1"
    >
    {refresh_meta}
    <title>{html.escape(title)}</title>

    <style>
        :root {{
            color-scheme: dark;
            --background: #08111f;
            --surface: #111d2e;
            --surface-light: #182841;
            --border: #2c4264;
            --text: #edf4ff;
            --muted: #9db0ca;
            --accent: #61dafb;
            --gold: #ffd166;
            --silver: #d7e0ea;
            --bronze: #d99559;
            --win: #4ade80;
            --loss: #f87171;
            --truncated: #fbbf24;
        }}

        * {{
            box-sizing: border-box;
        }}

        body {{
            margin: 0;
            min-height: 100vh;
            background:
                radial-gradient(
                    circle at top,
                    #142a47 0,
                    var(--background) 48%
                );
            color: var(--text);
            font-family:
                Inter,
                system-ui,
                -apple-system,
                BlinkMacSystemFont,
                "Segoe UI",
                sans-serif;
        }}

        main {{
            width: min(1400px, 96%);
            margin: 0 auto;
            padding: 32px 0 64px;
        }}

        a {{
            color: var(--accent);
            text-decoration: none;
        }}

        a:hover {{
            text-decoration: underline;
        }}

        h1 {{
            margin: 0 0 8px;
            font-size: clamp(2rem, 5vw, 3.4rem);
        }}

        h2 {{
            margin-top: 0;
        }}

        .subtitle {{
            margin: 0 0 30px;
            color: var(--muted);
        }}

        .toolbar {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-bottom: 24px;
        }}

        .button {{
            display: inline-block;
            padding: 10px 16px;
            border: 1px solid var(--border);
            border-radius: 9px;
            background: var(--surface);
            color: var(--text);
            font-weight: 650;
        }}

        .button:hover {{
            background: var(--surface-light);
            text-decoration: none;
        }}

        .cards {{
            display: grid;
            grid-template-columns:
                repeat(auto-fit, minmax(270px, 1fr));
            gap: 18px;
        }}

        .card {{
            padding: 22px;
            border: 1px solid var(--border);
            border-radius: 14px;
            background: rgba(17, 29, 46, 0.94);
            box-shadow:
                0 18px 45px rgba(0, 0, 0, 0.24);
        }}

        .card-value {{
            margin: 8px 0 2px;
            color: var(--gold);
            font-size: 2rem;
            font-weight: 800;
        }}

        .muted {{
            color: var(--muted);
        }}

        .table-container {{
            overflow-x: auto;
            border: 1px solid var(--border);
            border-radius: 14px;
            background: rgba(17, 29, 46, 0.94);
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            min-width: 1000px;
        }}

        th,
        td {{
            padding: 13px 15px;
            border-bottom: 1px solid var(--border);
            text-align: left;
            white-space: nowrap;
        }}

        th {{
            position: sticky;
            top: 0;
            background: var(--surface-light);
            color: var(--muted);
            font-size: 0.78rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }}

        tbody tr:hover {{
            background: rgba(97, 218, 251, 0.07);
        }}

        tbody tr:last-child td {{
            border-bottom: none;
        }}

        .rank {{
            font-size: 1.15rem;
            font-weight: 800;
        }}

        .rank-1 {{
            color: var(--gold);
        }}

        .rank-2 {{
            color: var(--silver);
        }}

        .rank-3 {{
            color: var(--bronze);
        }}

        .score {{
            color: var(--gold);
            font-weight: 800;
        }}

        .result {{
            display: inline-block;
            min-width: 92px;
            padding: 5px 10px;
            border-radius: 999px;
            text-align: center;
            font-size: 0.82rem;
            font-weight: 750;
        }}

        .result-won {{
            color: #052e16;
            background: var(--win);
        }}

        .result-lost {{
            color: #450a0a;
            background: var(--loss);
        }}

        .result-truncated {{
            color: #422006;
            background: var(--truncated);
        }}

        .result-unknown {{
            color: var(--text);
            background: var(--border);
        }}

        .empty {{
            padding: 35px;
            border: 1px dashed var(--border);
            border-radius: 14px;
            color: var(--muted);
            text-align: center;
        }}

        footer {{
            margin-top: 24px;
            color: var(--muted);
            font-size: 0.85rem;
            text-align: center;
        }}

        @media (max-width: 700px) {{
            main {{
                width: 94%;
                padding-top: 20px;
            }}

            .card {{
                padding: 18px;
            }}
        }}
    </style>
</head>
<body>
    <main>
        {body}

        <footer>
            UnBARableAI Leaderboard ·
            Aktualisierung alle
            {refresh_seconds if refresh_seconds > 0 else "∞"}
            Sekunden
        </footer>
    </main>
</body>
</html>
"""

    return document.encode(
        "utf-8"
    )


def render_index(
    leaderboards: tuple[
        Leaderboard,
        ...
    ],
    *,
    refresh_seconds: int,
) -> bytes:
    cards: list[str] = []

    for leaderboard in leaderboards:
        entries = leaderboard.entries

        if entries:
            best_entry = entries[0]
            best_score = safe_integer(
                best_entry.get(
                    "score"
                )
            )

            best_player = html.escape(
                str(
                    best_entry.get(
                        "player_name",
                        "Unbekannt",
                    )
                )
            )

            summary = (
                f'<div class="card-value">'
                f"{best_score:,}"
                f"</div>"
                f'<div class="muted">'
                f"Bestwert von {best_player}"
                f"</div>"
            )

        else:
            summary = (
                '<div class="card-value">–</div>'
                '<div class="muted">'
                "Noch keine Einträge"
                "</div>"
            )

        encoded_name = quote(
            leaderboard.experiment_name,
            safe="",
        )

        cards.append(
            f"""\
<section class="card">
    <h2>
        {html.escape(leaderboard.experiment_name)}
    </h2>

    {summary}

    <p class="muted">
        {len(entries)} gespeicherte Ergebnisse
    </p>

    <a
        class="button"
        href="/leaderboard/{encoded_name}"
    >
        Rangliste anzeigen
    </a>
</section>
"""
        )

    if cards:
        cards_html = (
            '<div class="cards">'
            + "".join(cards)
            + "</div>"
        )
    else:
        cards_html = """\
<div class="empty">
    Keine leaderboard.json unter
    experiments/&lt;experiment&gt;/ gefunden.
</div>
"""

    body = f"""\
<h1>UnBARableAI Leaderboards</h1>
<p class="subtitle">
    Ergebnisse der Human-vs-AI-Challenges
</p>

{cards_html}
"""

    return render_page(
        title="UnBARableAI Leaderboards",
        body=body,
        refresh_seconds=(
            refresh_seconds
        ),
    )


def render_leaderboard(
    leaderboard: Leaderboard,
    *,
    refresh_seconds: int,
) -> bytes:
    rows: list[str] = []

    for rank, entry in enumerate(
        leaderboard.entries,
        start=1,
    ):
        result_text, result_class = (
            result_label(
                entry.get(
                    "result",
                    "unknown",
                )
            )
        )

        rank_class = (
            f"rank-{rank}"
            if rank <= 3
            else ""
        )

        player_name = html.escape(
            str(
                entry.get(
                    "player_name",
                    "Unbekannt",
                )
            )
        )

        score = safe_integer(
            entry.get(
                "score"
            )
        )

        steps = safe_integer(
            entry.get(
                "steps"
            )
        )

        ai_destroyed = safe_integer(
            entry.get(
                "ai_units_destroyed"
            )
        )

        ai_initial = safe_integer(
            entry.get(
                "ai_units_initial"
            )
        )

        human_alive = safe_integer(
            entry.get(
                "human_units_alive"
            )
        )

        human_initial = safe_integer(
            entry.get(
                "human_units_initial"
            )
        )

        damage_dealt = safe_float(
            entry.get(
                "human_damage_dealt"
            )
        )

        damage_taken = safe_float(
            entry.get(
                "human_damage_taken"
            )
        )

        model_episode = safe_integer(
            entry.get(
                "model_episode"
            )
        )

        model_name = html.escape(
            str(
                entry.get(
                    "model_name",
                    "–",
                )
            )
        )

        timestamp = display_timestamp(
            entry.get(
                "timestamp"
            )
        )

        rows.append(
            f"""\
<tr>
    <td class="rank {rank_class}">
        {rank}
    </td>
    <td>
        <strong>{player_name}</strong>
    </td>
    <td class="score">
        {score:,}
    </td>
    <td>
        <span class="result {result_class}">
            {result_text}
        </span>
    </td>
    <td>{steps}</td>
    <td>{ai_destroyed}/{ai_initial}</td>
    <td>{human_alive}/{human_initial}</td>
    <td>{damage_dealt:.3f}</td>
    <td>{damage_taken:.3f}</td>
    <td>{model_episode}</td>
    <td>{model_name}</td>
    <td>{timestamp}</td>
</tr>
"""
        )

    if rows:
        table_html = f"""\
<div class="table-container">
    <table>
        <thead>
            <tr>
                <th>Rang</th>
                <th>Spieler</th>
                <th>Punkte</th>
                <th>Ergebnis</th>
                <th>Schritte</th>
                <th>KI zerstört</th>
                <th>Eigene übrig</th>
                <th>Schaden verursacht</th>
                <th>Schaden erhalten</th>
                <th>Modell-Episode</th>
                <th>Modell</th>
                <th>Zeitpunkt</th>
            </tr>
        </thead>
        <tbody>
            {"".join(rows)}
        </tbody>
    </table>
</div>
"""
    else:
        table_html = """\
<div class="empty">
    Für dieses Experiment gibt es noch keine Einträge.
</div>
"""

    encoded_name = quote(
        leaderboard.experiment_name,
        safe="",
    )

    body = f"""\
<div class="toolbar">
    <a class="button" href="/">
        ← Alle Experimente
    </a>

    <a
        class="button"
        href="/api/leaderboard/{encoded_name}"
    >
        JSON-API
    </a>
</div>

<h1>
    {html.escape(leaderboard.experiment_name)}
</h1>

<p class="subtitle">
    {len(leaderboard.entries)} Ergebnisse ·
    Leaderboard-Version {leaderboard.version}
</p>

{table_html}
"""

    return render_page(
        title=(
            f"{leaderboard.experiment_name} "
            "Leaderboard"
        ),
        body=body,
        refresh_seconds=(
            refresh_seconds
        ),
    )


def leaderboard_to_json(
    leaderboard: Leaderboard,
) -> bytes:
    data = {
        "version": (
            leaderboard.version
        ),
        "experiment_name": (
            leaderboard.experiment_name
        ),
        "entries": list(
            leaderboard.entries
        ),
    }

    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    ).encode(
        "utf-8"
    )


def create_handler(
    *,
    experiments_directory: Path,
    refresh_seconds: int,
) -> type[BaseHTTPRequestHandler]:

    class LeaderboardHandler(
        BaseHTTPRequestHandler
    ):
        server_version = (
            "UnBARableAILeaderboard/1.0"
        )

        def do_GET(
            self,
        ) -> None:
            parsed_url = urlparse(
                self.path
            )

            path = parsed_url.path

            if path == "/":
                leaderboards = (
                    discover_leaderboards(
                        experiments_directory
                    )
                )

                self._send_bytes(
                    render_index(
                        leaderboards,
                        refresh_seconds=(
                            refresh_seconds
                        ),
                    ),
                    content_type=(
                        "text/html; charset=utf-8"
                    ),
                )

                return

            if path == "/api/leaderboards":
                leaderboards = (
                    discover_leaderboards(
                        experiments_directory
                    )
                )

                payload = {
                    "experiments": [
                        {
                            "experiment_name": (
                                leaderboard
                                .experiment_name
                            ),
                            "entry_count": len(
                                leaderboard.entries
                            ),
                            "api_url": (
                                "/api/leaderboard/"
                                + quote(
                                    leaderboard
                                    .experiment_name,
                                    safe="",
                                )
                            ),
                        }
                        for leaderboard
                        in leaderboards
                    ]
                }

                self._send_json(
                    payload
                )

                return

            leaderboard_prefix = (
                "/leaderboard/"
            )

            if path.startswith(
                leaderboard_prefix
            ):
                experiment_name = unquote(
                    path[
                        len(
                            leaderboard_prefix
                        ):
                    ]
                )

                leaderboard = get_leaderboard(
                    experiments_directory,
                    experiment_name,
                )

                if leaderboard is None:
                    self._send_error_page(
                        HTTPStatus.NOT_FOUND,
                        "Leaderboard nicht gefunden.",
                    )

                    return

                self._send_bytes(
                    render_leaderboard(
                        leaderboard,
                        refresh_seconds=(
                            refresh_seconds
                        ),
                    ),
                    content_type=(
                        "text/html; charset=utf-8"
                    ),
                )

                return

            api_prefix = (
                "/api/leaderboard/"
            )

            if path.startswith(
                api_prefix
            ):
                experiment_name = unquote(
                    path[
                        len(
                            api_prefix
                        ):
                    ]
                )

                leaderboard = get_leaderboard(
                    experiments_directory,
                    experiment_name,
                )

                if leaderboard is None:
                    self._send_json(
                        {
                            "error": (
                                "Leaderboard not found."
                            )
                        },
                        status=(
                            HTTPStatus.NOT_FOUND
                        ),
                    )

                    return

                self._send_bytes(
                    leaderboard_to_json(
                        leaderboard
                    ),
                    content_type=(
                        "application/json; "
                        "charset=utf-8"
                    ),
                )

                return

            self._send_error_page(
                HTTPStatus.NOT_FOUND,
                "Seite nicht gefunden.",
            )

        def _send_json(
            self,
            data: Any,
            *,
            status: HTTPStatus = (
                HTTPStatus.OK
            ),
        ) -> None:
            encoded = json.dumps(
                data,
                ensure_ascii=False,
                indent=2,
            ).encode(
                "utf-8"
            )

            self._send_bytes(
                encoded,
                content_type=(
                    "application/json; "
                    "charset=utf-8"
                ),
                status=status,
            )

        def _send_error_page(
            self,
            status: HTTPStatus,
            message: str,
        ) -> None:
            body = render_page(
                title=(
                    f"{status.value} "
                    f"{status.phrase}"
                ),
                body=f"""\
<h1>{status.value}</h1>
<p class="subtitle">
    {html.escape(message)}
</p>
<a class="button" href="/">
    Zur Startseite
</a>
""",
                refresh_seconds=0,
            )

            self._send_bytes(
                body,
                content_type=(
                    "text/html; charset=utf-8"
                ),
                status=status,
            )

        def _send_bytes(
            self,
            data: bytes,
            *,
            content_type: str,
            status: HTTPStatus = (
                HTTPStatus.OK
            ),
        ) -> None:
            self.send_response(
                status.value
            )

            self.send_header(
                "Content-Type",
                content_type,
            )

            self.send_header(
                "Content-Length",
                str(
                    len(data)
                ),
            )

            self.send_header(
                "Cache-Control",
                "no-store",
            )

            self.send_header(
                "X-Content-Type-Options",
                "nosniff",
            )

            self.end_headers()

            self.wfile.write(
                data
            )

        def log_message(
            self,
            format: str,
            *args: Any,
        ) -> None:
            logger.info(
                "%s:%d - %s",
                self.client_address[0],
                self.client_address[1],
                format % args,
            )

    return LeaderboardHandler


def get_local_ip_address() -> str:
    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_DGRAM,
    )

    try:
        # Es wird keine tatsächliche Verbindung aufgebaut.
        sock.connect(
            (
                "8.8.8.8",
                80,
            )
        )

        return str(
            sock.getsockname()[0]
        )

    except OSError:
        return "127.0.0.1"

    finally:
        sock.close()


def main() -> None:
    arguments = parse_arguments()

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s - %(levelname)s - "
            "%(name)s - %(message)s"
        ),
    )

    experiments_directory = (
        validate_server_arguments(
            experiments_directory=(
                arguments
                .experiments_directory
            ),
            port=arguments.port,
            refresh_seconds=(
                arguments
                .refresh_seconds
            ),
        )
    )

    handler = create_handler(
        experiments_directory=(
            experiments_directory
        ),
        refresh_seconds=(
            arguments.refresh_seconds
        ),
    )

    server = ThreadingHTTPServer(
        (
            arguments.host,
            arguments.port,
        ),
        handler,
    )

    local_ip = get_local_ip_address()

    logger.info(
        "Serving leaderboards from %s",
        experiments_directory,
    )

    logger.info(
        "Local URL: http://127.0.0.1:%d",
        arguments.port,
    )

    logger.info(
        "WLAN URL: http://%s:%d",
        local_ip,
        arguments.port,
    )

    logger.info(
        "Press Ctrl+C to stop the server."
    )

    try:
        server.serve_forever()

    except KeyboardInterrupt:
        logger.info(
            "Stopping leaderboard server."
        )

    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()