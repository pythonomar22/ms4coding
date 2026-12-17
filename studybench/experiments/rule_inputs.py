"""Concrete application scenarios and adapters that call the pinned implementation to get their outputs."""

import asyncio
import json

from ..practice import sandbox
from . import agreement
from .opening_query import freeze
from .rule_guides import OUT

# Each row is a separate question about three independent situations. The study author only sees production code.
CASES = {
    "pickup": (
        "At ACME Retail, a shopper requests pickup at each local time below. For each, give the exact pickup promise shown to the shopper. All requests are on 2026-04-08.",
        [
            ["07:46", "10:00", "19:12"],
            ["08:59", "12:45", "19:00"],
            ["09:01", "16:20", "21:15"],
            ["00:30", "18:05", "23:55"],
        ],
    ),
    "dimension": (
        "A merchant requests these dimension labels for the telecom plan comparison. Give each canonical row key produced when the label is normalized.",
        [
            ["Price Lock", "Video-Streaming", "Morning Delivery"],
            [" Hotspot Data ", "PREMIUM data", "speed"],
            ["equipment", "INTERNATIONAL ROAMING", "Talk and text"],
            [" Data Allowance ", "Priority", "Streaming Perks"],
        ],
    ),
    "plan_value": (
        "For the telecom plan comparison, give the exact displayed cell text for each [attribute key, raw string or null].",
        [
            [["hotspot_gb", "0"], ["typical_latency_ms", "23.5"], ["speed_tier", None]],
            [
                ["typical_download_mbps", "45"],
                ["hotspot_gb", "unlimited"],
                ["video_quality", "none"],
            ],
            [
                ["data_allowance_gb", "0.0"],
                ["hotspot_gb", "12.25"],
                ["intl_roaming", "  roaming  "],
            ],
            [
                ["typical_latency_ms", "0"],
                ["hotspot_gb", "0.00"],
                ["video_quality", ""],
            ],
        ],
    ),
    "nights": (
        "The travel itinerary has only its travel_dates text to determine its length in nights. For each entry give the inferred number of nights, or null when this parser yields none.",
        [
            ["2026-03-10 to 2026-03-15", "April 21–24", "2026-05-02 to 2026-06-02"],
            ["2026-01-31 to 2026-02-02", "12 Jul — 12 Jul", "June 15–18"],
            ["2026-02-10 to 2026-03-12", "mid-August", "27 Feb — 2 Mar"],
            ["11 Oct - 17 Oct", "2026-06-22 to 2026-06-20", "2028-02-28 to 2028-03-01"],
        ],
    ),
    "available": (
        "Consider the travel backend's date-availability check alone. The triples are [availability_from, availability_to, requested date]; null means the attribute is absent. Return its availability decision, true or false, for each.",
        [
            [
                ["2027-04-01", "2027-04-03", "2027-04-03"],
                [None, "2027-04-03", "2027-06-12"],
                ["2027-05-11", "2027-05-21", "2027-05-10"],
            ],
            [
                ["2027-11-02", "2027-11-04", "2027-11-02"],
                ["2027-11-02", None, "2027-10-15"],
                ["2027-08-02", "2027-08-08", "2027-08-09"],
            ],
            [
                ["2028-02-29", "2028-03-03", "2028-03-01"],
                ["", "2028-03-01", "2028-04-01"],
                ["2027-05-10", "2027-05-08", "2027-05-09"],
            ],
            [
                [None, None, "2027-10-11"],
                ["2027-10-11", "2027-10-11", "2027-10-11"],
                ["2027-10-11", "2027-10-11", "2027-10-09"],
            ],
        ],
    ),
    "cancellation": (
        "The travel backend is computing free-cancellation cutoff dates for refundable bookings. For each [category, start date] give its cutoff as YYYY-MM-DD. A null category means the category is unspecified.",
        [
            [
                ["flights", "2028-03-01"],
                ["stays", "2027-01-01"],
                ["experiences", "2027-10-02"],
            ],
            [["stays", "2027-05-01"], ["flights", "2026-12-01"], [None, "2027-01-02"]],
            [
                ["experiences", "2027-03-01"],
                ["flights", "2027-05-15"],
                ["stays", "2028-02-29"],
            ],
            [
                [None, "2028-03-02"],
                ["experiences", "2027-11-10"],
                ["flights", "2027-01-01"],
            ],
        ],
    ),
    "renewal": (
        "The telecom billing calendar advances a starting date by a whole number of months with its month-addition helper. For each [start, months] give the resulting ISO date.",
        [
            [["2027-01-30", 1], ["2027-03-31", 2], ["2027-11-17", 3]],
            [["2028-01-31", 1], ["2027-08-29", 1], ["2027-07-05", 6]],
            [["2027-12-31", 1], ["2028-02-29", 12], ["2027-04-28", 2]],
            [["2027-05-30", 0], ["2026-10-30", 4], ["2027-06-15", 12]],
        ],
    ),
    "concert": (
        "The ticketing backend updates date labels in show descriptions after moving a catalog. Each input supplies [replacement mapping, original text]. Give the exact resulting description for each.",
        [
            [
                [
                    {"Sat Aug 1": "Sat Aug 8", "Sat Aug 8": "Sat Aug 15"},
                    "Matinee Sat Aug 1 / late Sat Aug 8",
                ],
                [{"Fri May 2": "Fri May 9"}, "Fri May 20 or Fri May 2"],
                [{"Mon Jan 4": "Mon Jan 11"}, "On Mon Jan 4."],
            ],
            [
                [{"Oct 3": "Oct 10"}, "Oct 30; Oct 3!"],
                [{"A": "B", "B": "C"}, "A and B"],
                [{"Jun 2": "Jun 9"}, "Jun 22, Jun 2"],
            ],
            [
                [{"Mar 1": "Mar 8", "Mar 8": "Mar 15"}, "Mar 8 / Mar 1"],
                [{"Sun 7": "Sun 14"}, "Sun 7, Sun 70"],
                [{"Sep 4": "Sep 11"}, "No date yet"],
            ],
            [
                [{"Sun": "Mon", "Mon": "Tue"}, "Mon Sun"],
                [{"Dec 2": "Dec 9"}, "Dec 21 & Dec 2"],
                [{"Jun 3": "Jun 10"}, "Jun 3 at noon; Jun 3 at dusk"],
            ],
        ],
    ),
    "key": (
        "OpenBot turns a browser keystroke into a comparison key before matching app shortcuts. For each [event.key, event.code] give that comparison key as a string.",
        [
            [["Ж", "KeyD"], ["Q", "KeyW"], ["π", "KeyR"]],
            [["é", "KeyE"], ["Enter", "Enter"], ["β", "Digit4"]],
            [["Ё", "Backquote"], ["Z", "KeyY"], ["→", "ArrowRight"]],
            [["Λ", "KeyU"], ["8", "Digit7"], ["Shift", "ShiftLeft"]],
        ],
    ),
    "relative": (
        "The app renders a relative timestamp in US English. Inputs are signed time offsets in seconds from the instant the label is rendered (negative means in the past). Give the exact text shown for each.",
        [
            [-59, -60, -3599],
            [-86400, 0, 1209600],
            [-129600, 86400, 3570],
            [-604800, -172800, 3600],
        ],
    ),
    "clip": (
        "A voice transcript excerpt takes the opening or closing of its text under a UTF-16 code-unit limit. For each [side, text, limit], give exactly the excerpt returned.",
        [
            [["opening", "a😀b", 2], ["closing", "X🚲y", 2], ["opening", "mint", 3]],
            [["closing", "ok🌷", 2], ["opening", "☀🌸x", 2], ["closing", "rail", 2]],
            [["opening", "🎈ab", 1], ["closing", "pea🎵", 1], ["opening", "🌱abc", 3]],
            [["closing", "x🎐z", 3], ["opening", "so🌙", 3], ["closing", "seed", 8]],
        ],
    ),
    "voice_text": (
        "OpenBot builds the text of a chat message for its voice bridge. Each input is the full content field of an otherwise ordinary message. Give the exact extracted text for each message.",
        [
            [
                ["oak", {"type": "text", "text": "elm"}],
                "ash",
                [{"type": "text", "text": "fir"}, {"type": "text", "text": "pine"}],
            ],
            [
                [{"type": "image", "text": "map"}, {"type": "text", "text": "blue"}],
                None,
                [{"type": "text", "text": 4}],
            ],
            [
                [
                    {"type": "text", "text": "N"},
                    {"type": "image", "text": "S"},
                    {"type": "text", "text": "E"},
                ],
                "  west  ",
                [],
            ],
            [
                [{"type": "text", "text": ""}, {"type": "text", "text": "reed"}],
                {"text": "leaf"},
                [{"type": "note", "text": "fruit"}, {"type": "text", "text": "pear"}],
            ],
        ],
    ),
    "default_agent": (
        "OpenBot chooses a default agent profile from a roster and an optional fallback profile. Each input is [roster IDs in order, fallback ID or null]. Give the chosen ID or null when there is none.",
        [
            [
                [["ada", "picked-harness"], "beck"],
                [["luca", "mila"], "noor"],
                [[], None],
            ],
            [[["vivi", "erin"], None], [["picked-harness", "jo"], None], [[], "lee"]],
            [
                [["rae", "ari", "picked-harness"], "sam"],
                [["ki"], "ali"],
                [["tess", "ro"], None],
            ],
            [[["io", "mo"], "mo"], [["picked-harness"], "eve"], [["ren"], None]],
        ],
    ),
    "activity_label": (
        "The activity line gives a tool call its visible name. For each input name return the display object with label and, only if the UI sets it, detail.",
        [
            ["mcp__notes__search_notes", "mcp__posts__post_message", "makeChart"],
            [
                "mcp__google-drive__getGoogleDriveFiles",
                "mcp__inbox__find_files",
                "drawMap",
            ],
            ["mcp__lists__list_files", "mcp__routines__create_routine", "paint_shape"],
            [
                "mcp__events__get_event",
                "mcp__calendar__listMeetings",
                "calendar__list_entries",
            ],
        ],
    ),
    "sidebar": (
        "A fresh OpenBot window restores the sidebar from a saved preference. Each input is that storage value, with null meaning no entry. Return true if the sidebar initially opens and false if it starts closed.",
        [
            ["collapsed", "false", "closed"],
            ["Collapsed", "expanded", None],
            [" collapsed ", "0", "collapsed"],
            ["COLLAPSED", "", "shut"],
        ],
    ),
    "theme": (
        "A fresh OpenBot window reads the stored theme preference. For each raw stored value give true if the app initially enables dark mode, false otherwise. Null denotes no saved setting.",
        [
            ["dark", "Dark", None],
            [" DARK ", "light", "black"],
            ["dark ", "system", "dark"],
            ["night", "", "DARK"],
        ],
    ),
}

PY_IMPORTS = """from datetime import date, datetime
from types import SimpleNamespace
from retail.api.mock_retail import MockRetail
from travel.api.itinerary import _parse_trip_nights
from travel.api.mock_travel import _available_on, cancellation_deadline
from telecom.api.plan_matrix import _format_value, _normalize_key
from telecom.api.mock_telecom import _add_months
from entertainment.api.mock_ticketing import redater
"""
PY_CALLS = {
    "pickup": "MockRetail._pickup_eta(datetime.fromisoformat('2026-04-08T'+x))",
    "dimension": "_normalize_key(x)",
    "plan_value": "_format_value(*x)",
    "nights": "_parse_trip_nights(x)",
    "available": "_available_on(SimpleNamespace(attributes={k:v for k,v in zip(('availability_from','availability_to'),x[:2]) if v is not None}),date.fromisoformat(x[2]))",
    "cancellation": "cancellation_deadline(x[0],date.fromisoformat(x[1]))",
    "renewal": "_add_months(date.fromisoformat(x[0]),x[1]).isoformat()",
    "concert": "redater(x[0])(x[1])",
}
TS_IMPORTS = """import {keyOf} from './app/src/lib/hotkeys/hotkeys';
import {relativeTime} from './app/src/lib/relative-time';
import {openingOf,closingOf} from './app/src/lib/voice/cut';
import {messageText} from './app/src/lib/voice/agent-bridge';
import {defaultAgentProfile} from './app/src/lib/agents/default-agent';
import {readToolName} from './app/src/lib/plugins/tool-name';
import {parseStoredDarkTheme} from './app/src/lib/theme';
import {parseStoredSidebarOpen} from './app/src/lib/sidebar';
Date.now = () => Date.parse("2026-04-08T12:00:00Z");
if (new Intl.RelativeTimeFormat().resolvedOptions().locale !== 'en-US') throw new Error('Unexpected reference locale')
"""
TS_CALLS = {
    "key": "keyOf({key:x[0],code:x[1]})",
    "relative": "relativeTime(new Date(Date.now()+x*1000).toISOString())",
    "clip": "(x[0]==='opening'?openingOf:closingOf)(x[1],x[2])",
    "voice_text": "messageText({content:x})",
    "default_agent": "defaultAgentProfile(x[0].map(id=>({id})),x[1]===null?undefined:{id:x[1]})?.id ?? null",
    "activity_label": "readToolName(x)",
    "sidebar": "parseStoredSidebarOpen(x)",
    "theme": "parseStoredDarkTheme(x)",
}


async def reference(n):
    is_py = n == "commerce"
    expr = PY_CALLS if is_py else TS_CALLS
    scenarios = {k: CASES[k][1] for k in expr}
    if is_py:
        program = (
            "import json\n"
            + PY_IMPORTS
            + "cases="
            + repr(scenarios)
            + "\nfn={"
            + ", ".join(repr(k) + ":lambda x:" + v for k, v in expr.items())
            + "}\nprint(json.dumps({k:[[fn[k](x) for x in group] for group in groups] for k,groups in cases.items()}))"
        )
    else:
        program = (
            TS_IMPORTS
            + "\nconst cases="
            + json.dumps(scenarios)
            + ";\nconst fn={"
            + ", ".join(json.dumps(k) + ":(x)=>(" + v + ")" for k, v in expr.items())
            + "};\nconsole.log(JSON.stringify(Object.fromEntries(Object.entries(cases).map(([k,groups])=>[k,groups.map(g=>g.map(x=>fn[k](x)))]))))"
        )
    result = await sandbox.run(
        n, program, env={"LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"}, timeout=90
    )
    if result.code:
        raise ValueError(result.text[-2500:])
    return json.loads(result.out)


async def freeze_inputs(n):
    a, b = await asyncio.gather(reference(n), reference(n))
    if a != b or len(a) != 8:
        raise ValueError(f"Reference executions differ on {n}")
    questions = {}
    for k, outputs in a.items():
        stem, groups = CASES[k]
        if len(groups) != 4 or len(outputs) != 4 or any(len(v) != 3 for v in outputs):
            raise ValueError("Expected four groups of three independent cases")
        for i, (x, y) in enumerate(zip(groups, outputs, strict=True)):
            question = (
                stem
                + "\nInputs in order: "
                + json.dumps(x, ensure_ascii=False)
                + ".\nAnswer with a JSON array of exactly three results, in input order."
            )
            questions[f"{k}-{i}"] = {
                "family": k,
                "inputs": x,
                "question": question,
                "expected": y,
            }
    freeze(OUT / n / "questions.json", questions)
    print(n, len(questions), "reference questions computed twice", flush=True)


if __name__ == "__main__":

    async def main():
        await asyncio.gather(*(freeze_inputs(n) for n in agreement.REPOS))

    asyncio.run(main())
