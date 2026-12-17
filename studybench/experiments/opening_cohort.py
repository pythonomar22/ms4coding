"""Select definition-disjoint questions for the independent opening-search replication."""

from .agreement import FEATURES, seed
from ..train.validate import multi_file

# Additional ordinary product surfaces when the pilot's original families are exhausted.
EXTRA = {
    "commerce": (
        "/turn.py",
        "/streaming.py",
        "/types.py",
        "/analysis.py",
        "/prompt_assembly.py",
        "/testing.py",
        "/grounding.py",
    ),
    "openbot": (
        "/agents/plan-model.ts",
        "/agents/profile-store.ts",
        "/agents/registry.ts",
        "/copilot.ts",
        "/channels/",
        "/routing/",
        "/learning/runtime.ts",
        "/work/loop.ts",
        "/routine-firing.ts",
        "/user-preferences-routes.ts",
        "/desktop-telemetry.ts",
        "/listen-port.ts",
        "/agents/handoff-delivery.ts",
    ),
}


def pilot_feature(name, task):
    return any(s in task.defs[0]["path"] for s in FEATURES[name] if s != "/catalogue.ts")


def application_feature(name, task):
    d = task.defs[0]
    if any(
        x["path"].endswith(
            ("/plugins/catalogue.ts", "/computer/target.ts", "/agents/endpoint.ts", "/demo_common/host.py")
        )
        for x in task.defs
    ):
        return False
    if d["qual"].endswith(".execute_analysis_query"):
        return False
    if d["path"] == "server/src/config.ts":
        return d["qual"] in {"durationMs", "serverPort", "serverPort.read", "runtimeCapabilities"}
    return pilot_feature(name, task) or any(tag in d["path"] for tag in EXTRA[name])


def overlaps(definitions, excluded):
    return any(
        d["id"] == other["id"]
        or (d["path"] == other["path"] and d["start"] <= other["end"] and other["start"] <= d["end"])
        for d in definitions
        for other in excluded
    )


def select(name, train, prior_ids):
    prior = [t for t in train if t.id in prior_ids]
    if {t.id for t in prior} != prior_ids:
        raise ValueError("A prior cohort is missing from the current grouped-training pool")
    used = [d for t in prior for d in t.defs]
    prompts = {" ".join(t.question.split()) for t in prior}
    eligible = sorted(
        (
            t
            for t in train
            if t.id not in prior_ids
            and application_feature(name, t)
            and " ".join(t.question.split()) not in prompts
            and not overlaps(t.defs, used)
        ),
        key=lambda t: (not pilot_feature(name, t), seed("opening-query-rep-v1", name, t.id), t.id),
    )
    chosen = {}
    for multi, limit in ((True, 12), (False, 40), (True, 40)):
        for t in eligible:
            if len(chosen) == limit:
                break
            text = " ".join(t.question.split())
            if multi_file(t.defs) == multi and text not in prompts and not overlaps(t.defs, used):
                chosen[t.id] = t
                used.extend(t.defs)
                prompts.add(text)
    return chosen
