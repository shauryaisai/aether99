#!/usr/bin/env python3
"""Frame-budget check and generated documentation tables.

  report.py run   --exe build/aether_slice [--target 1440p60] [--shot all] [--frames 120] [--out DIR]
  report.py check BENCH.json [--target NAME] [--baseline OLD.json] [--tolerance 0.1]
  report.py docs  [--check]

`run` profiles the scripted shots at one of the targets in config/budgets.json and checks the result.
`check` does the same for an existing --bench file; with --baseline it also fails when a counter (or, on the
same GPU, a pass time) grew by more than the tolerance. `docs` rebuilds the tables between
<!-- begin:NAME --> and <!-- end --> from docs/data, config/ and src/core/cvars.def; with --check it only
reports what is out of date, plus code excerpts and links that no longer match the source tree.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
BUDGETS = json.loads((ROOT / "config" / "budgets.json").read_text("utf-8"))
TARGETS, PASSES, COUNTERS, GPUS = (BUDGETS[k] for k in ("targets", "passes", "counters", "gpus"))
REFERENCE = "1440p60"
MB = 1 << 20


# --- Configuration ------------------------------------------------------------------------------------

def load_cvars():
    """name -> (default, low, high, help), from the same list the C++ code expands."""
    num = r"\s*(-?[\d.]+)f\s*,"
    pat = re.compile(r'AE_CVAR\(\w+,\s*"([^"]+)",' + num + num + r"\s*(-?[\d.]+)f\s*,\s*\"(.*)\"\)")
    out = {}
    for line in (ROOT / "src/core/cvars.def").read_text("utf-8").splitlines():
        m = pat.match(line)
        if m:
            out[m[1]] = (float(m[2]), float(m[3]), float(m[4]), m[5].replace('\\"', '"'))
    return out


def load_tiers():
    tiers, section = {"": {}}, ""
    for line in (ROOT / "config/aether.ini").read_text("utf-8").splitlines():
        line = line.split(";")[0].strip()
        if line.startswith("["):
            section = line.strip("[]").removeprefix("tier.")
            tiers[section] = {}
        elif "=" in line:
            k, v = line.split("=", 1)
            tiers[section][k.strip()] = float(v)
    return tiers


CVARS, TIERS = load_cvars(), load_tiers()


def settings(target):
    return {k: v[0] for k, v in CVARS.items()} | TIERS[""] | TIERS[TARGETS[target]["tier"]]


def work(target):
    """Amount of work per frame in the unit each pass scales with."""
    cv, t = settings(target), TARGETS[target]
    internal = t["render"][0] * t["render"][1]
    return {
        "fixed": 1,
        "internal": internal,
        "output": t["output"][0] * t["output"][1],
        "froxels": cv["r.Fog.GridX"] * cv["r.Fog.GridY"] * cv["r.Fog.GridZ"],
        "cascade_texels": cv["r.Shadow.CascadeResolution"] ** 2,
        "spot_texels": cv["r.Shadow.SpotResolution"] ** 2 * cv["r.Shadow.MaxSpots"],
        "planar_texels": cv["r.Planar.Enable"] * cv["r.Planar.MaxActive"] * cv["r.Planar.ResolutionScale"] ** 2 * internal,
        "ssr_cells": cv["r.SSR.Enable"] * cv["r.SSR.Steps"] * internal,
    }


def pass_budget(name, target):
    p = PASSES[name]
    if "needs" in p and not settings(target)[p["needs"]]:
        return 0.0
    ratio = work(target)[p["unit"]] / work(REFERENCE)[p["unit"]]
    share = p.get("share", 1.0)
    return p["ms"] * (1 - share + share * ratio) / GPUS[TARGETS[target]["gpu"]]["speed"] if ratio else 0.0


def limit(counter, target):
    v = COUNTERS[counter]["limit"]
    return v[target] if isinstance(v, dict) else v


# --- Measurements -------------------------------------------------------------------------------------

def device_bytes(bench):
    return sum(m["bytes"] for m in bench["memory"] if not m["host"])


def measure(bench, shot, target):
    views = {v["name"]: v for v in shot["views"]}
    fs = {p["name"]: p["fs"] for p in shot["passes"]}
    main = [views[n] for n in ("main.early", "main.late") if n in views]
    w, h = bench["render"]
    cv = settings(target)
    snap = lambda v: int(v * cv["r.Planar.ResolutionScale"] / 32 + 0.5) * 32
    planes = sum(n.startswith("planar") for n in views)
    return {
        "resident_instances": shot["resident_instances"],
        "cull_batches": shot["cull_batches"],
        "main_draws": sum(v["draws"] for v in main),
        "all_draws": sum(v["draws"] for v in views.values()),
        "main_triangles": sum(v["triangles"] for v in main),
        "all_triangles": sum(v["triangles"] for v in views.values()),
        "gbuffer_ps_per_pixel": (fs.get("gbuffer", 0) + fs.get("gbuffer.late", 0)) / (w * h),
        "planar_ps_per_pixel": fs.get("planar", 0) / (snap(w) * snap(h) * planes) if planes else 0.0,
        "overflow": sum(v["overflow"] for v in views.values()),
        "lights": shot["lights"],
        "spot_shadows": shot["spot_shadows"],
        "instance_stream_mb": shot["streaming"]["bytes"] / MB,
        "device_memory_mb": device_bytes(bench) / MB,
    }


def number(v):
    return f"{v:,.0f}" if float(v).is_integer() or abs(v) >= 1000 else f"{v:,.2f}"


def find_target(bench, name):
    if name:
        return name
    for t, d in TARGETS.items():
        if (d["tier"], d["render"], d["output"]) == (bench["tier"], bench["render"], bench["output"]):
            return t
    sys.exit(f"no target in config/budgets.json is {bench['tier']} {bench['render']} -> {bench['output']}; pass --target")


def check(path, target=None, baseline=None, tolerance=0.1):
    bench = json.loads(Path(path).read_text("utf-8"))
    target = find_target(bench, target)
    failures = []
    shots = {s["name"]: measure(bench, s, target) for s in bench["shots"]}
    print(f"{bench['device']}, target {target}, {len(shots)} shot(s)")
    print(f"  {'counter':24}{'worst':>12}{'limit':>12}  shot")
    for c in COUNTERS:
        shot = max(shots, key=lambda s: shots[s][c])
        value, most = shots[shot][c], limit(c, target)
        over = value > most
        print(f"  {c:24}{number(value):>12}{number(most):>12}  {shot}{'  OVER' if over else ''}")
        if over:
            failures.append(f"{c} is {number(value)} in {shot}, limit {number(most)}")

    if bench["software"]:
        print("  pass times skipped: this is a software device")
    else:
        for s in bench["shots"]:
            total = sum(p["ms"] for p in s["passes"])
            most = TARGETS[target]["frame_ms"] * 0.9
            print(f"  {s['name']}: {total:.2f} ms GPU of {most:.2f}")
            if total > most:
                failures.append(f"{s['name']} takes {total:.2f} ms, limit {most:.2f}")
            for p in s["passes"]:
                b = pass_budget(p["name"], target) if p["name"] in PASSES else 0
                if b and p["ms"] > b * 1.25:
                    print(f"    {p['name']}: {p['ms']:.2f} ms, planned {b:.2f}")

    if baseline:
        old = json.loads(Path(baseline).read_text("utf-8"))
        for s in old["shots"]:
            if s["name"] not in shots:
                continue
            for c, was in measure(old, s, target).items():
                now, slack = shots[s["name"]][c], 0.01 * limit(c, target)
                if now > was * (1 + tolerance) and now - was > slack:
                    failures.append(f"{s['name']}: {c} grew from {number(was)} to {number(now)}")
            if not bench["software"] and old["device"] == bench["device"]:
                before = {p["name"]: p["ms"] for p in s["passes"]}
                for p in next(x for x in bench["shots"] if x["name"] == s["name"])["passes"]:
                    was = before.get(p["name"], 0)
                    if p["ms"] > was * (1 + tolerance) and p["ms"] - was > 0.1:
                        failures.append(f"{s['name']}: {p['name']} grew from {was:.2f} to {p['ms']:.2f} ms")
    for f in failures:
        print("FAIL", f)
    print("within budget" if not failures else f"{len(failures)} failure(s)")
    return 1 if failures else 0


def run(args):
    t = TARGETS[args.target]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench = out / f"{args.target}.json"
    subprocess.run([args.exe, "--shot", args.shot, "--tier", t["tier"], "--size", "{}x{}".format(*t["output"]),
                    "--scale", f"{t['render'][0] / t['output'][0]:.6f}", "--frames", str(args.frames), "--texture-size", "1024",
                    "--bench", str(bench), "--dump-graph", str(out / f"{args.target}.graph.json"), "--out", str(out)], check=True)
    return check(bench, args.target, args.baseline, args.tolerance)


# --- Documentation tables -----------------------------------------------------------------------------

def table(head, rows, align=None):
    align = align or "l" + "r" * (len(head) - 1)
    rule = ["---:" if a == "r" else "---" for a in align]
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in [head, rule, *rows])


def data(target, kind=""):
    return json.loads((DATA / f"{target}{kind}.json").read_text("utf-8"))


def have():
    return [t for t in TARGETS if (DATA / f"{t}.json").exists()]


def image_group(name):
    return re.sub(r"\d+$", "*", name) if name.startswith("streak.") else name


def traffic(graph, target):
    """Bytes a pass moves if it touches every image it declares once."""
    planes = settings(target)["r.Planar.MaxActive"]
    size = {i["name"]: i["bytes"] * (planes / 2 if i["name"] == "planar.color" else 1) for i in graph["images"]}
    return {p["name"]: sum(size[n] for n in p["reads"] + p["writes"]) for p in graph["passes"]}


def t_passes(_):
    g = data(REFERENCE, ".graph")
    rows = []
    for i, p in enumerate([p for p in g["passes"] if p["name"] in PASSES], 1):
        writes = list(dict.fromkeys(image_group(n) for n in p["writes"]))
        rows.append([i, f"`{p['name']}`", PASSES[p["name"]]["does"], ", ".join(f"`{n}`" for n in writes) or "buffers", "async" if p["async"] else ""])
    return table(["#", "Pass", "What it does", "Writes", "Queue"], rows, "rllll")


def t_times(_):
    moved, bw = traffic(data(REFERENCE, ".graph"), REFERENCE), GPUS[TARGETS[REFERENCE]["gpu"]]["bandwidth_gbs"]
    rows, cols = [], list(TARGETS)
    for n in PASSES:
        b = moved.get(n, 0)
        rows.append([f"`{n}`", *(f"{pass_budget(n, t):.2f}" if pass_budget(n, t) else "-" for t in cols), f"{b / MB:.0f}", f"{b / bw / 1e6:.2f}"])
    total = [sum(pass_budget(n, t) for n in PASSES) for t in cols]
    b = sum(moved.get(n, 0) for n in PASSES)
    rows.append(["**Sum**", *(f"**{v:.1f}**" for v in total), f"**{b / MB:,.0f}**", f"**{b / bw / 1e6:.2f}**"])
    rows.append(["Left of 16.67 ms", *(f"{TARGETS[t]['frame_ms'] - v:.1f}" for t, v in zip(cols, total)), "", ""])
    return table(["Pass", *cols, "MB moved", f"ms at {bw} GB/s"], rows)


def t_targets(_):
    rows = []
    for n, t in TARGETS.items():
        rows.append([f"**{n}**", f"`{t['tier']}`", "{} x {}".format(*t["render"]), "{} x {}".format(*t["output"]), GPUS[t["gpu"]]["what"]])
    return table(["Target", "Tier", "Internal", "Output", "GPU class the budget assumes"], rows, "lllll")


def t_images(_):
    g, big = data(REFERENCE, ".graph"), {}
    if "2160p60" in have():
        for i in data("2160p60", ".graph")["images"]:
            big[image_group(i["name"])] = big.get(image_group(i["name"]), 0) + i["bytes"]
    rows, seen = [], {}
    for i in g["images"]:
        key = image_group(i["name"])
        if key in seen:
            seen[key][3] += i["bytes"]
            continue
        w, h, d = i["size"]
        size = f"{w} x {h}" + (f" x {d}" if d > 1 else "") + (f", {i['layers']} layers" if i["layers"] > 1 else "") + (f", {i['mips']} mips" if i["mips"] > 1 else "")
        life = "kept" if i["persistent"] else f"{i['first'] + 1}-{i['last'] + 1}" if i["first"] >= 0 else "idle"
        seen[key] = row = [f"`{key}`", i["format"], size, i["bytes"], big.get(key, 0), life]
        rows.append(row)
    for r in rows:
        r[3], r[4] = f"{r[3] / MB:.1f}", f"{r[4] / MB:.1f}"
    return table(["Image", "Format", "Size at 1440p", "MB 1440p", "MB 2160p60", "Alive (pass)"], rows, "lllrrr")


def t_memory(_):
    rows = []
    for t in have():
        b, a = data(t), data(t, ".graph")["aliasing"]
        images = sum(m["bytes"] for m in b["memory"] if m["image"])
        buffers = sum(m["bytes"] for m in b["memory"] if not m["image"] and not m["host"])
        host = sum(m["bytes"] for m in b["memory"] if m["host"])
        rows.append([t, *(f"{v / MB:.0f}" for v in (images, buffers, images + buffers)), limit("device_memory_mb", t),
                     f"{a['unaliased'] / MB:.0f}", f"{a['aliased'] / MB:.0f}", f"{host / MB:.0f}"])
    return table(["Target", "Images", "Buffers", "GPU total", "Limit", "Transient images", "... if aliased", "Host visible"], rows)


def t_shots(_):
    b = data(REFERENCE)
    rows = []
    for s in b["shots"]:
        m, v = measure(b, s, REFERENCE), {x["name"]: x for x in s["views"]}
        e, l = v["main.early"], v.get("main.late", {"visible": 0})
        rows.append([s["name"], *(number(x) for x in (m["resident_instances"], e["tested"], e["frustum"], e["small"], e["occluded"], e["visible"] + l["visible"],
                                                       m["main_draws"], m["main_triangles"], m["all_draws"], m["all_triangles"])), f"{m['gbuffer_ps_per_pixel']:.3f}"])
    return table(["Shot", "Resident", "Tested", "Outside frustum", "Too small", "Occluded early", "Drawn", "Draws", "Triangles", "Draws, all views", "Triangles, all views", "G-buffer PS per pixel"], rows)


def t_views(args):
    b = data(REFERENCE)
    s = next(x for x in b["shots"] if x["name"] == args[0])
    rows = [[f"`{v['name']}`", *(number(v[k]) for k in ("tested", "frustum", "small", "occluded", "visible", "draws", "triangles"))] for v in s["views"]]
    return table(["View", "Tested", "Outside frustum", "Too small", "Occluded", "Visible", "Draws", "Triangles"], rows)


def t_counters(_):
    rows = []
    cols = have()
    worst = {t: {c: max(measure(data(t), s, t)[c] for s in data(t)["shots"]) for c in COUNTERS} for t in cols}
    for c, d in COUNTERS.items():
        lim = "per target" if isinstance(d["limit"], dict) else number(d["limit"])
        rows.append([f"`{c}`", d["what"], lim, *(number(worst[t][c]) for t in cols)])
    return table(["Counter", "Meaning", "Limit", *cols], rows, "llr" + "r" * len(cols))


def t_cvars(prefixes):
    rows = [[f"`{n}`", f"{d:g}", f"{lo:g} .. {hi:g}", text] for n, (d, lo, hi, text) in CVARS.items() if n.startswith(tuple(prefixes))]
    return table(["CVar", "Default", "Range", "Meaning"], rows, "lrll")


def t_tiers(_):
    names = [t for t in TIERS if t]
    keys = [k for k in CVARS if any(k in TIERS[t] and TIERS[t][k] != CVARS[k][0] for t in names)]
    return table(["CVar", *names], [[f"`{k}`", *(f"{TIERS[t].get(k, TIERS[''].get(k, CVARS[k][0])):g}" for t in names)] for k in keys])


GENERATORS = {"passes": t_passes, "times": t_times, "targets": t_targets, "images": t_images, "memory": t_memory, "shots": t_shots,
              "views": t_views, "counters": t_counters, "cvars": t_cvars, "tiers": t_tiers}
BLOCK = re.compile(r"(<!-- begin:(\w+)([^>]*?) -->\n).*?(<!-- end -->)", re.S)
FENCE = re.compile(r"^```\w+ (\S+)\n(.*?)^```", re.S | re.M)
LINK = re.compile(r"\]\((?!https?:|#)([^)#\s]+)")


def docs(check_only):
    bad = 0
    for page in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = page.read_text("utf-8")
        new = BLOCK.sub(lambda m: m[1] + GENERATORS[m[2]](m[3].split()) + "\n" + m[4], text)
        if new != text:
            if check_only:
                print(f"{page.name}: tables are out of date, run tools/report.py docs")
                bad += 1
            else:
                page.write_text(new, "utf-8")
        for m in FENCE.finditer(new):
            source = ROOT / m[1]
            lines = [re.sub(r"\s+", " ", l).strip() for l in source.read_text("utf-8").splitlines()] if source.exists() else []
            at = 0
            for want in (re.sub(r"\s+", " ", l).strip() for l in m[2].splitlines()):
                if not want or want == "...":
                    continue
                try:
                    at = lines.index(want, at) + 1
                except ValueError:
                    print(f"{page.name}: not in {m[1]}: {want}")
                    bad += 1
                    break
        for link in LINK.findall(new):
            if not (page.parent / link).exists():
                print(f"{page.name}: broken link {link}")
                bad += 1
    print("documentation matches the source tree" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--exe", required=True)
    r.add_argument("--target", default=REFERENCE, choices=TARGETS)
    r.add_argument("--shot", default="all")
    r.add_argument("--frames", type=int, default=120)
    r.add_argument("--out", default="profile")
    c = sub.add_parser("check")
    c.add_argument("bench")
    c.add_argument("--target", choices=TARGETS)
    for p in (r, c):
        p.add_argument("--baseline")
        p.add_argument("--tolerance", type=float, default=0.1)
    d = sub.add_parser("docs")
    d.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a)
    if a.cmd == "check":
        return check(a.bench, a.target, a.baseline, a.tolerance)
    return docs(a.check)


if __name__ == "__main__":
    sys.exit(main())
