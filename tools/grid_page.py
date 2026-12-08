#!/usr/bin/env python3
"""Listening page for one cell of a gen_song --seeds grid (e.g. cfg 1.5, adv-temp 0.4 out of gen/wsb_zh0_grid/g1p5):
MP3s + player.html + README.md + index.json under samples/<name>/, in the repo's samples/ convention (player opened via
raw.githack). Each song card plays its audio and lights the lyric line the cursor was on (gen.json "sung" t_in / t_out),
so a stall or a rushed line is visible while listening. --grid adds a temp x cfg summary table from other grid dirs.

usage: python3 tools/grid_page.py --run GEN_DIR --cfg 1.5 --temp 0.4 --out samples/NAME --title "..." \
         [--grid "cfg 1.5=DIR" "cfg 3=DIR" ...] [--note "..."]
"""
import argparse, html, json, subprocess
from pathlib import Path
import numpy as np

REPO = "xiaol/LiuBai-RWKV"


def row_stats(s):
    """same numbers as tools/gen_song.py report_seeds (keep the two in sync): line 1 = intro (the cursor rests on its first
    letter through the intro), maxline = longest later line, rushed = lines of >= 6 letters at < 40 ms / letter"""
    L = [x for x in s.get("sung") or [] if x.get("t_in") is not None and x.get("nlet")]
    ln = [(x["t_out"] - x["t_in"], x) for x in L if x["t_out"] is not None]
    intro = ln[0][0] if ln else None; body = ln[1:]
    rate = [d / x["nlet"] for d, x in body if x["nlet"] >= 2]
    cv = float(np.std(rate) / max(np.mean(rate), 1e-9)) if len(rate) >= 3 else None
    rush = sum(1 for d, x in body if x["nlet"] >= 6 and d / x["nlet"] < 0.04)
    maxl = max((d for d, _ in body), default=None)
    prog = s["end_pos"] / max(s["letters"], 1)
    bad = (3 * (1 - prog) + s["skipped"] / max(s["letters"], 1) + 0.1 * rush + 0.02 * max(0.0, (maxl or 0) - 10)
           + 0.02 * max(0.0, (intro or 0) - 30) + 0.3 * (cv or 0))
    return dict(intro=intro, maxline=maxl, rushed=rush, rate_cv=cv, badness=bad, finished=s.get("auto") is not None)


def songs_of(d):
    return [s for g in sorted(Path(d).glob("gen*.json")) for s in json.load(open(g, encoding="utf-8"))["songs"]]


def grid_summary(cols):
    out = []
    for lab, d in cols:
        by = {}
        for s in songs_of(d): by.setdefault(s.get("temp"), []).append((s, row_stats(s)))
        for t in sorted(by):
            rs = by[t]
            out.append(dict(run=lab, temp=t, n=len(rs), badness=float(np.mean([r["badness"] for _, r in rs])),
                            bad_rows=sum(r["badness"] > 0.5 for _, r in rs), rushed=sum(r["rushed"] for _, r in rs),
                            maxline=float(np.mean([r["maxline"] or 0 for _, r in rs])),
                            lyrics_end=float(np.mean([s.get("auto") or s["dur"] for s, _ in rs]))))
    return out


CSS = """
:root{--bg:#f3f4f1;--card:#fbfbf9;--ink:#1d2321;--mute:#5d6863;--line:#d5dad5;--acc:#1f6f5c;--acc-soft:#d6ebe4;--warn:#9a5b12;
--f-head:"Space Grotesk",system-ui,sans-serif;--f-body:"Inter","Noto Sans SC","PingFang SC",system-ui,sans-serif;
--f-mono:"JetBrains Mono",ui-monospace,monospace;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#121614;--card:#1a1f1d;--ink:#e4e9e6;--mute:#93a09a;
--line:#2c3431;--acc:#5fc4a6;--acc-soft:#1f3a32;--warn:#e0a35a;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#121614;--card:#1a1f1d;--ink:#e4e9e6;--mute:#93a09a;--line:#2c3431;--acc:#5fc4a6;--acc-soft:#1f3a32;
--warn:#e0a35a;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 var(--f-body)}
main{max-width:1040px;margin:0 auto;padding-block:2.2rem 4rem;padding-left:max(16px,env(safe-area-inset-left,0px));
padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:1.6rem}
h1{font:600 1.9rem/1.15 var(--f-head);margin:0;text-wrap:balance;letter-spacing:-.01em}
h2{font:600 1.15rem/1.3 var(--f-head);margin:0}
p{margin:0;max-width:68ch;color:var(--mute)} p b{color:var(--ink)}
.eyebrow{font:500 .72rem/1 var(--f-mono);letter-spacing:.08em;text-transform:uppercase;color:var(--acc)}
.head{display:flex;flex-direction:column;gap:.7rem}
.tw{overflow-x:auto} table{border-collapse:collapse;font:13px/1.4 var(--f-mono);font-variant-numeric:tabular-nums}
th,td{padding:.32rem .7rem;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--mute);font-weight:500} tr.pick td{background:var(--acc-soft);color:var(--ink);font-weight:600}
td:first-child,th:first-child{text-align:left}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,460px),1fr));gap:1rem}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:1rem;display:flex;flex-direction:column;gap:.7rem;min-width:0}
.card.playing{border-color:var(--acc)}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:.6rem;flex-wrap:wrap}
.seed{font:600 1.05rem var(--f-head)} .len{font:12px var(--f-mono);color:var(--mute)}
.chips{display:flex;flex-wrap:wrap;gap:.35rem}
.chip{font:12px/1 var(--f-mono);padding:.3rem .5rem;border-radius:99px;border:1px solid var(--line);color:var(--mute);font-variant-numeric:tabular-nums}
.chip.warn{border-color:var(--warn);color:var(--warn)}
audio{width:100%;height:36px}
.lyr{max-height:12.5rem;overflow-y:auto;border-top:1px solid var(--line);padding-top:.5rem;display:flex;flex-direction:column;gap:1px;scroll-behavior:smooth}
.ln{display:grid;grid-template-columns:3.4rem 1fr 3rem;gap:.5rem;padding:.14rem .4rem;border-radius:5px;font-size:13.5px;cursor:pointer;min-width:0}
.ln span:first-child,.ln span:last-child{font:11.5px/1.9 var(--f-mono);color:var(--mute);font-variant-numeric:tabular-nums}
.ln span:last-child{text-align:right} .ln.long span:last-child{color:var(--warn)}
.ln.on{background:var(--acc-soft)} .ln.on span:nth-child(2){color:var(--ink);font-weight:600}
.ln:focus-visible{outline:2px solid var(--acc)}
footer{font:12px var(--f-mono);color:var(--mute)}
@media (prefers-reduced-motion:reduce){.lyr{scroll-behavior:auto}}
"""

JS = """
const cards=[...document.querySelectorAll('.card')];
for(const c of cards){
  const a=c.querySelector('audio'), lines=[...c.querySelectorAll('.ln')], box=c.querySelector('.lyr'); let cur=-1;
  const t0=lines.map(l=>+l.dataset.tin), t1=lines.map(l=>+l.dataset.tout);
  a.addEventListener('play',()=>{for(const o of cards){if(o!==c){o.querySelector('audio').pause()}} c.classList.add('playing')});
  a.addEventListener('pause',()=>c.classList.remove('playing'));
  a.addEventListener('timeupdate',()=>{
    const t=a.currentTime; let k=-1; for(let i=0;i<t0.length;i++){if(t>=t0[i]&&t<t1[i])k=i}
    if(k===cur)return; if(cur>=0)lines[cur].classList.remove('on'); cur=k;
    if(k>=0){lines[k].classList.add('on'); box.scrollTop=lines[k].offsetTop-box.offsetTop-box.clientHeight/3}
  });
  lines.forEach(l=>{const go=()=>{a.currentTime=+l.dataset.tin; a.play()}; l.addEventListener('click',go);
    l.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}})});
}
"""


def fmt(v, p=1, dash="–"):
    return dash if v is None else f"{v:.{p}f}"


def mmss(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", type=float, required=True); ap.add_argument("--temp", type=float, required=True)
    ap.add_argument("--title", required=True); ap.add_argument("--note", default="")
    ap.add_argument("--grid", nargs="*", default=[], help="LABEL=DIR grid runs for the summary table")
    ap.add_argument("--q", default="4", help="libmp3lame VBR quality (4 ~ 165 kb/s)")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True); e = html.escape
    pick = [s for s in songs_of(args.run) if s.get("temp") == args.temp and (s.get("cfg") == args.cfg)]
    pick.sort(key=lambda s: s["seed"])
    if not pick: raise SystemExit(f"no songs with cfg {args.cfg} temp {args.temp} in {args.run}")
    meta = json.load(open(sorted(Path(args.run).glob("gen*.json"))[0], encoding="utf-8"))
    rows = []
    for s in pick:
        mp3 = f"seed{s['seed']}.mp3"; src = Path(args.run) / s["file"]
        if not (out / mp3).exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-codec:a", "libmp3lame", "-q:a", args.q, str(out / mp3)], check=True)
        st = row_stats(s); length = s.get("end") or s["dur"]
        lines = [dict(text=x["text"], t_in=x["t_in"], t_out=x["t_out"] if x["t_out"] is not None else length) for x in s["sung"]
                 if x.get("t_in") is not None]
        rows.append(dict(seed=s["seed"], file=mp3, length=length, lyrics_end=s.get("auto"), **st, lines=lines))
    grid = grid_summary([g.split("=", 1) for g in args.grid]) if args.grid else []
    prompt = pick[0]["prompt"]; style = prompt.split("\n", 1)[0].removeprefix("User:").strip()
    a0 = meta["args"]; n_let = pick[0]["letters"]; ckpt = Path(a0["ckpt"]).name
    json.dump(dict(run=args.run, cfg=args.cfg, temp=args.temp, ckpt=ckpt, step=meta.get("ckpt_step"), style=style,
                   wsb=pick[0].get("wsb"), letters=n_let, steps=a0["steps"], auto_dur=a0["auto_dur"], songs=rows, grid=grid),
              open(out / "index.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    gh = f"https://raw.githack.com/{REPO}/main/{out.resolve().relative_to(Path(__file__).resolve().parents[1]).as_posix()}"
    h = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{e(args.title)}</title><link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=JetBrains+Mono:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap">
<style>{CSS}</style></head><body><main>
<section class="head"><span class="eyebrow">LiuBai-RWKV · WildSongBench prompt {pick[0].get('wsb')} · cfg {args.cfg:g} · adv-temp {args.temp:g}</span>
<h1>{e(args.title)}</h1>
<p>Style request <b>{e(style)}</b>, {n_let} lyric letters in {len(pick[0]['sung'])} lines, no timestamps: the model sets its own pace.
Checkpoint {e(ckpt)} (step {meta.get('ckpt_step')}), {a0['steps']} flow steps, MSVAE decode, one batch of {len(pick)} seeds, not cherry-picked.
The song stops {a0['auto_dur']:g} s after the cursor reaches the last letter, or earlier where the model fades out by itself.</p>
<p>The highlighted line is where the <b>cursor</b> was (the lyric position the model conditions on), not an ASR transcript; the right-hand
number is how long the cursor stayed on the line. Click a line to jump there. Line 1 includes the intro.</p>
{f'<p>{e(args.note)}</p>' if args.note else ''}</section>"""]
    if grid:
        h.append("<section class='head'><h2>Why these settings</h2><p>Same prompt, 8 seeds per cell, one batch per CFG setting. "
                 "Badness is the cursor score from <code>gen_song.py --seeds</code> (lower is better): unfinished lyrics, rushed lines "
                 "(under 40 ms per letter), long stalls, erratic pace. A row counts as bad above 0.5.</p><div class='tw'><table>"
                 "<tr><th>run</th><th>adv-temp</th><th>mean badness</th><th>bad rows</th><th>rushed lines</th><th>mean longest line</th>"
                 "<th>lyrics end</th></tr>")
        for g in grid:
            on = " class='pick'" if g["run"].endswith(f"{args.cfg:g}") and g["temp"] == args.temp else ""
            h.append(f"<tr{on}><td>{e(g['run'])}</td><td>{g['temp']:g}</td><td>{g['badness']:.2f}</td><td>{g['bad_rows']}/{g['n']}</td>"
                     f"<td>{g['rushed']}</td><td>{g['maxline']:.1f} s</td><td>{g['lyrics_end']:.0f} s</td></tr>")
        h.append("</table></div></section>")
    h.append("<section class='cards'>")
    for r in rows:
        chips = [("intro", f"{fmt(r['intro'])} s", (r["intro"] or 0) > 30), ("longest line", f"{fmt(r['maxline'])} s", (r["maxline"] or 0) > 15),
                 ("rushed", str(r["rushed"]), r["rushed"] > 0), ("pace cv", fmt(r["rate_cv"], 2), False),
                 ("badness", f"{r['badness']:.2f}", r["badness"] > 0.5)]
        h.append(f"<article class='card'><div class='top'><span class='seed'>seed {r['seed']}</span>"
                 f"<span class='len'>{mmss(r['length'])} · lyrics end {fmt(r['lyrics_end'])} s</span></div>"
                 f"<audio controls preload='none' src='{e(r['file'])}'></audio><div class='chips'>"
                 + "".join(f"<span class='chip{' warn' if w else ''}'>{k} {v}</span>" for k, v, w in chips) + "</div><div class='lyr'>")
        for i, l in enumerate(r["lines"]):
            d = l["t_out"] - l["t_in"]; long = i > 0 and d > 15
            h.append(f"<div class='ln{' long' if long else ''}' tabindex='0' data-tin='{l['t_in']:.2f}' data-tout='{l['t_out']:.2f}'>"
                     f"<span>{mmss(l['t_in'])}</span><span>{e(l['text'])}</span><span>{d:.1f}s</span></div>")
        h.append("</div></article>")
    h.append(f"</section><footer>generated by tools/grid_page.py from {e(Path(args.run).name)} · play online: {e(gh)}/player.html</footer>"
             f"</main><script>{JS}</script></body></html>")
    (out / "player.html").write_text("\n".join(h), encoding="utf-8")

    md = [f"# {args.title}", "", f"**Play in the browser:** {gh}/player.html", "",
          f"WildSongBench prompt {pick[0].get('wsb')} (style request `{style}`, {n_let} lyric letters, untimed), checkpoint `{ckpt}` "
          f"(step {meta.get('ckpt_step')}), cfg {args.cfg:g}, adv-temp {args.temp:g}, {a0['steps']} flow steps, {len(pick)} seeds in one batch, "
          "not cherry-picked. Cursor stats only (no ASR): intro = time on line 1, longest = longest later line, rushed = lines under "
          "40 ms/letter, badness = gen_song.py --seeds score (lower is better).", ""]
    if args.note: md += [args.note, ""]
    md += ["| seed | length | lyrics end | intro | longest line | rushed | badness |", "|---|---|---|---|---|---|---|"]
    md += [f"| [{r['seed']}]({r['file']}) | {r['length']:.0f} s | {fmt(r['lyrics_end'])} s | {fmt(r['intro'])} s | {fmt(r['maxline'])} s | "
           f"{r['rushed']} | {r['badness']:.2f} |" for r in rows]
    if grid:
        md += ["", "Grid (same prompt, 8 seeds per cell):", "", "| run | adv-temp | mean badness | bad rows | rushed lines | mean longest line | lyrics end |",
               "|---|---|---|---|---|---|---|"]
        md += [f"| {g['run']} | {g['temp']:g} | {g['badness']:.2f} | {g['bad_rows']}/{g['n']} | {g['rushed']} | {g['maxline']:.1f} s | {g['lyrics_end']:.0f} s |"
               for g in grid]
    (out / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(out / "player.html")


if __name__ == "__main__":
    main()
