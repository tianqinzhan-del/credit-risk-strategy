"""Typeset the one-page research note from the archived results."""


def chart(policy, metric, name):
    """Two panels use the same percentage scale and months."""
    left, right, top, bottom = 32, 309, 11, 103
    points = lambda k: sorted((r["month"], r[metric]) for r in policy["monthly"] if r["method"] == k)
    months = points("tree")
    x = lambda i: left + i * (right - left) / (len(months) - 1)
    y = lambda v: bottom - (bottom - top) * v / .5
    svg = [f'<svg viewBox="0 0 320 126" role="img" aria-label="{name}">']
    for v in (0, .2, .4):
        svg.append(f'<path d="M{left} {y(v)} H{right+2}" stroke="#dad7cf" stroke-width=".8"/>'
                   f'<text x="25" text-anchor="end" y="{y(v)+3}">{v:.0%}</text>')
    for i, label in [(0,"23.07"), (3,"10"), (6,"24.01"), (9,"04"), (11,"06")]:
        svg.append(f'<text x="{x(i)}" text-anchor="middle" y="119">{label}</text>')
    for key, color in [("tree","#63727e"), (policy["selected_method"],"#9f3f29")]:
        coords = [(x(i), y(v)) for i, (_, v) in enumerate(points(key))]
        path = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
        dash = 'stroke-dasharray="4 2.5"' if key == "tree" else ""
        svg.append(f'<polyline points="{path}" stroke="{color}" {dash} fill="none" stroke-width="1.9" stroke-linejoin="round"/>')
        for a, b in coords:
            svg.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.05" fill="{color}"/>')
    return f'<div><h3>{name}</h3>' + "".join(svg) + "</svg></div>"


def print_memo(pack):
    p, m, swap = pack["policy"], pack["model"], pack["overlap"]
    q, b = p["test"][p["selected_method"]], p["test"]["tree"]
    lost, added = swap["leave"], swap["enter"]
    total = sum(x["lr"]["n"] for x in m["metrics"].values())
    large = next(z for z in p["size_segments"] if z["queue"] == "selected" and z["amount_band"] == "above_350k")
    trial = next(z for z in pack["reserve"]["scenarios"] if z["reserve_rate"] == .05)
    deltas = p["paired_vs_tree"]
    num = lambda v: f"{v/10000:,.2f}"
    def row(label, item):
        return (f'<tr><td>{label}</td><td>{item["hits"]:.0f}</td><td>{item["event_recall"]:.2%}</td>'
                f'<td>{num(item["captured_usd"])}</td><td>{item["amount_recall"]:.2%}</td></tr>')
    def interval(key):
        t = deltas[key]
        return f'{100*t["estimate"]:+.2f}（{100*t["lo95"]:+.2f} 至 {100*t["hi95"]:+.2f}）'
    prob = m["metrics"]["test"]
    size = pack["by_size"]
    middle = size["middle"]
    small = size["small"]
    gain = middle["mixed"]["amount"] - middle["probability"]["amount"]
    loss = small["probability"]["amount"] - small["mixed"]["amount"]
    paired = {r["month"]: r for r in p["monthly"] if r["method"] == "tree"}
    def wins(key):
        return sum(r[key] > paired[r["month"]][key] for r in p["monthly"]
                   if r["method"] == p["selected_method"])

    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>企业贷款月末复核的两种排序 | SBA 7(a)</title><style>
@page{size:A4;margin:14.5mm 16mm 13mm}*{box-sizing:border-box}
:root{--red:#963b25;--line:#c7c3ba;--quiet:#515853;--serif:"Noto Serif SC","Source Han Serif SC","Times New Roman",SimSun,serif}
body{max-width:178mm;color:#242522;font:10.5pt/1.78 Arial,"Microsoft YaHei",sans-serif;margin:0 auto;font-variant-numeric:lining-nums tabular-nums}
header,footer,.figtop,.keys{display:flex;align-items:center;justify-content:space-between}
header{font:9pt Arial,"Microsoft YaHei";padding-bottom:10px;border-bottom:1.4px solid #282a28;color:#545852}
header b{font:bold 12pt var(--serif);color:var(--red)}header em{font-style:normal;margin-left:12px}
h1,h2,h3,p,figure{margin:0}h1,h2,h3{font-family:var(--serif);line-height:1.4}
h1{font-size:22pt;letter-spacing:.6px;font-weight:750;margin:17px 0 9px}
.lede{font:500 11pt/1.78 var(--serif);margin-bottom:18px}.lede b{color:var(--red);font-weight:800;white-space:nowrap}
table{border-collapse:collapse;width:100%;font-size:10.2pt;border-top:1.25px solid #464740}
td,th{text-align:right;padding:6px 8px;border-bottom:1px solid #d6d2ca}th{font-weight:400;color:#525652;font-size:9.1pt}
td:first-child,th:first-child{text-align:left;padding-left:2px}td:last-child,th:last-child{padding-right:2px}
tbody tr:last-child{font-weight:650;color:var(--red)}.fine,footer{font-size:9pt;line-height:1.65;color:var(--quiet)}
.fine{margin-top:9px}.story{margin-top:14px}h2{font-size:13pt;margin:16px 0 7px;font-weight:750}
figure{margin-top:19px;border-top:1px solid var(--line);padding-top:14px}
.keys{gap:16px;font-size:8.6pt;color:#3d4542}.keys i{display:inline-block;width:21px;border-top:2px solid var(--red);vertical-align:middle;margin-right:6px}
.keys i.blue{border-top:2px dashed #63727e}.figtop b{font-size:10pt;font-weight:600}.charts{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin-top:9px}
h3{font:9.4pt Arial,"Microsoft YaHei";text-align:left;padding-left:31px}svg{display:block;width:100%}
svg text{fill:#555c5b;font:10px Arial}section{border-top:1px solid var(--line);margin-top:15px}
section p b{color:var(--red)}.method{margin-top:17px;border-top:1px solid var(--line);padding-top:12px;font-size:9.25pt;line-height:1.72;color:#414744}
.method b{color:#282a27;margin-right:6px}footer{margin-top:14px;border-top:1px solid #393d39;padding-top:9px}
a{color:var(--red);text-decoration:none} @media screen{body{padding:30px 0}}
/* Keep Latin digits level with the Chinese text, including after font shorthands. */
header b,h1,h2,h3,.lede,.lede b,.lead,.lead b,.sumtext,.sumtext b,.traceScore,.plan dd{font-variant-numeric:lining-nums tabular-nums;font-feature-settings:"lnum" 1,"tnum" 1,"onum" 0}
</style></head>""" + f"""<body>
<header><div><b>SBA 7(a)</b><em>小企业贷款研究</em></div><span>首次放款月　2023.07 — 2024.06</span></header>
<h1>企业贷款月末复核的两种排序</h1>
<p class="lede">假设每月只能复核当月新放贷款的 10%，我用同一个模型排了两份名单。<br>和只看概率相比，计入获批金额后<b>少覆盖 {b["hits"]-q["hits"]:.0f} 笔核销</b>，名单内的<b>毛核销额多了 {num(q["captured_usd"]-b["captured_usd"])} 万美元</b>。</p>
<table><thead><tr><th>排序依据</th><th>核销笔数</th><th>笔数召回率</th><th>毛核销额（万美元）</th><th>金额覆盖率</th></tr></thead>
<tbody>{row("只看概率　p",b)}{row("计入金额　p² × A",q)}</tbody></table>
<p class="fine">测试期共 {q["n"]:,} 笔贷款。首次放款月末后 730 天内，共 {q["events"]} 笔核销，合计 {num(q["amount_usd"])} 万美元。两份名单每月取相同名额，全年各 {q["reviewed"]:,} 笔。p 为提升树校准后的核销概率，A 为原获批金额。</p>
<p class="story">两份名单有 {swap["both"]["n"]:,} 笔重合。我把换掉的 {lost["n"]:,} 个名额单独拿出来看。换出的贷款里有 {lost["events"]} 笔核销，合计 {num(lost["amount"])} 万美元。换进来的贷款里只有 {added["events"]} 笔核销，合计却有 {num(added["amount"])} 万美元。</p>
<figure><div class="figtop"><b>按首次放款月拆开看</b><div class="keys"><span><i class="blue"></i>只看概率</span><span><i></i>计入金额</span></div></div>
<div class="charts">{chart(p,"event_recall","核销笔数召回率")}{chart(p,"amount_recall","毛核销金额覆盖率")}</div>
<p class="fine">计入金额后，笔数召回率只在 {wins("event_recall")} 个月更高，金额覆盖率在 {wins("amount_recall")} 个月里都更高。按月配对重抽样 5,000 次，两项指标的差值及 95% 区间分别为 {interval("event_recall")} 和 {interval("amount_recall")} 个百分点。</p></figure>
<section><h2>增加的覆盖额来自 5 万至 35 万美元这一档</h2>
<p>获批额超过 5 万、至多 35 万美元的贷款，入选数从 {middle["probability"]["n"]:,.0f} 笔增至 {middle["mixed"]["n"]:,.0f} 笔。其中的核销从 {middle["probability"]["events"]:.0f} 笔增至 {middle["mixed"]["events"]:.0f} 笔，多覆盖 {num(gain)} 万美元。5 万美元及以下这档少覆盖 {num(loss)} 万美元。<b>超过 35 万美元的 {large["events"]} 笔核销，两份名单都漏掉了</b>，合计 {num(large["amount_usd"])} 万美元。</p>
<p style="margin-top:7px">看到这点后，我试着把第二份名单中 5% 的名额留给大额贷款。换了 {trial["swapped_in"]} 个名额，只多找到 {trial["added_hits"]} 笔大额核销，还挤掉了原来的 {trial["lost_hits"]} 笔。我的判断是保留大额专项检查，预留多少名额要用新批次验证。</p></section>
<p class="method"><b>计算口径</b>用 SQL 整理 {total:,} 笔已放款贷款，按时间划分训练、校准、策略选择和测试样本。用 Python 训练的提升树和逻辑回归在测试集上的 AUC 分别为 {prob["tree"]["auc"]:.4f} 和 {prob["lr"]["auc"]:.4f}。按两项覆盖率的均值比较 7 种排法，p² × A 在 2021 年上半年排名第一，但那半年只有 {m["metrics"]["selection"]["tree"]["events"]} 笔核销。历史覆盖额不能用来估算复核能挽回多少钱。</p>
<footer><a href="https://data.sba.gov/dataset/7a-504-foia">数据来源　美国小企业管理局 7(a) 公开贷款档案</a><span>数据截至 2026 年 9 月 30 日</span></footer>
</body></html>"""
