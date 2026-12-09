"""Build the public copy of the dashboard. No network access or deployment."""
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/tianqinzhan-del/credit-risk-strategy"


def main():
    source = (ROOT / "reports/dashboard.html").read_text(encoding="utf-8")
    nav = ('<div class="public-nav"><a href="summary.pdf" target="_blank" rel="noopener">'
           '一页摘要 PDF</a><a href="' + REPO + '" target="_blank" rel="noopener">GitHub 源码</a></div>')
    style = """
    .public-nav{display:flex;align-items:center;gap:18px}
    .public-nav a{white-space:nowrap}
    .mast .asof{margin-left:auto;margin-right:10px}
    @media(max-width:720px){.mast{flex-wrap:wrap;gap:9px}.mast .asof{display:none}
      .mast span{font-size:0}.mast span b{font-size:18px;margin:0}.public-nav{font-size:12px;gap:12px}}
    #monthDiff{text-wrap:pretty}
    @media(max-width:880px){h1{font-size:clamp(20px,5.85vw,29px);text-wrap:balance}
      h1 span{display:block}}
    """
    title = "基于梯度提升树的企业信贷风险建模与贷后策略优化"
    source = source.replace("</style>", style + "</style>")
    source = source.replace("<span>数据截至", '<span class="asof">数据截至')
    source = source.replace("</span></div>\n<h1>", "</span>" + nav + "</div>\n<h1>", 1)
    source = source.replace("企业贷款月末复核的两种排序", title)
    source = source.replace(f"<h1>{title}</h1>", "<h1>基于梯度提升树的<span>企业信贷风险建模与贷后策略优化</span></h1>")
    source = source.replace("计入金额后，'+(a.hits", "与只看概率相比，'+(a.hits")
    source = source.replace("美国小企业管理局已放款贷款。", "美国小企业管理局已放款贷款，数据截至 2026.09.30。")
    assert nav in source and "__REVIEW_DATA__" not in source
    (ROOT / "docs/index.html").write_text(source, encoding="utf-8")
    (ROOT / "docs/.nojekyll").touch()


if __name__ == "__main__":
    main()
