"""
论文转PDF工具
使用markdown + LaTeX模板生成PDF
"""

import subprocess
import os

# 方法1: 使用pandoc + xelatex生成PDF
def generate_pdf_pandoc():
    """使用pandoc生成PDF"""
    try:
        cmd = [
            'pandoc',
            'paper/main_paper.md',
            '-o', 'paper/neurosymbolic_edge_paper.pdf',
            '--pdf-engine=xelatex',
            '--template=default',
            '-V', 'geometry:margin=1in',
            '-V', 'fontsize=12pt',
            '--toc'
        ]
        subprocess.run(cmd, check=True)
        return True
    except Exception as e:
        print(f"Pandoc failed: {e}")
        return False

# 方法2: 生成HTML版本（可打印）
def generate_html():
    """生成HTML版本，可浏览器打印为PDF"""
    with open('paper/main_paper.md', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 简单Markdown转HTML
    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>NeuroSymbolic-Edge Paper</title>
    <style>
        body {{
            font-family: 'Times New Roman', serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 40px;
            line-height: 1.6;
            font-size: 12pt;
        }}
        h1 {{ font-size: 18pt; text-align: center; margin: 30px 0; }}
        h2 {{ font-size: 14pt; margin: 20px 0 10px; }}
        h3 {{ font-size: 12pt; margin: 15px 0 8px; }}
        p {{ margin: 10px 0; text-align: justify; }}
        table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
        th, td {{ border: 1px solid #333; padding: 8px; text-align: center; }}
        th {{ background: #f0f0f0; }}
        .abstract {{ background: #f9f9f9; padding: 20px; margin: 20px 0; }}
        .keywords {{ font-style: italic; margin: 10px 0; }}
        pre {{ background: #f5f5f5; padding: 15px; overflow-x: auto; }}
        .figure {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; }}
        .limitation {{ background: #fff3cd; padding: 15px; margin: 15px 0; }}
    </style>
</head>
<body>
{markdown_to_html(content)}
</body>
</html>
"""
    
    with open('paper/neurosymbolic_edge_paper.html', 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return 'paper/neurosymbolic_edge_paper.html'

def markdown_to_html(md):
    """简易Markdown转HTML"""
    import re
    
    # 标题
    md = re.sub(r'^### (.+)$', r'<h3>\1</h3>', md, flags=re.MULTILINE)
    md = re.sub(r'^## (.+)$', r'<h2>\1</h2>', md, flags=re.MULTILINE)
    md = re.sub(r'^# (.+)$', r'<h1>\1</h1>', md, flags=re.MULTILINE)
    
    # 粗体
    md = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', md)
    
    # 斜体
    md = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', md)
    
    # 列表
    md = re.sub(r'^- (.+)$', r'<li>\1</li>', md, flags=re.MULTILINE)
    
    # 段落分隔
    md = re.sub(r'\n\n+', r'</p><p>', md)
    
    # LaTeX公式
    md = re.sub(r'\$\$(.+?)\$\$', r'<div class="equation">\1</div>', md, flags=re.DOTALL)
    md = re.sub(r'\$(.+?)\$', r'<em>\1</em>', md)
    
    # 表格
    md = re.sub(r'\|(.+)\|', lambda m: '<tr>' + ''.join(f'<td>{c}</td>' for c in m.group(1).split('|')) + '</tr>', md)
    
    return f'<p>{md}</p>'

if __name__ == "__main__":
    print("生成论文预览...")
    
    # 尝试Pandoc
    if not generate_pdf_pandoc():
        # 回退到HTML
        html_path = generate_html()
        print(f"生成HTML版本: {html_path}")
        print("可在浏览器中打开并打印为PDF")
