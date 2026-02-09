"""
生成论文HTML预览（可打印为PDF）
"""

import re

# 读取Markdown内容
with open('F:/NeuroSymbolic-Edge/paper/main_paper.md', 'r', encoding='utf-8') as f:
    md_content = f.read()

# 转换为HTML
def md_to_html(md):
    # 标题
    md = re.sub(r'^# (.+)$', r'<h1>\1</h1>', md, flags=re.MULTILINE)
    md = re.sub(r'^## (.+)$', r'<h2>\1</h2>', md, flags=re.MULTILINE)
    md = re.sub(r'^### (.+)$', r'<h3>\1</h3>', md, flags=re.MULTILINE)
    md = re.sub(r'^#### (.+)$', r'<h4>\1</h4>', md, flags=re.MULTILINE)
    
    # 粗体
    md = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', md)
    
    # 斜体
    md = re.sub(r'\*([^*]+?)\*', r'<em>\1</em>', md)
    
    # 删除线
    md = re.sub(r'~~(.+?)~~', r'<del>\1</del>', md)
    
    # 代码
    md = re.sub(r'`(.+?)`', r'<code>\1</code>', md)
    
    # LaTeX公式
    md = re.sub(r'\$\$', r'$$', md)  # 保护已有格式
    md = re.sub(r'\$\$(.+?)\$\$', r'<div class="math">$$\1$$</div>', md, flags=re.DOTALL)
    md = re.sub(r'\$(.+?)\$', r'<span class="math">$\1$</span>', md)
    
    # 链接
    md = re.sub(r'\[(.+?)\]\((.+?)\)', r'<a href="\2">\1</a>', md)
    
    # 段落
    paragraphs = md.split('\n\n')
    html_paragraphs = []
    for p in paragraphs:
        if p.strip():
            if not p.startswith('<h') and not p.startswith('<div') and not p.startswith('<p'):
                p = f'<p>{p}</p>'
            html_paragraphs.append(p)
    
    return '\n\n'.join(html_paragraphs)

html_content = md_to_html(md_content)

# 生成完整HTML
full_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NeuroSymbolic-Edge: Symbolic Capacity Boundary</title>
    <style>
        @media print {{
            @page {{
                margin: 2cm;
                size: A4;
            }}
            body {{
                font-size: 11pt;
                line-height: 1.5;
            }}
        }}
        
        body {{
            font-family: 'Times New Roman', 'SimSun', serif;
            max-width: 21cm;
            margin: 2cm auto;
            padding: 0;
            line-height: 1.6;
            font-size: 11pt;
            color: #1a1a1a;
        }}
        
        h1 {{
            font-size: 16pt;
            text-align: center;
            margin: 30px 0 20px;
            line-height: 1.3;
        }}
        
        h2 {{
            font-size: 13pt;
            margin: 25px 0 12px;
            border-bottom: 1px solid #333;
            padding-bottom: 5px;
        }}
        
        h3 {{
            font-size: 11pt;
            margin: 18px 0 8px;
            font-weight: bold;
        }}
        
        p {{
            margin: 12px 0;
            text-align: justify;
            text-indent: 2em;
        }}
        
        .abstract {{
            background: #f8f9fa;
            padding: 20px 25px;
            margin: 20px 0;
            border-left: 4px solid #333;
        }}
        
        .keywords {{
            font-style: italic;
            color: #555;
            margin: 10px 0;
        }}
        
        .math {{
            text-align: center;
            margin: 15px 0;
            font-family: 'Cambria Math', 'Times New Roman', serif;
        }}
        
        code {{
            background: #f5f5f5;
            padding: 2px 6px;
            font-family: 'Consolas', monospace;
            font-size: 10pt;
        }}
        
        pre {{
            background: #f8f9fa;
            padding: 15px;
            overflow-x: auto;
            border: 1px solid #e0e0e0;
            margin: 15px 0;
        }}
        
        table {{
            border-collapse: collapse;
            width: 100%;
            margin: 15px 0;
            font-size: 10pt;
        }}
        
        th, td {{
            border: 1px solid #333;
            padding: 8px 12px;
            text-align: center;
        }}
        
        th {{
            background: #f0f0f0;
            font-weight: bold;
        }}
        
        .figure {{
            margin: 25px 0;
            padding: 15px;
            border: 1px dashed #999;
            background: #fafafa;
        }}
        
        .figure-caption {{
            font-style: italic;
            text-align: center;
            margin-top: 10px;
        }}
        
        .limitation {{
            background: #fff8dc;
            padding: 15px;
            margin: 15px 0;
            border-left: 3px solid #e6a23c;
        }}
        
        .reviewer {{
            background: #e8f4fd;
            padding: 12px 15px;
            margin: 12px 0;
            border-radius: 4px;
        }}
        
        strong {{
            font-weight: bold;
        }}
        
        li {{
            margin: 8px 0;
            padding-left: 5px;
        }}
        
        .highlight {{
            background: #fff3cd;
            padding: 2px 4px;
        }}
        
        hr {{
            border: none;
            border-top: 1px solid #ccc;
            margin: 30px 0;
        }}
    </style>
</head>
<body>

{html_content}

</body>
</html>
"""

# 保存HTML
output_path = 'F:/NeuroSymbolic-Edge/paper/neurosymbolic_edge_paper.html'
with open(output_path, 'w', encoding='utf-8') as f:
    f.write(full_html)

print(f"生成成功: {output_path}")
print("\\n使用方法：")
print("1. 在浏览器中打开此HTML文件")
print("2. 按 Ctrl+P 打印")
print("3. 选择'另存为PDF'")
print("\\n或使用Chrome: 打开 -> 打印 -> 目标: 保存为PDF")
