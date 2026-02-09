"""
使用Playwright将HTML转换为PDF
"""

import os
from playwright.sync_api import sync_playwright

# HTML文件路径
html_path = 'F:/NeuroSymbolic-Edge/paper/neurosymbolic_edge_paper.html'
pdf_path = 'F:/NeuroSymbolic-Edge/paper/neurosymbolic_edge_paper.pdf'

if not os.path.exists(html_path):
    print(f"错误: HTML文件不存在 {html_path}")
    exit(1)

print(f"正在生成PDF: {pdf_path}")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()
    
    # 打开HTML文件
    page.goto(f'file://{html_path}', wait_until='networkidle')
    
    # 生成PDF
    page.pdf(
        path=pdf_path,
        format='A4',
        margin={
            'top': '2cm',
            'right': '2cm',
            'bottom': '2cm',
            'left': '2cm'
        },
        print_background=True,
        display_header_footer=True,
        header_template='<div style="font-size: 10px; text-align: center; width: 100%;">NeuroSymbolic-Edge Paper</div>',
        footer_template='<div style="font-size: 10px; text-align: center; width: 100%;">Page <span class="pageNumber"></span> of <span class="totalPages"></span></div>'
    )
    
    browser.close()

print(f"PDF生成成功: {pdf_path}")
print(f"文件大小: {os.path.getsize(pdf_path) / 1024:.1f} KB")
