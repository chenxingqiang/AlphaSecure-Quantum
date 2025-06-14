#!/bin/bash

# 编译 AlphaSecure-Quantum 论文
echo "正在编译 AlphaSecure-Quantum 论文..."

# 第一次编译
pdflatex AlphaSecure-Quantum.tex

# 编译参考文献
bibtex AlphaSecure-Quantum

# 第二次编译（处理交叉引用）
pdflatex AlphaSecure-Quantum.tex

# 第三次编译（确保所有引用正确）
pdflatex AlphaSecure-Quantum.tex

echo "编译完成！生成的PDF文件：AlphaSecure-Quantum.pdf"

# 清理临时文件
echo "清理临时文件..."
rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot

echo "完成！" 