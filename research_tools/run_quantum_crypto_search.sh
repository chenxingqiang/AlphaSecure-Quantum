#!/bin/bash

# Default number of papers to search for
NUM_PAPERS=80

# Parse command line arguments
if [ $# -gt 0 ]; then
    NUM_PAPERS=$1
fi

# Get current timestamp for the folder
TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
SEARCH_DIR="quantum_crypto_search_${TIMESTAMP}"

echo "===== AlphaSecure-Quantum 论文文献搜索工具 ====="
echo "搜索主题: 量子密码电路的强化学习T门优化"
echo "检索论文数量: $NUM_PAPERS"
echo "结果将保存在时间戳文件夹: ${TIMESTAMP}"
echo ""

# Step 1: Run the quantum crypto paper search
echo "步骤 1: 运行量子密码学和电路优化文献搜索..."
python quantum_crypto_paper_search.py --num_papers $NUM_PAPERS
echo ""

# Step 2: Check if arXiv search is available and run it
echo "步骤 2: 搜索 arXiv 相关论文..."
if command -v arxiv_search &> /dev/null; then
    echo "运行 arXiv 搜索..."
    # Search for quantum circuit optimization papers
    arxiv_search "quantum circuit optimization T-gate" --max_results 20
    arxiv_search "reinforcement learning quantum cryptography" --max_results 15
    arxiv_search "tensor decomposition quantum computing" --max_results 15
else
    echo "arXiv 搜索工具不可用，跳过此步骤"
fi
echo ""

# Step 3: Generate additional analysis if needed
echo "步骤 3: 生成补充分析..."

# Create a summary report
cat > "quantum_crypto_search_summary_${TIMESTAMP}.md" << EOF
# AlphaSecure-Quantum 文献搜索总结报告

**生成时间**: $(date)
**搜索论文数量**: $NUM_PAPERS
**搜索主题**: 量子密码电路的强化学习T门优化

## 搜索范围

本次文献搜索涵盖以下几个关键研究领域：

### 1. 量子容错计算与T门优化
- T门优化技术
- 量子容错计算架构
- 表面码和魔态蒸馏
- Clifford+T电路合成

### 2. 强化学习与电路优化
- AlphaTensor框架及其量子扩展
- 张量分解方法
- 深度强化学习在量子电路中的应用
- 自动化电路设计

### 3. 量子密码学应用
- 同态加密量子实现
- 零知识证明系统
- 后量子密码学
- 格基密码学

### 4. 安全性保持与Gadgetization
- 安全性保持的电路优化
- Gadgetization技术
- 侧信道攻击防护
- 随机化技术

### 5. 张量分解与数学方法
- Waring分解
- 对称张量分解
- 多线性代数方法

## 文件说明

- \`quantum_crypto_search_results_latest.md\`: 详细搜索结果
- \`quantum_crypto_categorized_references_latest.md\`: 分类整理的参考文献
- \`quantum_crypto_references_latest.bib\`: BibTeX格式参考文献
- \`quantum_crypto_search_data_latest.json\`: 原始搜索数据

## 使用建议

1. **优先阅读高相关性论文**: 关注相关性评分较高的论文
2. **按类别深入研究**: 根据论文的不同研究方向进行深入阅读
3. **关注最新进展**: 重点关注2020年以后的最新研究成果
4. **交叉引用**: 利用论文间的引用关系发现更多相关文献

## 后续工作

1. 对高相关性论文进行详细阅读和分析
2. 补充搜索特定作者的相关工作
3. 关注相关会议和期刊的最新发表
4. 建立文献管理数据库

EOF

echo "生成搜索总结报告: quantum_crypto_search_summary_${TIMESTAMP}.md"
echo ""

echo "===== 所有搜索流程已完成 ====="
echo "结果文件位置:"
echo "- 最新结果: quantum_crypto_*_latest.* 文件"
echo "- 时间戳搜索结果: ${SEARCH_DIR}"
echo "- 搜索总结: quantum_crypto_search_summary_${TIMESTAMP}.md"
echo ""
echo "建议下一步:"
echo "1. 查看 quantum_crypto_categorized_references_latest.md 了解分类文献"
echo "2. 使用 quantum_crypto_references_latest.bib 导入到文献管理工具"
echo "3. 根据相关性评分优先阅读高分论文"
echo "4. 补充论文当前参考文献中缺失的重要文献" 