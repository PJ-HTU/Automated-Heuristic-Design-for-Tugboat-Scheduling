# ALNS算法LaTeX文档使用说明

## 📄 文档清单

已为你创建了两份完整的LaTeX学术文档：

### 1. **ALNS_algorithm_description.tex** (英文版)
- **内容**：完整的算法描述，适合直接放入英文论文
- **包含**：
  - 算法框架概述
  - 详细的数学公式
  - 完整的算法伪代码（Algorithm环境）
  - 初始解构造方法
  - 5种破坏算子详细说明
  - 4种修复算子详细说明
  - 自适应权重机制
  - 模拟退火接受准则
  - 局部搜索算子
  - 复杂度分析
  - 参数设置表格
  - 实验结果表格模板
  - 参考文献

### 2. **ALNS_algorithm_supplement.tex** (中文补充版)
- **内容**：更详细的算法伪代码和说明，适合补充材料或技术报告
- **包含**：
  - 10个详细的算法伪代码
  - 任务优先级计算
  - 拖船组合枚举
  - 最早开始时间计算
  - 插入成本计算
  - 轮盘赌选择
  - 各类破坏算子详细伪代码
  - 各类修复算子详细伪代码
  - 局部搜索算子详细伪代码
  - 算法流程图（ASCII艺术）
  - 参数敏感性分析建议
  - 实验设计建议
  - 结果表格模板
  - 论文写作建议

## 🔧 编译方法

### 方法1：使用在线LaTeX编辑器（推荐新手）

1. **Overleaf** (https://www.overleaf.com/)
   - 注册免费账号
   - 创建新项目
   - 上传 `.tex` 文件
   - 点击 "Recompile" 按钮
   - 自动生成PDF

2. **优点**：
   - 无需安装软件
   - 自动处理依赖包
   - 实时预览
   - 支持协作编辑

### 方法2：本地编译（推荐有经验用户）

#### Windows系统

```bash
# 安装TeX Live（完整版，约5GB）
# 下载地址：https://tug.org/texlive/acquire-netinstall.html

# 或安装MiKTeX（轻量版）
# 下载地址：https://miktex.org/download

# 编译英文版
pdflatex ALNS_algorithm_description.tex
pdflatex ALNS_algorithm_description.tex  # 再编译一次以解决交叉引用

# 编译中文版（需要XeLaTeX支持中文）
xelatex ALNS_algorithm_supplement.tex
xelatex ALNS_algorithm_supplement.tex
```

#### Linux/Mac系统

```bash
# Ubuntu/Debian
sudo apt-get install texlive-full

# Mac
brew install --cask mactex

# 编译
pdflatex ALNS_algorithm_description.tex
xelatex ALNS_algorithm_supplement.tex
```

### 方法3：使用VSCode（推荐）

1. 安装VSCode
2. 安装扩展：LaTeX Workshop
3. 安装TeX发行版（TeX Live或MiKTeX）
4. 打开 `.tex` 文件
5. 右键选择 "Build LaTeX project"
6. 或按 `Ctrl+Alt+B`（Windows）/ `Cmd+Alt+B`（Mac）

## 📝 如何使用这些文档

### 场景1：写英文论文的方法章节

```latex
% 在你的论文主文档中：

\section{Solution Methodology}

% 直接复制 ALNS_algorithm_description.tex 中的内容
% 从 \section{Solution Methodology} 开始
% 到 \end{thebibliography} 结束

% 或者使用 \input 命令：
\input{ALNS_algorithm_description}
```

### 场景2：写中文论文的方法章节

```latex
% 需要调整格式，将英文文档翻译或使用中文补充材料

\section{求解方法}

\subsection{自适应大邻域搜索算法}

本节提出一种自适应大邻域搜索（ALNS）元启发式算法求解多拖船路径规划与调度问题...

% 然后复制相应的数学公式和伪代码
```

### 场景3：制作学术报告PPT

从LaTeX文档中提取：
- 算法框架图（Algorithm 1-3）
- 参数设置表格（Table 1）
- 主要数学公式
- 流程图

### 场景4：技术报告或补充材料

直接使用 `ALNS_algorithm_supplement.tex`，它包含了所有详细的算法实现细节。

## 🎨 自定义修改

### 修改参数值

在文档中搜索相关参数并修改：

```latex
% 例如修改最大迭代次数
Maximum iterations & $I_{\max}$ & 5000 \\
% 改为
Maximum iterations & $I_{\max}$ & 10000 \\
```

### 添加实验结果

找到结果表格部分：

```latex
\begin{table}[h]
\centering
\caption{ALNS Algorithm Performance on Selected Instances}
\label{tab:results}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Instance & Tasks & Tugboats & Completed & Objective & Time (s) \\ \midrule
E\_10\_5\_v1 & 10 & 5 & 9 (90\%) & 29,964.87 & 1.5 \\
% 在这里添加你的实验结果
E\_10\_5\_v2 & 10 & 5 & 8 (80\%) & 35,123.45 & 1.8 \\
\bottomrule
\end{tabular}
\end{table}
```

### 添加图片

```latex
\begin{figure}[h]
\centering
\includegraphics[width=0.8\textwidth]{convergence_curve.pdf}
\caption{目标函数值收敛曲线}
\label{fig:convergence}
\end{figure}
```

### 修改算法伪代码

```latex
\begin{algorithm}[h]
\caption{你的算法名称}
\label{alg:youralgorithm}
\begin{algorithmic}[1]
\STATE 你的伪代码...
\FOR{...}
    \STATE ...
\ENDFOR
\end{algorithmic}
\end{algorithm}
```

## 📚 LaTeX包说明

文档使用的主要LaTeX包：

```latex
\usepackage{amsmath}        % 数学公式
\usepackage{amssymb}        % 数学符号
\usepackage{algorithm}      % 算法环境
\usepackage{algorithmic}    % 算法伪代码
\usepackage{booktabs}       % 专业表格
\usepackage{graphicx}       % 插入图片
\usepackage{ctex}           % 中文支持（仅中文版）
```

如果编译时提示缺少包，TeX Live会自动下载，或者手动安装：

```bash
# MiKTeX
mpm --install=<package-name>

# TeX Live
tlmgr install <package-name>
```

## 🔍 常见问题

### Q1: 编译报错 "Undefined control sequence"

**原因**：缺少必要的包或命令拼写错误

**解决**：
- 检查 `\usepackage{}` 是否完整
- 确保所有包都已安装
- 检查命令拼写

### Q2: 中文不显示或显示乱码

**原因**：需要使用XeLaTeX编译

**解决**：
```bash
xelatex ALNS_algorithm_supplement.tex
# 而不是
pdflatex ALNS_algorithm_supplement.tex
```

### Q3: 交叉引用显示为 "??"

**原因**：需要编译两次

**解决**：
```bash
pdflatex document.tex
pdflatex document.tex  # 第二次编译
```

### Q4: 表格或图片位置不对

**原因**：LaTeX自动浮动定位

**解决**：
```latex
% 强制位置
\begin{table}[H]  % 使用H而不是h，需要 \usepackage{float}
% 或
\begin{table}[!htbp]  % 更激进的位置建议
```

### Q5: 算法伪代码缩进不对

**原因**：algorithmic包的缩进设置

**解决**：
```latex
\begin{algorithmic}[1]  % [1]表示显示行号
% 使用正确的缩进命令
\STATE  % 无缩进
\IF{条件}
    \STATE  % 自动缩进
\ENDIF
```

## 📖 参考资源

### LaTeX学习资源
- **Overleaf文档**: https://www.overleaf.com/learn
- **LaTeX Wikibook**: https://en.wikibooks.org/wiki/LaTeX
- **CTAN包文档**: https://www.ctan.org/

### 算法伪代码参考
- **Algorithms包文档**: http://mirrors.ctan.org/macros/latex/contrib/algorithms/algorithms.pdf
- **Algorithmic包文档**: http://mirrors.ctan.org/macros/latex/contrib/algorithmicx/algorithmicx.pdf

### 学术写作指南
- *The Elements of Style* - Strunk & White
- *How to Write a Good Scientific Paper* - Chris Mack

## 💡 使用建议

### 论文投稿

1. **检查期刊模板**：不同期刊有不同的LaTeX模板
2. **调整格式**：将我们的内容适配到期刊模板中
3. **引用格式**：根据期刊要求调整参考文献格式（.bib文件）
4. **审阅**：请导师或同事审阅数学公式和算法描述

### 学术报告

1. **提取关键内容**：只保留最重要的算法和公式
2. **简化伪代码**：PPT中的伪代码应该更简洁
3. **增加可视化**：用流程图代替部分文字描述

### 技术文档

1. **保持完整性**：使用中文补充版，包含所有实现细节
2. **添加代码示例**：在LaTeX中插入代码片段
3. **详细注释**：解释每个参数的含义

## ✅ 检查清单

在使用文档前，请确认：

- [ ] 已安装LaTeX发行版（TeX Live或MiKTeX）
- [ ] 能够成功编译示例文档
- [ ] 理解算法的基本原理
- [ ] 根据实际结果更新了表格数据
- [ ] 检查了所有数学公式的正确性
- [ ] 调整了参数值（如有必要）
- [ ] 引用格式符合目标期刊要求
- [ ] 所有图表都有清晰的标题
- [ ] 算法伪代码逻辑正确
- [ ] 中文版使用XeLaTeX编译

## 📧 技术支持

如果遇到问题：

1. **编译错误**：查看错误日志 `.log` 文件
2. **格式问题**：参考Overleaf文档或LaTeX Wikibook
3. **算法问题**：参考 `ALNS_实现总结.md` 和源代码
4. **内容修改**：直接编辑 `.tex` 文件中的相应部分

---

**祝你论文写作顺利！** 🎓📝

如有任何问题，请查阅上述资源或在线搜索具体错误信息。
