# 轮胎内壁点云少样本异常检测

从轮胎内壁扫描点云定位可疑凸起、局部遮挡和突变的 Python 项目。项目将扫描线展开到公共角网格，用少量正常方块拟合几何特征的 PCA 子空间，输出整图热力图、候选框和原始点索引。特征来自物理高度、局部粗糙度和梯度，可在 CPU 上运行。该项目源于神经网络与深度学习课程，检测器采用经典机器学习方法。

## 合成样例

下图使用程序生成的截面点云。左图显示去除斜向纹理后的朝内高度，右图显示回拼后的检测得分与候选框。已知凸起中心可以在生成代码中查看。

![合成点云的残差高度与候选热力图](examples/preview.png)

## 快速运行

需要 64 位 Python 3.10 或更新版本。从项目目录执行以下命令。

```powershell
python -m pip install -r requirements.txt
python src/synthetic_demo.py
```

程序生成带斜纹、缺失和凸起的点云，依次执行圆拟合、展平、正常块建模和热力图回拼，并检查候选框是否包含已知凸起中心。预览写入 `results/synthetic.png`。

## 方法

1. **几何展开**。稳健拟合扫描截面圆心，按角度重采样。维护原始与展开索引、缺失状态和插值记录。
2. **几何特征**。保留毫米单位，扣除背景高度并抑制重复斜纹，再计算多尺度高度、粗糙度和梯度。
3. **少样本评分**。用 256 × 256 块和 128 步长切分。每个长条从 1 或 2 个正常参考块估计子空间，用正常分数的中位数和 MAD 校准。
4. **定位与复核**。对重叠块以 Hann 权重回拼，提取连续候选区域，并按原始半径跳变、形态和缺失率给出复核类别。

## 跑标注数据

准备有权使用的扫描归档，每个样本的归档路径满足 `<10 位样本编号>*/0/0.csv` 和 `<10 位样本编号>*/0/0.json`。CSV 表头从 `index,encoder,M,X0,Y0` 开始，后续为 6000 对截面坐标。JSON 使用 LabelMe 格式。解码和字段解释沿用课程数据约定。Windows 上需要支持 RAR 的 `tar`（bsdtar）。

将 `experiment.example.json` 复制为本地 `experiment.json`，填入样本的验证与测试划分，并从无标注正常带预览中给每个样本指定两个参考起始行。原课程配置可从已有实验目录的 `代码/experiment.json` 取用。运行命令中的归档路径需要换成自己的文件。

```powershell
$archive = 'D:\path\to\point-cloud.rar'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python src/preprocess.py --archive $archive --cache cache
python src/reference_sheet.py cache results/reference-sheets
python src/evaluate.py validation --archive $archive --cache cache --config experiment.json --out results/real
python src/evaluate.py test --archive $archive --cache cache --config experiment.json --out results/real
python src/demo.py --cache cache --out results/real
```

真实数据评价输出逐轮胎计数、阈值比较、候选热力图和局部点云证据。正常参考周围的缓冲区域会在热力图中留空。课程实验的独立测试含 6 处已标注气泡，其中匹配 1 处、漏检 4 处，另有 1 处因查询区覆盖不足未评分。该流程可复现，检测性能还有明显改进空间。

## 来源

- 扫描数据格式和点云展开设计参考课程提供的说明及实现。
- 少样本子空间评分参考 Lendering 等人的 SubspaceAD。本项目的特征直接从扫描几何计算。 [论文](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html) · [作者代码](https://github.com/CLendering/SubspaceAD)
- 代码实现和文档整理使用了 OpenAI Codex 辅助。
