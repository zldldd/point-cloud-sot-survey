# 点云单目标跟踪综述：代码与数据说明

本仓库对应论文：

**A Survey on Single Object Tracking in Point Clouds: Paradigm Evolution, Benchmark Comparison, and Outlook**

- **作者：** Luda Zhao、Zhenglei Dou、Yihua Hu、Bin Wang
- **投稿期刊：** *Advanced Intelligent Systems*（Wiley）
- **稿件编号：** 4948949
- **当前状态：** 审稿中，2026年12月准备一审返修；尚未声称正式发表，未填写虚构DOI、卷期或页码。

![图文摘要](paper_figures/graphical_abstract.png)

## 仓库内容

1. **规范化文献检索：** 16条OpenAlex查询，冻结快照包含1323条保存记录和845条去重候选。
2. **文献与基准数据：** 122篇直接LiDAR SOT、18篇相邻跟踪研究和25篇支持文献，共165条参考文献；附当前KITTI、nuScenes、Waymo、稀疏场景与效率表。
3. **真实数据评价：** 249条不同轨迹、15712个标注帧；报告帧加权、轨迹宏平均、5000次完整轨迹bootstrap、条件分层和失败/恢复代理。
4. **CUDA核验：** 原CUDA与PyTorch fallback的100项配对检查和代表性时延；19个主结果单元格全部使用原CUDA。
5. **跟踪器代码：** BAT、M2-Track、STNet、CXTrack和TrackAny3D推理与绘图流程。
6. **论文图件：** 位于`paper_figures/`，含分类图可编辑SVG、点云网格、跨基准热图及多轨迹分析图。

## 无GPU快速运行

建议Python 3.10或更高版本。

```bash
git clone https://github.com/zldldd/point-cloud-sot-survey.git
cd point-cloud-sot-survey
python -m pip install -r requirements.txt
python scripts/validate_repository.py
python scripts/plot_literature.py
python scripts/plot_benchmarks.py
python scripts/plot_multitracklet.py
python scripts/plot_taxonomy.py
python scripts/plot_paradigm_routes.py
```

输出写入`output/figures/`。上述命令仅使用仓库内的CSV、JSON和小型NPZ结果，不需要下载KITTI、nuScenes或模型权重。GitHub Actions也会执行相同的快照检查和CPU绘图流程。

## 需要原始数据的实验

真实推理和点云渲染需要另行准备：

- KITTI tracking点云、标签和标定文件；
- nuScenes本地可用标注序列及对应元数据目录；
- Open3DSOT、STNet、CXTrack、TrackAny3D官方代码及兼容权重；
- 与硬件匹配的PyTorch和CUDA编译环境。

数据集、第三方跟踪器、权重和编译后的CUDA模块不直接放入本仓库。路径通过`PCSOT_KITTI_ROOT`、`PCSOT_NUSCENES_ROOT`、`PCSOT_NUSCENES_METADATA_DIR`等环境变量配置，不包含作者电脑上的绝对路径。

具体命令见：

- [多轨迹评价与CUDA流程](evaluation/README.md)
- [五算法定性实验](qualitative/README.md)
- [完整复现说明](docs/REPRODUCIBILITY.md)

## 结果范围

- 文献表是原论文报告值，不是统一重训排行榜。
- 本地nuScenes实验只覆盖明确披露的60条Car轨迹、1728帧，不声称完整复现官方验证集。
- 不同方法重复评价同一轨迹时，在“249条不同轨迹”中只计一次。
- 恢复率是小分母下的低重叠代理，不等于身份切换率或直接模板漂移测量。
- Waymo数值用于说明文献中的不变权重迁移，不表示本仓库重新训练了全部Waymo模型。
- LLM辅助路线是尚未验证的研究展望，不是已实现系统。

## 引用和许可证

软件引用信息见[`CITATION.cff`](CITATION.cff)，英文BibTeX示例见[`README.md`](README.md)。论文目前投稿至*Advanced Intelligent Systems*，引用时应保留“under review”状态，待正式出版后再更新卷期页码和DOI。

代码采用[MIT许可证](LICENSE)。第三方数据集、跟踪器及权重仍遵守各自许可证。问题与更正请通过GitHub Issues提交。
