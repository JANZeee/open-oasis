# `conclusion/` — 论文证据汇总入口

本目录于 2026-08-25 创建，用于保存**可读、可审计、不过度外推**的实验结论与论文素材；不复制模型权重、VAE cache、原始 Minecraft 会话或视频大文件。

创建时，工作区内原先没有名为 `conclusion` 的文件夹。因此，本次汇总以仓库中已经存在的 canonical `research/` 结果说明和 `outputs/` 机器可读报告为准，而不是假定存在一个未找到的结果包。

- **先读：** [8 月 25 日最新结果更新与收束决定](RESULTS_UPDATE_2026-08-25.md)。它纳入 P0/P1，并在与旧审计冲突时优先。
- [实验审计与论文素材（历史主体，证据截至 8 月 13 日）](EXPERIMENT_ANALYSIS_AND_PAPER_MATERIALS_2026-08-25.md)
- [证据来源清单](SOURCE_MANIFEST_2026-08-25.md)
- [代码入口与复现边界](CODE_ENTRYPOINTS.md)
- [轻量快照清单](BUNDLE_MANIFEST.md)

本次还提供了一个轻量快照：`reports/` 保存 canonical JSON，`figures/` 保存 contact sheet，`protocols/` 保存对应结果说明，`demo/` 保存展示视频。它们方便阅读；原始 `outputs/` 和 `research/` 路径仍是最终可追溯来源。

如果之后有新的表格、人工盲评或独立 Test 结果，请先放入本目录或在来源清单中增加明确路径，再更新总报告；不要用历史 demo 或未封存的开发图替代新证据。
