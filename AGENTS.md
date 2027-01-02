# Perfuse 工作指南

- 进入子包先读该目录的 AGENTS.md 或 README.md。按任务选择下列入口。
- 遵守`blood`最佳实践，架构设计要按照`verify.spec`以及契约约束
- 不要忽视任何编译报警
- 仅在性能任务中按需阅读 [基准方法](benchmarks/README.md) 和对应实验。当前行为以代码、契约和同版本 CLI 为准。

## 构建和临时文件

- 用根目录 Makefile 构建。只有跨 worktree 复用的版本化第三方依赖可以写入 `$XDG_CACHE_HOME/perfuse`（默认 `~/.cache/perfuse`）。Blood 缓存由 Blood 管理，不依赖其他项目的虚拟环境。
- 构建和发布产物留在本 worktree 的 `build/`、`pkg/*/csrc/build/` 和 `dist/`。实验文件、日志放在 `tmp/`，结束后清理自己生成的临时文件。
