# JSON Schema Draft 2020-12 官方测试套件

在仓库根目录运行以下命令。首次获取 [JSON-Schema-Test-Suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite) 后，测试可离线运行。

```sh
mkdir -p build
gh repo clone json-schema-org/JSON-Schema-Test-Suite build/JSON-Schema-Test-Suite
git -C build/JSON-Schema-Test-Suite checkout --detach 5010d028b8ad1ae1cce4ee85e495730cd38f374a
suite=build/JSON-Schema-Test-Suite
blood build schema_suite.main -o build/schema-suite
build/schema-suite "$suite"/validation/tests/*.json "$suite"/validation/tests/optional/*.json "$suite"/annotations/tests/*.json
```

也可以只传入需要复查的文件，例如 `build/schema-suite "$suite"/validation/tests/dynamicRef.json`。程序在标准错误流报告失败文件、组名、样例名和分类统计。出现结果不符、求值报错、文件读取失败或没有适用样例时，退出码非零。

运行器按上游 [兼容性规则](https://github.com/json-schema-org/JSON-Schema-Test-Suite/blob/5010d028b8ad1ae1cce4ee85e495730cd38f374a/validation/README.md#compatibility-matching) 选择 2020-12 用例。固定版本的验证套件共有 2,428 个适用样例，分组互不重叠。

| 分组 | 样例数 | 范围 |
| --- | ---: | --- |
| `required` | 1,402 | 主目录中使用默认设置的样例，包含 `format-annotation` |
| `optional` | 185 | 可选目录中未显式标记格式断言的样例，包含由自定义词汇表启用格式断言的用例 |
| `format-assertion` | 841 | 显式标有该标签的主目录 815 个和可选目录 26 个样例，开启格式断言 |

仅对上游的 `dependencies-compatibility.json` 启用旧版 `dependencies` 兼容选项。该关键词从 Draft 2019-09 起已移除，常规求值默认忽略。

运行器将 schema、实例和每组独立的 `externalSchemas` URI 映射以原始 JSON 字节传给 `grammar.validate_json_schema`，保留数字精度。

注解套件另有 55 个适用样例，共 84 项断言。运行器调用 `SchemaRegistry.annotate`，按实例位置和关键词检查来源 schema 的 URI 片段和注解值，也检查预期没有注解的情况。

此命令不运行上游尚未纳入标准的提案，也不检查推理时的逐 token 掩码。
