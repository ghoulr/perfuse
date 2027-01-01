# JSON Schema Draft 2020-12

[官方测试套件](https://github.com/json-schema-org/JSON-Schema-Test-Suite) 检查完整 JSON 实例的验证结果和注解。CI [固定上游版本](../../.github/workflows/ci.yml)，让两次运行的差异可以归因于引擎改动。

完整实例合法，不能证明逐 token 生成时每一步都存在合法后续。修改约束解码时，还要用[真实生成请求](../../benchmarks/README.md#推理正确性验收)验证。
