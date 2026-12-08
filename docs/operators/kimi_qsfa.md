# Kimi 量化稀疏 Attention

通过 `flashinfer.attention.kimi_qsfa.kimi_quant_sparse_flash_attention` 显式调用 CATLASS DSL 实现。
需要 Ascend950、匹配的 TorchNPU/CANN、CATLASS DSL 2.2.1 与 C++ 编译器。

Q 为 BF16 `[T,H,576]`，T 是整批总 query token 数，H 为 6/12/96；T 支持 32/48/64/128。
KV 为 uint8 `[P,128,1,656]`：依次存放 FP8[512]、BF16 RoPE[64]、FP32 scale[4]。
页表按真实 B 传入；offsets 为 `[B+1]` 的 TND 累积长度，本轮模型约束为每条序列至少一个query、B≤T，offsets应严格递增。底层零query序列边界能力不纳入模型统计。
indices 固定 `[T,2048]`；counts `[T]` 指定有效前缀，剩余槽位填 -1。
有效索引必须唯一、处于可见长度内，页表与长度必须符合输入物理池容量；这些值约束由调用者保证。

返回 attention `[T,H,512]`、softmax_max `[1,T,H]`、softmax_sum `[1,T,H]`。
有效KV索引数为0时返回 0、−2e38、1。单卡 DCP 仅表示不同有效索引数，不执行跨 rank 合并。

当前接入包的真机精度、性能、安装验证和捕获/重放均未验证；不声明性能优势或 80% 利用率达标。
部分有效索引场景存在性能退化，尚不能作为已完成优化的 DCP 实现。

[移植前源实现与V2的耗时统计、曲线和验证限制](kimi_qsfa_benchmark/README.md)。该记录不代表当前接入包的性能。
